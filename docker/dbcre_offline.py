#!/usr/bin/env python3
"""Run the DBCRE diameter estimator of process_tree_node.py offline.

The upstream node subscribes to /tree_cloud_world (segmented, accumulated
LiDAR clouds, tree points have intensity 8) and, every 220 s of bag time,
re-clusters the accumulated control points and prints a DBH per tree. Here the
unmodified ProcessTreeNode methods are driven without a ROS master:

  * each released individual tree cloud (ground_truth/pcds/<tree>.pcd) is
    packed into a sensor_msgs/PointCloud2 with intensity 8 and passed to
    ProcessTreeNode.tree_pc (DBSCAN instance clustering, control points,
    k-d tree ring extraction, largest chord per ring);
  * ProcessTreeNode.cluster_control_points(visualize=False) then re-clusters
    the control points and writes tree_cluster_points.json;
  * get_DBH() gives the median ring diameter at 1.3716 m above the lowest
    control point (the paper's DBH height).

Each tree is processed on its own (a fresh node per tree) so the estimate can
be matched to its field-measured DBH. The interactive Open3D windows of the
node are not used (visualize=False). The ROS subscriber/publisher are replaced
by no-op stand-ins because there is no ROS master in the container.

Usage: dbcre_offline.py <pcd_dir> <gt.json> <out_dir> [max_trees]
"""
import json
import os
import sys

import numpy as np
import open3d as o3d
import rospy
import yaml
from sensor_msgs.msg import PointCloud2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                "diameter_estimation"))
import process_tree_node as ptn  # noqa: E402  (upstream module, unmodified)


class _NoRos:
    """Stand-in for rospy.Subscriber / rospy.Publisher (no ROS master)."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs

    def publish(self, msg):
        return msg


def make_msg(points, fields, stamp):
    """Pack Nx3 points into a PointCloud2 (x, y, z, intensity=8)."""
    cloud = np.zeros((points.shape[0], 4), dtype=np.float32)
    cloud[:, :3] = points
    cloud[:, 3] = 8.0  # tree-trunk label expected by tree_pc
    msg = PointCloud2()
    msg.header.stamp = stamp
    msg.header.frame_id = "odom"
    msg.height = 1
    msg.width = cloud.shape[0]
    msg.fields = fields
    msg.is_bigendian = False
    msg.point_step = 16
    msg.row_step = msg.point_step * msg.width
    msg.is_dense = True
    msg.data = cloud.tobytes()
    return msg


def estimate_tree(pcd_path, params):
    """Return (DBH or None, number of control points, number of valid clusters)."""
    node = ptn.ProcessTreeNode()
    # The released clouds are single, already-accumulated trees, so there are
    # only a few hundred control points per tree instead of thousands accumulated
    # over a 220 s bag window: the control-point DBSCAN (upstream eps 0.2 m,
    # min_samples 80, min cluster 1000) is relaxed; all other parameters
    # (initial DBSCAN, step size, k-d tree radius, ring height, DBH percentile)
    # are the upstream values.
    node.control_pt_min_sample_dbscan = params["min_samples"]
    node.control_pt_eps_dbscan = params["eps"]
    node.control_pt_min_cluster_pts = params["min_cluster"]
    points = np.asarray(o3d.io.read_point_cloud(pcd_path).points)
    node.tree_pc(make_msg(points, node.pc_fields_, rospy.Time(0)))
    if "points" not in node.control_points_dict or len(node.control_points_dict["points"]) == 0:
        return None, 0, 0
    if os.path.exists("tree_cluster_points.json"):
        os.remove("tree_cluster_points.json")
    node.cluster_control_points(visualize=False)
    n_ctrl = len(node.control_points_dict["points"])
    if not node.cluster_points_dict:
        return None, n_ctrl, 0
    pts = np.array(node.cluster_points_dict["points"])
    best = None
    labels = np.unique(pts[:, 4])
    for label in labels:  # same height normalisation as gen_diameter_profile
        cpts = pts[pts[:, 4] == label].copy()
        cpts[:, 2] -= np.min(cpts[:, 2])
        dbh = node.get_DBH(cpts)
        if dbh is not None and dbh[0] <= node.max_dbh:
            if best is None or cpts.shape[0] > best[1]:
                best = (dbh[0], cpts.shape[0])
    return (None if best is None else best[0]), n_ctrl, len(labels)


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        sys.exit(2)
    pcd_dir, gt_path, out_dir = sys.argv[1:4]
    max_trees = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    params = {"min_samples": int(os.environ.get("DBCRE_CTRL_MIN_SAMPLES", "5")),
              "eps": float(os.environ.get("DBCRE_CTRL_EPS", "0.2")),
              "min_cluster": int(os.environ.get("DBCRE_CTRL_MIN_CLUSTER", "50"))}
    print("[dbcre] control-point DBSCAN: eps {eps} m, min_samples {min_samples}, "
          "min cluster {min_cluster}".format(**params))
    os.makedirs(out_dir, exist_ok=True)
    os.chdir(out_dir)  # cluster_control_points writes tree_cluster_points.json in cwd
    ptn.rospy.Subscriber = _NoRos
    ptn.rospy.Publisher = _NoRos
    np.random.seed(0)

    with open(gt_path) as f:
        gt = json.load(f)
    trees = sorted(k for k in gt if os.path.exists(os.path.join(pcd_dir, k + ".pcd")))
    if max_trees > 0:
        trees = trees[:max_trees]

    preds = {}
    rows = []
    for tree in trees:
        dbh, n_ctrl, n_clus = estimate_tree(os.path.join(pcd_dir, tree + ".pcd"), params)
        rows.append((tree, gt[tree]["DBH"], dbh, n_ctrl, n_clus))
        print("[dbcre] {:<22s} GT {:.3f} m  est {}  ({} control pts, {} clusters)".format(
            tree, gt[tree]["DBH"], "-" if dbh is None else "{:.3f} m".format(dbh), n_ctrl, n_clus),
            flush=True)
        if dbh is not None:
            seq, name = tree.split("_", 1)
            preds.setdefault(seq, {})[name] = round(float(dbh), 3)

    with open("dbcre_offline_predictions.yaml", "w") as f:
        yaml.safe_dump(preds, f, sort_keys=False)
    if os.path.exists("tree_cluster_points.json"):
        os.remove("tree_cluster_points.json")
    n_ok = sum(1 for r in rows if r[2] is not None)
    print("[dbcre] {}/{} trees gave a DBH; predictions written to {}".format(
        n_ok, len(rows), os.path.join(out_dir, "dbcre_offline_predictions.yaml")))


if __name__ == "__main__":
    main()
