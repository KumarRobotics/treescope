#!/usr/bin/env python3
"""Exercise the semantic-segmentation tools of TreeScope on released labels.

1. semantic_segmentation/h5-to-labels.py unpacks <subset>.h5 into
   converted_labels/label_<t>.npy (8 = tree stem, 1 = ground) and
   converted_scans/point_cloud_<t>.pcd.
2. semantic_segmentation/labels-to-h5.py packs them back into an HDF5 file
   (its time stamps come from scans/<t>.tiff, the labeling tool's range images,
   which are not part of the release, so empty placeholders are created); the
   round trip is checked against the original file.
3. For the first N scans, the labeled points are projected into a 2D range
   image (spherical projection, OS0-128: 128 rows, 90 deg vertical FoV) in the
   colours of treescope_labels.yaml, together with a simple, non-learned
   ground/stem split (per 0.5 m x-y cell, points within 0.25 m of the lowest
   point are ground). semantic_segmentation/evaluate_iou.py is run on the
   stacked image (range | ground truth | prediction) and on the separate images.
   The paper's networks (RangeNet++, SqueezeSeg) have no released weights, so
   this baseline is only a stand-in prediction to exercise the metric.

Usage: labels_iou.py <subset.h5> <out_dir> [n_scans]
"""
import os
import re
import shutil
import subprocess
import sys

import cv2
import h5py
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SEG = os.path.join(HERE, "..", "semantic_segmentation")
COLORS_YAML = os.path.join(HERE, "treescope_labels.yaml")
ROWS, COLS, FOV_UP, FOV_DOWN = 128, 1024, 45.0, -45.0


def run(args):
    res = subprocess.run([sys.executable] + args, capture_output=True, text=True, check=True)
    return res.stdout


def project(points, labels, color_map):
    """Spherical projection; returns (range image, label colour image)."""
    rng = np.linalg.norm(points, axis=1)
    yaw = np.arctan2(points[:, 1], points[:, 0])
    pitch = np.arcsin(np.clip(points[:, 2] / np.maximum(rng, 1e-6), -1, 1))
    u = ((1.0 - (np.degrees(pitch) - FOV_DOWN) / (FOV_UP - FOV_DOWN)) * ROWS).astype(int)
    v = ((0.5 * (1.0 - yaw / np.pi)) * COLS).astype(int)
    u, v = np.clip(u, 0, ROWS - 1), np.clip(v, 0, COLS - 1)
    order = np.argsort(-rng)  # nearest point wins
    range_img = np.zeros((ROWS, COLS), np.uint8)
    label_img = np.zeros((ROWS, COLS, 3), np.uint8)
    label_img[:] = color_map[0]
    range_img[u[order], v[order]] = np.clip(255 - rng[order] * 5, 0, 255).astype(np.uint8)
    for cls, col in color_map.items():
        sel = order[labels[order] == cls]
        label_img[u[sel], v[sel]] = col
    return cv2.cvtColor(range_img, cv2.COLOR_GRAY2BGR), label_img


def ground_baseline(points, cell=0.5, height=0.25):
    """Non-learned split: lowest points of each x-y cell are ground (1), others stem (8)."""
    ij = np.floor(points[:, :2] / cell).astype(np.int64)
    _, inv = np.unique(ij, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    zmin = np.full(inv.max() + 1, np.inf)
    np.minimum.at(zmin, inv, points[:, 2])
    return np.where(points[:, 2] - zmin[inv] <= height, 1, 8)


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    h5_path, out = sys.argv[1], sys.argv[2]
    n_scans = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    name = os.path.splitext(os.path.basename(h5_path))[0] + "_roundtrip"
    work = os.path.join(out, name)
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.join(work, "scans"))

    # 1. h5 -> npy labels + pcd scans
    run([os.path.join(SEG, "h5-to-labels.py"), "--file", h5_path, "--output", work])
    stamps = sorted(f[len("label_"):-4] for f in os.listdir(os.path.join(work, "converted_labels")))
    n_pts = sum(np.load(os.path.join(work, "converted_labels", "label_%s.npy" % t)).size for t in stamps)
    print("[labels] h5-to-labels: {} scans, {} labeled points".format(len(stamps), n_pts))

    # 2. npy + pcd -> h5, compare with the original
    for t in stamps:
        open(os.path.join(work, "scans", t + ".tiff"), "w").close()
    run([os.path.join(SEG, "labels-to-h5.py"), "-D", work + "/"])
    max_err, mismatched = 0.0, 0
    with h5py.File(h5_path, "r") as a, h5py.File(os.path.join(work, name + ".h5"), "r") as b:
        for t in stamps:
            for key in ("tree_trunks_" + t, "ground_" + t):
                x, y = a[t][key][:], b[t][key][:]
                if x.shape != y.shape:
                    mismatched += 1
                elif x.size:
                    max_err = max(max_err, float(np.abs(x - y).max()))
    print("[labels] labels-to-h5 round trip: {} groups, {} shape mismatches, max |dxyz| {:.2e} m".format(
        len(stamps), mismatched, max_err))

    # 3. range images + evaluate_iou.py
    with open(COLORS_YAML) as f:
        cfg = yaml.safe_load(f)
    color_map = {int(k): tuple(v) for k, v in cfg["color_map"].items()}
    img_dir = os.path.join(out, "range_images")
    os.makedirs(img_dir, exist_ok=True)
    mious = []
    with h5py.File(h5_path, "r") as f:
        for t in stamps[:n_scans]:
            tree, ground = f[t]["tree_trunks_" + t][:], f[t]["ground_" + t][:]
            pts = np.vstack((tree, ground))
            gt = np.r_[np.full(len(tree), 8), np.full(len(ground), 1)]
            rng_img, gt_img = project(pts, gt, color_map)
            _, pred_img = project(pts, ground_baseline(pts), color_map)
            stacked = os.path.join(img_dir, t + ".png")
            cv2.imwrite(stacked, np.vstack((rng_img, gt_img, pred_img)))
            out_stacked = run([os.path.join(SEG, "evaluate_iou.py"), stacked, COLORS_YAML])
            out_sep = run([os.path.join(SEG, "evaluate_iou.py"), os.path.join(img_dir, t + "-ground_truth.png"),
                           os.path.join(img_dir, t + "-pred.png"), COLORS_YAML])
            miou = float(re.search(r"Mean IoU: ([\d.]+)", out_stacked).group(1))
            same = out_stacked == out_sep
            mious.append(miou)
            print("[labels] scan {}: {} | both CLI forms agree: {}".format(
                t, " ".join(out_stacked.strip().splitlines()), same))
            if not same:
                sys.exit(1)
    print("[labels] evaluate_iou: {} scans, mean IoU of the geometric baseline {:.3f}".format(
        len(mious), float(np.mean(mious))))
    if mismatched or max_err > 1e-4:
        sys.exit(1)


if __name__ == "__main__":
    main()
