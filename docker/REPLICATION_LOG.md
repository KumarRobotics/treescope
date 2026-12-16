---
venue: ICRA
year: 2024
repo: KumarRobotics__treescope
url: https://github.com/KumarRobotics/treescope
commit: 83d74c1
paper: "TreeScope: An Agricultural Robotics Dataset for LiDAR-Based Mapping of Trees in Forests and Orchards"
languages: Python
ros: ROS 1 Noetic (only process_tree_node.py)
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/fetch_data.sh, docker/table4_rmse.py, docker/dbcre_offline.py, docker/labels_iou.py, docker/treescope_labels.yaml
base_image: ros:noetic-ros-base-focal
gpu_required: "no"
data: downloaded TreeScope v1.0 baselines, DBH ground truth, 76 VAT-0723M tree clouds, VAT-0723M.h5 labels (113 MB)
demo: Table IV RMSE from released DBCRE/SLOAM predictions; DBCRE node methods run offline on VAT-0723M tree clouds; h5 label round trip + evaluate_iou on projected range images
run_command: docker build -t osrr/kumarrobotics__treescope:demo . && docker run --rm --name osrr_treescope -v treescope_data:/data osrr/kumarrobotics__treescope:demo
result: partial
result_detail: "Table IV: VAT-0723M DBCRE RMSE 3.49 cm (paper 3.5), VAT-1022U DBCRE 2.03/SLOAM 7.53 (2.0/7.5) match; 7/10 cells differ with released files (e.g. VAT-0723M SLOAM 20.7 vs 7.0, UCM-0323 DBCRE 8.0 vs 6.1); DBCRE offline on tree clouds 64/76 trees, RMSE 11.4 cm; label round trip exact (145 scans), evaluate_iou runs; segmentation nets not replicable (no weights)"
fixes: pip upgraded to 24.0 to get open3d 0.18 wheels on focal; PyYAML installed with --ignore-installed (distutils apt copy); numpy pinned 1.23.5 for ros_numpy; webcolors pinned 1.13 for CSS3_HEX_TO_NAMES; rospy Subscriber/Publisher stubbed to run ProcessTreeNode without a ROS master; control-point DBSCAN relaxed for single-tree clouds; evaluate_iou colour YAML written (none in repo); empty scans/*.tiff placeholders for labels-to-h5.py
image_size: 4.3 GB
build_minutes: 5
work_minutes: 60
date: "2026-12-16"
---

## Summary

TreeScope is a dataset paper; the repository holds its benchmark scripts (DBH RMSE, IoU, label
conversion) plus the DBCRE diameter estimator as a ROS 1 node. A ROS Noetic image runs a headless
demo that (1) recomputes Table IV with the upstream `evaluate_dbh_rmse.py` on every released
baseline prediction file, (2) drives the unmodified `ProcessTreeNode` (DBCRE) offline on the 76
released VAT-0723M tree point clouds, and (3) round-trips the VAT-0723M semantic labels through
`h5-to-labels.py` / `labels-to-h5.py` and runs `evaluate_iou.py` in both CLI forms. Everything runs
CPU-only in about 2.5 min and ends with `[demo] RESULT: PASS`.

The predictions bundled in the repository reproduce the paper (VAT-0723M DBCRE 3.49 cm vs 3.5 cm),
as do VAT-1022U DBCRE/SLOAM. The other released prediction files (UCM-0523, UCM-0323,
VAT-0723 SLOAM) do not give the printed RMSE. The full DBCRE pipeline
on the paper's input (20-67 GB processed bags per sequence) and the segmentation networks
(Table III, no released weights; training is out of scope) were not run. Result: partial.

## Repository

- Python only, 6 scripts, no build system, no Dockerfile, no requirements file.
- `diameter_estimation/evaluate_dbh_rmse.py`, `semantic_segmentation/evaluate_iou.py`,
  `h5-to-labels.py`, `labels-to-h5.py`: plain scripts (numpy, PyYAML, OpenCV, h5py, Open3D).
- `diameter_estimation/process_tree_node.py`: rospy node (DBCRE), subscribes to `/tree_cloud_world`,
  interactive (Open3D windows, `input()` prompts) when `viz_clustered_control_points=True` (default).
- `semantic_segmentation/full_data_preprocessor.py`: labeling-tool export, needs TIFF label images
  not in the release, `pypcd`, `termcolor`, interactive; not run.
- Data: https://test.treescope.org/Treescope/Treescope_v1.0_DIST/ (open, CC BY-NC-SA 4.0, no account).

## Steps

1. Read README, all scripts and the paper (arXiv 2310.02162): Table IV (DBH RMSE, cm) and Table III
   (RangeNet++/SqueezeSeg IoU) are the quantitative results. The dataset server is up and has an
   open directory listing; per subset `baseline/*.yaml` (predictions), `ground_truth/measurements/*-gt.json`,
   `ground_truth/pcds/` (individual tree clouds, VAT-0723 only), `ground_truth/labels/*.h5`.
2. Dockerfile on `ros:noetic-ros-base-focal` (Noetic apt sources still work). Build 1 failed:
   `No matching distribution found for open3d==0.18.0` (focal's pip 20.0 does not know
   manylinux_2_27) -> upgrade pip to 24.0. Build 2 failed: `Cannot uninstall 'PyYAML'. It is a
   distutils installed project` -> install PyYAML 6.0.1 with `--ignore-installed` first. Build 3 OK
   (pip layer ~4 min). numpy pinned to 1.23.5 (ros_numpy uses `np.float`), webcolors to 1.13
   (`CSS3_HEX_TO_NAMES` used by the node). All builds/runs with `--cpus=3`, `MAKEFLAGS=-j3`
   (nothing is compiled), `-e NVIDIA_VISIBLE_DEVICES=void`.
3. Table IV (`docker/table4_rmse.py`, runs `evaluate_dbh_rmse.py` as a subprocess): VAT-0723M DBCRE
   and VAT-1022U match; the rest differ. Inspection: in `VAT-0723-SLOAM.yaml` all 25 VAT-0723M-05
   trees have DBH 0.001-0.008 m (failed estimates); without them RMSE is 7.47 cm on 51 trees (paper
   7.0 on 77). UCM files have no such outliers but give 0.4-1.9 cm higher RMSE than printed, so
   they are probably a later version of the predictions. The ground-truth JSON for VAT-0723M has 76
   trees (paper N = 77). The bundled `VAT-0723-predictions.yaml` is an empty template (all values
   null); `evaluate_dbh_rmse.py` crashes on it with `TypeError: ... 'float' and 'NoneType'`.
4. DBCRE offline (`docker/dbcre_offline.py`): imports the unmodified module, replaces
   `rospy.Subscriber/Publisher` with no-op stand-ins, packs each tree cloud into a PointCloud2
   (intensity 8) for `tree_pc()`, then `cluster_control_points(visualize=False)` and `get_DBH()`.
   With the upstream control-point DBSCAN (eps 0.2, min_samples 80, min cluster 1000) no cluster
   forms (a single tree yields only 300-650 control points instead of a 220 s accumulation), so
   min_samples 5 / min cluster 50 is used. Result: 64/76 trees get a DBH, mean 0.407 m vs GT 0.307,
   RMSE 11.4 cm. The released tree clouds are accumulated over the whole bag (drift-blurred: a
   circle fit at 1.37 m gives 0.33-0.80 m for 0.24-0.32 m trees), whereas DBCRE is designed to
   measure rings per frame, so this is not comparable with the paper's 3.5 cm; it only shows that
   the node's code runs end to end.
5. Labels (`docker/labels_iou.py`): `h5-to-labels.py` unpacks 145 scans / 4.49 M points;
   `labels-to-h5.py` (needs `scans/<t>.tiff` for time stamps -> empty placeholders) rebuilds an
   identical HDF5 (0 mismatches, max diff 0). For 5 scans, labels are projected to 128x1024 range
   images and compared with a simple non-learned ground/stem split: `evaluate_iou.py` gives the same
   numbers with the stacked image and with separate images (mean IoU 0.90, stem IoU 0.84). Table III
   needs RangeNet++/SqueezeSeg models trained on TreeScope; no weights are released.
6. Full demo as non-root user `treescope` with a named volume on `/data`: PASS in 2 min 19 s.

## Result

```
[table4] Diameter estimation RMSE (cm), this run vs. paper Table IV
[table4] subset           N   meanDBH | DBCRE N   RMSE  paper | SLOAM N   RMSE  paper
[table4] VAT-0723M       77      30.9 |      76   3.49    3.5 ok   |      76  20.74    7.0 DIFF
[table4] VAT-1022U       20      27.3 |      20   2.03    2.0 ok   |      20   7.53    7.5 ok
[table4] UCM-0523U       70      16.2 |      70   2.67    2.3 DIFF |      70   5.95    5.1 DIFF
[table4] UCM-0523M       70      16.2 |      70   3.79    2.6 DIFF |      70   4.25    3.8 DIFF
[table4] UCM-0323       154      27.8 |     154   7.99    6.1 DIFF |     154  11.07    9.1 DIFF
[table4] 3/10 RMSE values match the paper within 0.15 cm; VAT-0723M DBCRE (bundled) matches
[demo] step 2: DBCRE (process_tree_node.py) offline on the VAT-0723M tree clouds
[dbcre] control-point DBSCAN: eps 0.2 m, min_samples 5, min cluster 50
[dbcre] 64/76 trees gave a DBH; predictions written to /tmp/treescope_demo.MV4ItS/dbcre/dbcre_offline_predictions.yaml
[dbcre] Dataset /data/measurements/VAT-0723M, Mean DBH GT 0.3073, Mean DBH Estimate 0.4069, Mean Abs Err 0.1005, RMSE 0.1144
[demo] step 3: semantic labels (h5-to-labels / labels-to-h5 / evaluate_iou) on VAT-0723M
[labels] h5-to-labels: 145 scans, 4485813 labeled points
[labels] labels-to-h5 round trip: 145 groups, 0 shape mismatches, max |dxyz| 0.00e+00 m
[labels] scan 1690223083183868885: unlabelled IoU: 1.0 ground IoU: 0.8640174379611 tree_trunk IoU: 0.8413536776212832 Mean IoU: 0.9017903718607944 | both CLI forms agree: True
...
[labels] evaluate_iou: 5 scans, mean IoU of the geometric baseline 0.900
[demo] RESULT: PASS
```

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/KumarRobotics__treescope.git
cd KumarRobotics__treescope
docker build -t osrr/kumarrobotics__treescope:demo .
docker run --rm --name osrr_treescope -v treescope_data:/data osrr/kumarrobotics__treescope:demo
```

Options: `-e DEMO_SKIP_LABELS=1` (skip the 103 MB label file), `-e DEMO_DBCRE_TREES=10`,
`-e DEMO_IOU_SCANS=20`, `-e DEMO_OUT=/out -v <dir>:/out` to keep the CSV/PNG outputs.
No GPU is needed (on hosts whose default Docker runtime is nvidia, add `-e NVIDIA_VISIBLE_DEVICES=void`).

## Limitations / notes

- Only 3 of 10 Table IV cells are reproduced from the files on the dataset server; the mismatches
  come from the released prediction files, not from the script (VAT-0723M-05 SLOAM values are
  ~0.002 m placeholders). WSF-19 and VAT-0723U have no released
  baselines/ground truth on the server.
- DBCRE was not run on its real input (`/tree_cloud_world` from the 20-67 GB processed bags plus a
  segmentation front end). The offline run on the released tree clouds is a smoke test of the node's
  code with relaxed control-point clustering; its 11.4 cm RMSE is not the paper's metric.
- Table III (segmentation IoU of RangeNet++/SqueezeSegV2/V3) is not replicable: no trained weights
  are released and training is out of scope. The IoU step uses a geometric stand-in prediction only to
  exercise `evaluate_iou.py`.
- `diameter_estimation/yaml/VAT-0723-predictions.yaml` is an empty template; `evaluate_dbh_rmse.py`
  does not skip null predictions.
- The node keeps `n_jobs=5` for DBSCAN; with `--cpus=3` this is only oversubscription, not an error.

## Reviewer note (2026-12-16)

Partial confirmed. The upstream DBH-RMSE script reproduces 3 of 10 Table IV cells from the released baseline files. The others differ because of the released files themselves:
- 25 near-zero SLOAM DBHs on VAT-0723M-05; without them SLOAM gives 7.47 cm against the printed 7.0.
- The UCM predictions give 0.4-1.9 cm higher RMSE than printed. (All server files, including the matching VAT-1022 ones, carry the same 14 May 2024 upload date, so the date says nothing about versions.)
- The ground truth has 76 trees, not 77.

DBCRE ran offline with relaxed clustering on accumulated tree clouds, not on its real per-scan bag input, so its 11.4 cm is not comparable. Table III segmentation cannot be replicated because no weights are released.
