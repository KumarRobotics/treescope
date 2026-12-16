# TreeScope benchmark scripts (ICRA 2024) -- headless, CPU-only demo image.
#
# Base: ROS 1 Noetic on Ubuntu 20.04 (Python 3.8), because
# diameter_estimation/process_tree_node.py (the DBCRE diameter estimator) is a
# rospy node that imports rospy, sensor_msgs and ros_numpy. The other scripts
# (evaluate_dbh_rmse.py, evaluate_iou.py, h5-to-labels.py, labels-to-h5.py)
# only need numpy, PyYAML, OpenCV, h5py and Open3D.
#
# Build (from the repository root):
#   docker build -t osrr/kumarrobotics__treescope:demo .
#
# Run the demo (downloads ~110 MB of TreeScope ground truth / baselines from
# test.treescope.org on first run; mount a volume on /data to cache them):
#   docker run --rm --name osrr_treescope -v treescope_data:/data \
#     osrr/kumarrobotics__treescope:demo
# It prints "[demo] RESULT: PASS" (exit 0) or "[demo] RESULT: FAIL" (exit 1).
# The steps (see docker/run_demo.sh):
#   1. Table IV: evaluate_dbh_rmse.py on the released DBCRE / SLOAM predictions
#      vs. field-measured DBH for VAT-0723M, VAT-1022U, UCM-0523U/M, UCM-0323M.
#   2. DBCRE ring extraction (ProcessTreeNode from process_tree_node.py, run
#      offline without a ROS master) on the 76 released VAT-0723M tree clouds.
#   3. Semantic labels: h5-to-labels.py / labels-to-h5.py round trip on
#      VAT-0723M.h5, then evaluate_iou.py (both CLI forms) on range images
#      projected from those labels.
# Options: -e DEMO_SKIP_LABELS=1 (skip step 3 and the 103 MB download),
#          -e TREESCOPE_DATA=/path (download cache, default /data),
#          -e DEMO_OUT=/path (outputs, default a fresh temporary directory).
FROM ros:noetic-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    MAKEFLAGS=-j3

RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-noetic-ros-numpy python3-pip python3-yaml curl ca-certificates \
        libgl1 libgomp1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# numpy < 1.24: ros_numpy (Noetic) still uses the removed np.float alias.
# webcolors < 1.14: process_tree_node.py uses webcolors.CSS3_HEX_TO_NAMES.
# Focal's pip 20.0 cannot see the manylinux_2_27 Open3D wheels, so upgrade pip first.
# Open3D pulls a newer PyYAML than the distutils-installed apt one: install it beside it.
RUN python3 -m pip install --no-cache-dir "pip==24.0" \
    && python3 -m pip install --no-cache-dir --ignore-installed "PyYAML==6.0.1" \
    && python3 -m pip install --no-cache-dir \
        "numpy==1.23.5" "scikit-learn==1.3.2" "open3d==0.18.0" "h5py==3.10.0" \
        "opencv-python-headless==4.8.1.78" "webcolors==1.13" "pandas==2.0.3" \
        "matplotlib==3.7.5"

COPY . /opt/treescope
RUN useradd -m -u 1000 treescope && mkdir -p /data && chown treescope /data \
    && chmod +x /opt/treescope/docker/*.sh

ENV TREESCOPE_DATA=/data MPLBACKEND=Agg
WORKDIR /opt/treescope
USER treescope
CMD ["/opt/treescope/docker/run_demo.sh"]
