# 🤖 Autonomous 3D RGB-D Person-Following Robot 

[![ROS 2 Jazzy](https://img.shields.io/badge/ROS_2-Jazzy_Jalisco-22314E?logo=ros&logoColor=white)](https://docs.ros.org/en/jazzy/)
[![Gazebo Harmonic](https://img.shields.io/badge/Gazebo-Harmonic-FF6C37?logo=gazebo&logoColor=white)](https://gazebosim.org/)
[![Nav2](https://img.shields.io/badge/Navigation-Nav2-00ADD8)](https://docs.nav2.org/)
[![YOLOv8](https://img.shields.io/badge/Perception-YOLOv8-111F68)](https://github.com/ultralytics/ultralytics)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)

An autonomous mobile robot built with **ROS 2 Jazzy**, **Gazebo Harmonic**, **YOLOv8**, **SLAM Toolbox**, and **Nav2** that tracks and follows a walking human through a cluttered, dynamic lobby environment using **true 3D spatial perception** and **obstacle-aware path planning**.

> **Series Context:** This is **Project 3 of 3** in an autonomous mobile robotics progression:
> * **Project 1/3:** Rule-Based Color & AprilTag Pallet Docking (`OpenCV` + `/cmd_vel`)
> * **Project 2/3:** Monocular Semantic Person Following (`YOLOv8` 2D bounding-box gap control)
> * **Project 3/3 (This Repo):** **3D RGB-D Spatial Awareness + Live SLAM + Nav2 Autonomous Navigation**

---

## 🚀 The Technical Leap: 

| Feature | Project 2 (Monocular Warehouse) | Project 3 (3D RGB-D Lobby) |
| :--- | :--- | :--- |
| **Perception** | 2D RGB Bounding Box (`bbox_h` estimate) | **Aligned RGB-D Depth Projection** ($X, Y, Z$ in meters) |
| **Coordinate Frame** | Camera pixel space ($u, v$) | **Persistent `map`-frame** via `tf2_ros` |
| **Mapping** | None (blind to environment) | **Live 2D SLAM** via `slam_toolbox` + 2D LiDAR |
| **Motion Control** | Reactive `/cmd_vel` steering | **Nav2 Stack** (`RegulatedPurePursuitController`) |
| **Obstacle Avoidance** | None | **Global & Local Costmaps** routing around pillars/furniture |
| **Visualization** | 2D annotated camera feed | **Multi-layer RViz2** (`PointCloud2`, `SLAM`, `LiDAR`, `MarkerArray`, `Path`) |

---

## 🧠 System Architecture

```text
[RGB-D Camera] ──► YOLOv8 + Median Depth ──► 3D Point (camera_link)
                                                     │
                                                     ▼  tf2_ros transform
                                             map-frame Target (X, Y, Z)
                                                     │
                    ┌────────────────────────────────┴────────────────────────────────┐
                    ▼                                                                 ▼
        RViz2 MarkerArray Beacon                                      Nav2 Action Goal (1.4m Standoff)
        (/yolo/target_markers)                                                (/navigate_to_pose)
                                                                                      │
[2D LiDAR] ──► slam_toolbox ──► Live /map & Costmaps ─────────────────────────────────┘
```

### Key Engineering Highlights
1. **Pure-NumPy ROS 2 ↔ OpenCV Bridge:** Implemented custom `imgmsg_to_bgr`, `imgmsg_to_depth`, and `bgr_to_imgmsg` converters to completely bypass `cv_bridge` vs. **NumPy 2.x** `ImportError`/segfault conflicts in modern Python virtual environments.
2. **Quaternion Rotation Fallback:** Includes a pure-Python quaternion-to-point transform fallback alongside `tf2_geometry_msgs` for resilient coordinate transformations across venv boundaries.
3. **Robust Depth Sampling:** Samples the median depth from the central **40% ROI** of the YOLOv8 bounding box, filtering out invalid/infinite values and background clutter.
4. **Autonomous Recovery Behavior:** When the target is occluded behind pillars or exits the field of view for $> 4.0\text{ s}$, active Nav2 goals are canceled and the robot executes a controlled in-place **360° search sweep** until re-lock.
5. **Upward Camera Pitch & Standoff Tuning:** Tilted `camera_link` upward by **$+8^\circ$** (`rpy="0 -0.14 0"`) with a **$1.4\text{ m}$ standoff distance** to maintain full-body tracking and generate clear Nav2 global plans around lobby obstacles.

---

## 📂 Package Structure

```text
lobby_follower/
├── config/
│   ├── gz_bridge.yaml        # ROS 2 <-> Gazebo topic bridge (incl. PointCloud2)
│   └── lobby_3d.rviz         # Pre-configured dark-theme RViz2 layout
├── description/
│   └── robot.urdf.xacro      # Differential-drive robot with 2D LiDAR & tilted RGB-D camera
├── launch/
│   └── bringup.launch.py     # Unified launcher for Gazebo, SLAM, Nav2, and YOLO
├── scripts/
│   └── yolo_follower.py      # 3D RGB-D perception, tf2 transform, markers & Nav2 client
└── worlds/
    └── modern_lobby.sdf      # Custom lobby with pillars, desk, divider & 69s walking actor
```

---

## 🛠️ Tech Stack & Prerequisites

* **OS:** Ubuntu 24.04 (WSL2 or Native)
* **Middleware:** ROS 2 Jazzy Jalisco
* **Simulation:** Gazebo Harmonic (`ros_gz_bridge`, `ros_gz_sim`)
* **Navigation & Mapping:** `nav2_bringup`, `slam_toolbox`
* **Perception:** `ultralytics` (YOLOv8n), `opencv-python`, `numpy`

---

## ▶️ Quick Start

### 1. Clone & Build
```bash
mkdir -p ~/p3_fresh_ws/src
cd ~/p3_fresh_ws/src
git clone https://github.com/SuntonUthayasri/ros2-rgbd-nav2-follower.git lobby_follower
cd ~/p3_fresh_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select lobby_follower
```

### 2. Launch Full Stack (Terminal 1)
```bash
source ~/yolo_venv/bin/activate
source /opt/ros/jazzy/setup.bash
source ~/p3_fresh_ws/install/setup.bash
ros2 launch lobby_follower bringup.launch.py
```

### 3. Open Pre-Configured 3D RViz2 (Terminal 2)
```bash
source /opt/ros/jazzy/setup.bash
source ~/p3_fresh_ws/install/setup.bash
ros2 run rviz2 rviz2 -d ~/p3_fresh_ws/src/lobby_follower/config/lobby_3d.rviz --ros-args -p use_sim_time:=true
```

### 4. View Live Annotated Camera Feed (Terminal 3)
```bash
source /opt/ros/jazzy/setup.bash
source ~/p3_fresh_ws/install/setup.bash
ros2 run rqt_image_view rqt_image_view /yolo/annotated_image
```

---

## 📡 Key ROS 2 Topics

| Topic | Message Type | Description |
| :--- | :--- | :--- |
| `/rgbd_camera/image` | `sensor_msgs/Image` | Raw RGB feed from tilted camera |
| `/rgbd_camera/depth_image` | `sensor_msgs/Image` | Aligned 32-bit float depth map |
| `/rgbd_camera/points` | `sensor_msgs/PointCloud2` | Colored 3D point cloud in RViz2 |
| `/yolo/annotated_image` | `sensor_msgs/Image` | HUD with bounding box, depth & `map` coords |
| `/yolo/target_point` | `geometry_msgs/PointStamped` | 3D target coordinates in `map` frame |
| `/yolo/target_markers` | `visualization_msgs/MarkerArray` | Glowing 3D beacon pin & Nav2 goal disc |
| `/plan` | `nav_msgs/Path` | Nav2 global path curving around obstacles |

---
