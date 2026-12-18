#!/usr/bin/env python3
from array import array
import math
import os
import time
import cv2
import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PointStamped, Twist
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener
from ultralytics import YOLO
from visualization_msgs.msg import Marker, MarkerArray

try:
    from tf2_geometry_msgs import do_transform_point
except Exception:
    do_transform_point = None


def imgmsg_to_bgr(msg: Image) -> np.ndarray:
    enc = msg.encoding.lower()
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.step))
    if enc in ('rgb8', 'bgr8'):
        mat = raw[:, :msg.width * 3].reshape((msg.height, msg.width, 3))
        return cv2.cvtColor(mat, cv2.COLOR_RGB2BGR) if enc == 'rgb8' else mat.copy()
    if enc in ('rgba8', 'bgra8'):
        mat = raw[:, :msg.width * 4].reshape((msg.height, msg.width, 4))
        code = cv2.COLOR_RGBA2BGR if enc == 'rgba8' else cv2.COLOR_BGRA2BGR
        return cv2.cvtColor(mat, code)
    if enc == 'mono8':
        mat = raw[:, :msg.width]
        return cv2.cvtColor(mat, cv2.COLOR_GRAY2BGR)
    raise ValueError(f'Unsupported RGB encoding: {msg.encoding}')


def imgmsg_to_depth(msg: Image) -> np.ndarray:
    enc = msg.encoding.lower()
    raw = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.step))
    if enc in ('32fc1', '32f'):
        dt = np.dtype('>f4' if msg.is_bigendian else '<f4')
        return raw[:, :msg.width * 4].copy().view(dt).reshape((msg.height, msg.width)).astype(np.float32, copy=False)
    if enc in ('16uc1', '16u'):
        dt = np.dtype('>u2' if msg.is_bigendian else '<u2')
        return raw[:, :msg.width * 2].copy().view(dt).reshape((msg.height, msg.width)).astype(np.float32) * 0.001
    raise ValueError(f'Unsupported depth encoding: {msg.encoding}')


def bgr_to_imgmsg(frame: np.ndarray, header) -> Image:
    out = Image()
    out.header = header
    out.height = int(frame.shape[0])
    out.width = int(frame.shape[1])
    out.encoding = 'bgr8'
    out.is_bigendian = 0
    out.step = int(frame.shape[1] * 3)
    buf = array('B')
    buf.frombytes(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    out.data = buf
    return out


def rotate_point_by_tf(pt_cam: PointStamped, tf) -> PointStamped:
    if do_transform_point is not None:
        try:
            return do_transform_point(pt_cam, tf)
        except Exception:
            pass

    q = tf.transform.rotation
    t = tf.transform.translation
    ux, uy, uz, w = q.x, q.y, q.z, q.w
    vx, vy, vz = pt_cam.point.x, pt_cam.point.y, pt_cam.point.z

    t1x = 2.0 * (uy * vz - uz * vy)
    t1y = 2.0 * (uz * vx - ux * vz)
    t1z = 2.0 * (ux * vy - uy * vx)

    out = PointStamped()
    out.header.frame_id = tf.header.frame_id
    out.header.stamp = pt_cam.header.stamp
    out.point.x = float(t.x + vx + w * t1x + (uy * t1z - uz * t1y))
    out.point.y = float(t.y + vy + w * t1y + (uz * t1x - ux * t1z))
    out.point.z = float(t.z + vz + w * t1z + (ux * t1y - uy * t1x))
    return out


class YoloLobbyFollower(Node):
    def __init__(self):
        super().__init__('yolo_follower')
        weights = os.path.expanduser('~/yolov8n.pt')
        self.model = YOLO(weights if os.path.exists(weights) else 'yolov8n.pt')

        self.depth_img = None
        self.fx = 554.3
        self.fy = 554.3
        self.cx = 320.0
        self.cy = 240.0
        self.standoff = 1.4
        self.start_time = time.monotonic()
        self.last_person_time = 0.0
        self.last_goal_time = 0.0
        self.last_goal_xy = None
        self.last_warn_time = 0.0
        self.searching = False
        self.goal_handle = None
        self.search_timeout = 4.0

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')

        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_annotated = self.create_publisher(Image, '/yolo/annotated_image', 10)
        self.pub_target_pt = self.create_publisher(PointStamped, '/yolo/target_point', 10)
        self.pub_markers = self.create_publisher(MarkerArray, '/yolo/target_markers', 10)

        self.create_subscription(CameraInfo, '/rgbd_camera/camera_info', self.info_cb, 10)
        self.create_subscription(Image, '/rgbd_camera/depth_image', self.depth_cb, 10)
        self.create_subscription(Image, '/rgbd_camera/image', self.rgb_cb, 10)
        self.create_timer(0.25, self.search_cb)

        tf_mode = 'tf2_geometry_msgs' if do_transform_point is not None else 'quaternion-fallback'
        self.get_logger().info(f'3D RGB-D YOLO follower ready (pure-numpy bridge, TF mode: {tf_mode}).')

    def info_cb(self, msg: CameraInfo):
        if msg.k[0] > 0.0 and msg.k[4] > 0.0:
            self.fx = float(msg.k[0])
            self.cx = float(msg.k[2])
            self.fy = float(msg.k[4])
            self.cy = float(msg.k[5])

    def depth_cb(self, msg: Image):
        try:
            self.depth_img = imgmsg_to_depth(msg)
        except Exception as exc:
            self.get_logger().warn(f'Depth decode error: {exc}')

    def stop_robot(self):
        self.pub_cmd.publish(Twist())

    def goal_response_cb(self, future):
        try:
            handle = future.result()
            if handle.accepted:
                self.goal_handle = handle
        except Exception:
            pass

    def search_cb(self):
        now = time.monotonic()
        last_seen = self.last_person_time if self.last_person_time > 0.0 else self.start_time
        if now - last_seen > self.search_timeout:
            if not self.searching:
                self.searching = True
                self.last_goal_xy = None
                if self.goal_handle is not None:
                    try:
                        self.goal_handle.cancel_goal_async()
                    except Exception:
                        pass
                    self.goal_handle = None
                self.get_logger().info('Person out of view - auto-scanning in place...')
            tw = Twist()
            tw.angular.z = 0.55
            self.pub_cmd.publish(tw)

    def publish_target_markers(self, px: float, py: float, pz: float,
                               gx: float, gy: float, dist: float):
        stamp = self.get_clock().now().to_msg()
        ttl = Duration(sec=2, nanosec=0)
        pin_z = float(max(0.9, min(2.2, pz)))

        arr = MarkerArray()

        sphere = Marker()
        sphere.header.frame_id = 'map'
        sphere.header.stamp = stamp
        sphere.ns = 'person_target'
        sphere.id = 0
        sphere.type = Marker.SPHERE
        sphere.action = Marker.ADD
        sphere.lifetime = ttl
        sphere.pose.position.x = float(px)
        sphere.pose.position.y = float(py)
        sphere.pose.position.z = pin_z
        sphere.pose.orientation.w = 1.0
        sphere.scale.x = 0.36
        sphere.scale.y = 0.36
        sphere.scale.z = 0.36
        sphere.color.r = 0.05
        sphere.color.g = 1.0
        sphere.color.b = 0.35
        sphere.color.a = 0.95
        arr.markers.append(sphere)

        pillar = Marker()
        pillar.header.frame_id = 'map'
        pillar.header.stamp = stamp
        pillar.ns = 'person_beam'
        pillar.id = 1
        pillar.type = Marker.CYLINDER
        pillar.action = Marker.ADD
        pillar.lifetime = ttl
        pillar.pose.position.x = float(px)
        pillar.pose.position.y = float(py)
        pillar.pose.position.z = float(pin_z / 2.0)
        pillar.pose.orientation.w = 1.0
        pillar.scale.x = 0.10
        pillar.scale.y = 0.10
        pillar.scale.z = pin_z
        pillar.color.r = 0.05
        pillar.color.g = 1.0
        pillar.color.b = 0.35
        pillar.color.a = 0.40
        arr.markers.append(pillar)

        text = Marker()
        text.header.frame_id = 'map'
        text.header.stamp = stamp
        text.ns = 'person_label'
        text.id = 2
        text.type = Marker.TEXT_VIEW_FACING
        text.action = Marker.ADD
        text.lifetime = ttl
        text.pose.position.x = float(px)
        text.pose.position.y = float(py)
        text.pose.position.z = float(pin_z + 0.48)
        text.pose.orientation.w = 1.0
        text.scale.z = 0.24
        text.color.r = 1.0
        text.color.g = 1.0
        text.color.b = 1.0
        text.color.a = 1.0
        text.text = f'PERSON {dist:.2f}m\n({px:.1f}, {py:.1f}, {pz:.1f})'
        arr.markers.append(text)

        goal_disc = Marker()
        goal_disc.header.frame_id = 'map'
        goal_disc.header.stamp = stamp
        goal_disc.ns = 'nav2_goal'
        goal_disc.id = 3
        goal_disc.type = Marker.CYLINDER
        goal_disc.action = Marker.ADD
        goal_disc.lifetime = ttl
        goal_disc.pose.position.x = float(gx)
        goal_disc.pose.position.y = float(gy)
        goal_disc.pose.position.z = 0.03
        goal_disc.pose.orientation.w = 1.0
        goal_disc.scale.x = 0.50
        goal_disc.scale.y = 0.50
        goal_disc.scale.z = 0.04
        goal_disc.color.r = 0.10
        goal_disc.color.g = 0.78
        goal_disc.color.b = 1.0
        goal_disc.color.a = 0.80
        arr.markers.append(goal_disc)

        self.pub_markers.publish(arr)

    def process_3d_target(self, x_cam: float, y_cam: float, z_cam: float):
        now = time.monotonic()
        pt_cam = PointStamped()
        pt_cam.header.frame_id = 'camera_link'
        pt_cam.header.stamp = self.get_clock().now().to_msg()
        pt_cam.point.x = float(x_cam)
        pt_cam.point.y = float(y_cam)
        pt_cam.point.z = float(z_cam)

        try:
            tf_cam_to_map = self.tf_buffer.lookup_transform('map', 'camera_link', rclpy.time.Time())
            tf_base_to_map = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
        except Exception:
            if now - self.last_warn_time > 3.0:
                self.get_logger().warn('Waiting for map -> camera_link / base_footprint TF...')
                self.last_warn_time = now
            return None

        pt_map = rotate_point_by_tf(pt_cam, tf_cam_to_map)
        pt_map.header.frame_id = 'map'
        pt_map.header.stamp = self.get_clock().now().to_msg()
        self.pub_target_pt.publish(pt_map)

        px, py, pz = pt_map.point.x, pt_map.point.y, pt_map.point.z
        rx = tf_base_to_map.transform.translation.x
        ry = tf_base_to_map.transform.translation.y
        dx, dy = px - rx, py - ry
        dist = math.hypot(dx, dy)
        goal_dist = max(0.0, dist - self.standoff)
        yaw = math.atan2(dy, dx)
        gx = rx + goal_dist * math.cos(yaw)
        gy = ry + goal_dist * math.sin(yaw)

        self.publish_target_markers(px, py, pz, gx, gy, dist)

        if now - self.last_goal_time >= 1.5 and self.nav_client.server_is_ready():
            moved_enough = (
                self.last_goal_xy is None or
                math.hypot(gx - self.last_goal_xy[0], gy - self.last_goal_xy[1]) >= 0.35
            )
            if moved_enough:
                goal = NavigateToPose.Goal()
                goal.pose.header.frame_id = 'map'
                goal.pose.header.stamp = self.get_clock().now().to_msg()
                goal.pose.pose.position.x = float(gx)
                goal.pose.pose.position.y = float(gy)
                goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
                goal.pose.pose.orientation.w = math.cos(yaw / 2.0)

                future = self.nav_client.send_goal_async(goal)
                future.add_done_callback(self.goal_response_cb)
                self.last_goal_time = now
                self.last_goal_xy = (gx, gy)
                self.get_logger().info(
                    f'3D Target map ({px:.2f}, {py:.2f}, {pz:.2f}) -> Goal ({gx:.2f}, {gy:.2f}) | dist={dist:.2f}m'
                )
        elif now - self.last_warn_time > 3.0 and not self.nav_client.server_is_ready():
            self.get_logger().warn('Waiting for Nav2 navigate_to_pose server...')
            self.last_warn_time = now

        return (px, py, pz)

    def rgb_cb(self, msg: Image):
        try:
            frame = imgmsg_to_bgr(msg)
        except Exception as exc:
            self.get_logger().warn(f'RGB decode error: {exc}')
            return

        results = self.model.predict(frame, classes=[0], conf=0.30, verbose=False)
        best = None
        best_area = 0

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                area = (x2 - x1) * (y2 - y1)
                if area > best_area:
                    best_area = area
                    best = (x1, y1, x2, y2)

        if best is not None:
            self.last_person_time = time.monotonic()
            if self.searching:
                self.searching = False
                self.stop_robot()
                self.get_logger().info('Person locked - switching back to Nav2 3D follow.')

            x1, y1, x2, y2 = best
            u = 0.5 * (x1 + x2)
            v = 0.5 * (y1 + y2)
            label = 'person'
            coord_text = None

            if self.depth_img is not None:
                h, w = self.depth_img.shape[:2]
                rx1 = max(0, int(x1 + 0.3 * (x2 - x1)))
                rx2 = min(w, int(x2 - 0.3 * (x2 - x1)))
                ry1 = max(0, int(y1 + 0.3 * (y2 - y1)))
                ry2 = min(h, int(y2 - 0.3 * (y2 - y1)))
                if rx2 > rx1 and ry2 > ry1:
                    roi = self.depth_img[ry1:ry2, rx1:rx2]
                    valid = roi[np.isfinite(roi) & (roi > 0.25) & (roi < 15.0)]
                    if valid.size > 0:
                        depth = float(np.median(valid))
                        y_cam = -(u - self.cx) * depth / self.fx
                        z_cam = -(v - self.cy) * depth / self.fy
                        label = f'person {depth:.2f}m'
                        map_xyz = self.process_3d_target(depth, y_cam, z_cam)
                        if map_xyz is not None:
                            coord_text = f'map: ({map_xyz[0]:.1f}, {map_xyz[1]:.1f}, {map_xyz[2]:.1f})m'

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(frame, label, (x1, max(66, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2)
            if coord_text is not None:
                (tw, th), _ = cv2.getTextSize(coord_text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
                cv2.rectangle(frame, (10, 10), (10 + tw + 16, 10 + th + 16), (20, 20, 20), -1)
                cv2.putText(frame, coord_text, (18, 10 + th + 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 220, 255), 2)
        elif self.searching:
            cv2.putText(frame, 'SCANNING FOR PERSON...', (16, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

        self.pub_annotated.publish(bgr_to_imgmsg(frame, msg.header))


def main():
    rclpy.init()
    node = YoloLobbyFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.stop_robot()
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
