import math
from dataclasses import dataclass

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Image, LaserScan


@dataclass
class LaneMeasurement:
    center_x: float
    confidence: float
    lane_width_px: float | None


class LaneCenterObstacleNode(Node):
    def __init__(self):
        super().__init__("lane_center_obstacle")

        self.declare_parameter("image_topic", "/image_raw")
        self.declare_parameter("scan_topic", "/scan")
        self.declare_parameter("cmd_vel_topic", "/cmd_vel")
        self.declare_parameter("debug_image_topic", "/a1_lane_center/debug_image")

        self.declare_parameter("base_speed", 0.12)
        self.declare_parameter("slow_speed", 0.07)
        self.declare_parameter("search_speed", 0.03)
        self.declare_parameter("kp_angular", 1.25)
        self.declare_parameter("max_angular", 0.85)
        self.declare_parameter("invert_steering", False)

        self.declare_parameter("roi_top_ratio", 0.48)
        self.declare_parameter("min_white_pixels_per_band", 35)
        self.declare_parameter("default_lane_width_px", 260.0)
        self.declare_parameter("lane_width_alpha", 0.08)

        self.declare_parameter("obstacle_distance", 0.55)
        self.declare_parameter("emergency_distance", 0.25)
        self.declare_parameter("front_angle_deg", 18.0)
        self.declare_parameter("side_angle_deg", 55.0)
        self.declare_parameter("avoid_turn", 0.42)
        self.declare_parameter("avoid_hold_sec", 0.9)
        self.declare_parameter("avoid_side", "auto")

        self.declare_parameter("show_debug_window", False)
        self.declare_parameter("stop_if_lane_lost", True)

        self.bridge = CvBridge()
        self.last_scan: LaserScan | None = None
        self.lane_width_px = float(self.get_parameter("default_lane_width_px").value)
        self.last_center_x: float | None = None
        self.last_seen_time = self.get_clock().now()
        self.avoid_until = self.get_clock().now()
        self.avoid_sign = 0.0

        image_topic = self.get_parameter("image_topic").value
        scan_topic = self.get_parameter("scan_topic").value
        cmd_vel_topic = self.get_parameter("cmd_vel_topic").value
        debug_topic = self.get_parameter("debug_image_topic").value

        self.cmd_pub = self.create_publisher(Twist, cmd_vel_topic, 10)
        self.debug_pub = self.create_publisher(Image, debug_topic, 10)
        self.create_subscription(Image, image_topic, self.on_image, 10)
        self.create_subscription(LaserScan, scan_topic, self.on_scan, 10)

        self.get_logger().info(f"image_topic={image_topic}")
        self.get_logger().info(f"scan_topic={scan_topic}")
        self.get_logger().info(f"cmd_vel_topic={cmd_vel_topic}")
        self.get_logger().info("Put the robot on blocks first. Press Ctrl+C to stop.")

    def on_scan(self, msg: LaserScan):
        self.last_scan = msg

    def on_image(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        measurement, debug = self.detect_lane_center(frame)
        obstacle_state = self.update_obstacle_state()

        twist = self.make_twist(frame.shape[1], measurement, obstacle_state)
        self.cmd_pub.publish(twist)

        self.draw_debug(debug, measurement, obstacle_state, twist)
        self.debug_pub.publish(self.bridge.cv2_to_imgmsg(debug, encoding="bgr8"))

        if bool(self.get_parameter("show_debug_window").value):
            cv2.imshow("a1_lane_center_debug", debug)
            cv2.waitKey(1)

    def detect_lane_center(self, frame: np.ndarray) -> tuple[LaneMeasurement | None, np.ndarray]:
        h, w = frame.shape[:2]
        roi_top = int(h * float(self.get_parameter("roi_top_ratio").value))
        roi = frame[roi_top:h, :]

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, np.array([0, 0, 145]), np.array([179, 90, 255]))
        yellow_mask = cv2.inRange(hsv, np.array([12, 55, 90]), np.array([45, 255, 255]))
        mask = cv2.bitwise_or(white_mask, yellow_mask)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        debug = frame.copy()
        debug[roi_top:h, :, 1] = cv2.max(debug[roi_top:h, :, 1], mask // 2)

        band_count = 6
        band_h = max(1, mask.shape[0] // band_count)
        min_pixels = int(self.get_parameter("min_white_pixels_per_band").value)
        centers = []
        widths = []

        for band_idx in range(band_count):
            y2 = mask.shape[0] - band_idx * band_h
            y1 = max(0, y2 - band_h)
            band = mask[y1:y2, :]
            ys, xs = np.nonzero(band)
            if len(xs) < min_pixels:
                continue

            left_xs = xs[xs < w * 0.48]
            right_xs = xs[xs > w * 0.52]
            center_x = None
            lane_width = None

            if len(left_xs) >= min_pixels and len(right_xs) >= min_pixels:
                left = float(np.median(left_xs))
                right = float(np.median(right_xs))
                lane_width = right - left
                center_x = (left + right) / 2.0
                cv2.circle(debug, (int(left), roi_top + (y1 + y2) // 2), 5, (255, 0, 0), -1)
                cv2.circle(debug, (int(right), roi_top + (y1 + y2) // 2), 5, (0, 0, 255), -1)
            elif len(left_xs) >= min_pixels:
                left = float(np.median(left_xs))
                center_x = left + self.lane_width_px / 2.0
                cv2.circle(debug, (int(left), roi_top + (y1 + y2) // 2), 5, (255, 0, 0), -1)
            elif len(right_xs) >= min_pixels:
                right = float(np.median(right_xs))
                center_x = right - self.lane_width_px / 2.0
                cv2.circle(debug, (int(right), roi_top + (y1 + y2) // 2), 5, (0, 0, 255), -1)

            if center_x is not None:
                weight = band_count - band_idx
                centers.append((center_x, weight))
                if lane_width is not None and 80.0 < lane_width < w * 0.95:
                    widths.append(lane_width)
                cv2.circle(debug, (int(center_x), roi_top + (y1 + y2) // 2), 6, (0, 255, 255), -1)

        if widths:
            alpha = float(self.get_parameter("lane_width_alpha").value)
            new_width = float(np.median(widths))
            self.lane_width_px = (1.0 - alpha) * self.lane_width_px + alpha * new_width

        if not centers:
            return None, debug

        weighted_sum = sum(center * weight for center, weight in centers)
        weight_sum = sum(weight for _, weight in centers)
        center_x = weighted_sum / weight_sum
        confidence = min(1.0, len(centers) / band_count)

        self.last_center_x = center_x
        self.last_seen_time = self.get_clock().now()
        return LaneMeasurement(center_x=center_x, confidence=confidence, lane_width_px=self.lane_width_px), debug

    def update_obstacle_state(self) -> str:
        now = self.get_clock().now()
        if self.last_scan is None:
            return "no_scan"

        emergency_distance = float(self.get_parameter("emergency_distance").value)
        obstacle_distance = float(self.get_parameter("obstacle_distance").value)
        front_angle = math.radians(float(self.get_parameter("front_angle_deg").value))
        side_angle = math.radians(float(self.get_parameter("side_angle_deg").value))

        front_min = self.sector_min(-front_angle, front_angle)
        if front_min < emergency_distance:
            self.avoid_until = now
            return "emergency_stop"

        if front_min < obstacle_distance:
            self.avoid_until = now + rclpy.duration.Duration(
                seconds=float(self.get_parameter("avoid_hold_sec").value)
            )
            configured_side = str(self.get_parameter("avoid_side").value).lower()
            if configured_side == "left":
                self.avoid_sign = 1.0
            elif configured_side == "right":
                self.avoid_sign = -1.0
            else:
                left_clear = self.sector_min(front_angle, side_angle)
                right_clear = self.sector_min(-side_angle, -front_angle)
                self.avoid_sign = 1.0 if left_clear > right_clear else -1.0
            return "avoid"

        if now < self.avoid_until:
            return "avoid"
        self.avoid_sign = 0.0
        return "clear"

    def sector_min(self, start_angle: float, end_angle: float) -> float:
        if self.last_scan is None:
            return float("inf")
        msg = self.last_scan
        values = []
        for i, distance in enumerate(msg.ranges):
            angle = msg.angle_min + i * msg.angle_increment
            if start_angle <= angle <= end_angle and math.isfinite(distance):
                if msg.range_min < distance < msg.range_max:
                    values.append(distance)
        return min(values) if values else float("inf")

    def make_twist(self, image_width: int, measurement: LaneMeasurement | None, obstacle_state: str) -> Twist:
        twist = Twist()
        now = self.get_clock().now()

        if obstacle_state == "emergency_stop":
            return twist

        if measurement is None:
            if bool(self.get_parameter("stop_if_lane_lost").value):
                lost_sec = (now - self.last_seen_time).nanoseconds / 1e9
                if lost_sec > 0.35:
                    return twist
            twist.linear.x = float(self.get_parameter("search_speed").value)
            twist.angular.z = 0.25
            return twist

        image_center = image_width / 2.0
        error = (measurement.center_x - image_center) / image_center
        angular = -float(self.get_parameter("kp_angular").value) * error
        if bool(self.get_parameter("invert_steering").value):
            angular *= -1.0

        speed = float(self.get_parameter("base_speed").value)
        if obstacle_state == "avoid":
            speed = float(self.get_parameter("slow_speed").value)
            angular += self.avoid_sign * float(self.get_parameter("avoid_turn").value)

        max_angular = float(self.get_parameter("max_angular").value)
        twist.linear.x = speed
        twist.angular.z = max(-max_angular, min(max_angular, angular))
        return twist

    def draw_debug(self, frame, measurement, obstacle_state, twist):
        h, w = frame.shape[:2]
        cv2.line(frame, (w // 2, 0), (w // 2, h), (0, 255, 0), 2)
        if measurement is not None:
            cv2.line(frame, (int(measurement.center_x), 0), (int(measurement.center_x), h), (0, 255, 255), 2)
            cv2.putText(frame, f"lane confidence: {measurement.confidence:.2f}", (20, 34),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "lane lost", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(frame, f"obstacle: {obstacle_state}", (20, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"cmd: x={twist.linear.x:.2f}, z={twist.angular.z:.2f}", (20, 102),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    def destroy_node(self):
        self.cmd_pub.publish(Twist())
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = LaneCenterObstacleNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
