import os
from dataclasses import dataclass

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


@dataclass
class BandResult:
    y: int
    left_x: float | None
    right_x: float | None
    center_x: float | None


class LaneCannyGridDebug(Node):
    def __init__(self):
        super().__init__("lane_canny_grid_debug")
        self.declare_parameter("image_topic", "/ascamera_hp60c/camera_publisher/rgb0/image")
        self.declare_parameter("debug_image_topic", "/a1_lane_center/canny_grid_debug")
        self.declare_parameter("save_debug_dir", "~/lane_debug_images")
        self.declare_parameter("save_every_n", 5)
        self.declare_parameter("roi_top_ratio", 0.45)
        self.declare_parameter("grid_cols", 8)
        self.declare_parameter("grid_rows", 6)
        self.declare_parameter("canny_low", 60)
        self.declare_parameter("canny_high", 160)
        self.declare_parameter("min_pixels_per_band", 25)
        self.declare_parameter("default_lane_width_px", 260.0)
        self.declare_parameter("lane_width_alpha", 0.10)

        self.bridge = CvBridge()
        self.frame_count = 0
        self.lane_width_px = float(self.get_parameter("default_lane_width_px").value)

        image_topic = str(self.get_parameter("image_topic").value)
        debug_topic = str(self.get_parameter("debug_image_topic").value)
        self.save_debug_dir = os.path.expanduser(str(self.get_parameter("save_debug_dir").value))
        os.makedirs(self.save_debug_dir, exist_ok=True)

        self.debug_pub = self.create_publisher(Image, debug_topic, 10)
        self.create_subscription(Image, image_topic, self.on_image, 10)

        self.get_logger().info("This node does not publish /cmd_vel. It only checks camera lane detection.")
        self.get_logger().info(f"image_topic={image_topic}")
        self.get_logger().info(f"debug_image_topic={debug_topic}")
        self.get_logger().info(f"saving debug images to {self.save_debug_dir}/latest.jpg")

    def on_image(self, msg: Image):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        debug, center_error, confidence = self.process_frame(frame)

        self.debug_pub.publish(self.bridge.cv2_to_imgmsg(debug, encoding="bgr8"))

        self.frame_count += 1
        save_every_n = int(self.get_parameter("save_every_n").value)
        if save_every_n > 0 and self.frame_count % save_every_n == 0:
            latest = os.path.join(self.save_debug_dir, "latest.jpg")
            cv2.imwrite(latest, debug)
            self.get_logger().info(
                f"lane_center_error_px={center_error:.1f}, confidence={confidence:.2f}, saved={latest}"
            )

    def process_frame(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        roi_top = int(h * float(self.get_parameter("roi_top_ratio").value))
        roi = frame[roi_top:h, :]

        # White/yellow mask first, then Canny. This is more stable on the black track.
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        white_mask = cv2.inRange(hsv, np.array([0, 0, 145]), np.array([179, 95, 255]))
        yellow_mask = cv2.inRange(hsv, np.array([10, 45, 90]), np.array([45, 255, 255]))
        mask = cv2.bitwise_or(white_mask, yellow_mask)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)

        canny_low = int(self.get_parameter("canny_low").value)
        canny_high = int(self.get_parameter("canny_high").value)
        edges = cv2.Canny(mask, canny_low, canny_high)

        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=1)

        debug = frame.copy()
        self.draw_grid(debug, roi_top)

        edge_overlay = np.zeros_like(roi)
        edge_overlay[:, :, 2] = edges
        debug[roi_top:h, :] = cv2.addWeighted(debug[roi_top:h, :], 1.0, edge_overlay, 0.65, 0)

        band_results = self.find_lane_by_grid(edges, image_width=w, roi_top=roi_top)
        center_points = []
        widths = []

        for result in band_results:
            if result.left_x is not None:
                cv2.circle(debug, (int(result.left_x), result.y), 7, (255, 80, 0), -1)
                cv2.putText(debug, "L", (int(result.left_x) - 8, result.y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 80, 0), 2)
            if result.right_x is not None:
                cv2.circle(debug, (int(result.right_x), result.y), 7, (0, 80, 255), -1)
                cv2.putText(debug, "R", (int(result.right_x) - 8, result.y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 80, 255), 2)
            if result.center_x is not None:
                center_points.append((result.center_x, result.y))
                cv2.circle(debug, (int(result.center_x), result.y), 8, (0, 255, 255), -1)
            if result.left_x is not None and result.right_x is not None:
                widths.append(result.right_x - result.left_x)

        if widths:
            alpha = float(self.get_parameter("lane_width_alpha").value)
            measured_width = float(np.median(widths))
            if 80.0 < measured_width < w * 0.95:
                self.lane_width_px = (1.0 - alpha) * self.lane_width_px + alpha * measured_width

        image_center = w / 2.0
        cv2.line(debug, (int(image_center), 0), (int(image_center), h), (0, 255, 0), 2)

        if center_points:
            weights = np.linspace(1.0, 2.0, len(center_points))
            lane_center = float(np.average([p[0] for p in center_points], weights=weights))
            center_error = lane_center - image_center
            confidence = min(1.0, len(center_points) / max(1, int(self.get_parameter("grid_rows").value)))
            cv2.line(debug, (int(lane_center), roi_top), (int(lane_center), h), (0, 255, 255), 3)
            cv2.putText(debug, f"LANE CENTER error={center_error:.1f}px conf={confidence:.2f}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        else:
            center_error = 0.0
            confidence = 0.0
            cv2.putText(debug, "LANE NOT FOUND", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

        cv2.putText(debug, f"estimated lane width={self.lane_width_px:.1f}px",
                    (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(debug, "green=screen center, yellow=detected lane center, red=edge",
                    (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        return debug, center_error, confidence

    def find_lane_by_grid(self, edges: np.ndarray, image_width: int, roi_top: int):
        rows = int(self.get_parameter("grid_rows").value)
        min_pixels = int(self.get_parameter("min_pixels_per_band").value)
        roi_h = edges.shape[0]
        band_h = max(1, roi_h // rows)
        results = []

        for row_from_bottom in range(rows):
            y2 = roi_h - row_from_bottom * band_h
            y1 = max(0, y2 - band_h)
            band = edges[y1:y2, :]
            ys, xs = np.nonzero(band)
            y_mid = roi_top + (y1 + y2) // 2
            left_x = None
            right_x = None
            center_x = None

            if len(xs) >= min_pixels:
                left_candidates = xs[xs < image_width * 0.48]
                right_candidates = xs[xs > image_width * 0.52]
                if len(left_candidates) >= min_pixels:
                    left_x = float(np.median(left_candidates))
                if len(right_candidates) >= min_pixels:
                    right_x = float(np.median(right_candidates))

                if left_x is not None and right_x is not None:
                    center_x = (left_x + right_x) / 2.0
                elif left_x is not None:
                    center_x = left_x + self.lane_width_px / 2.0
                elif right_x is not None:
                    center_x = right_x - self.lane_width_px / 2.0

            results.append(BandResult(y=y_mid, left_x=left_x, right_x=right_x, center_x=center_x))

        return results

    def draw_grid(self, frame: np.ndarray, roi_top: int):
        h, w = frame.shape[:2]
        cols = int(self.get_parameter("grid_cols").value)
        rows = int(self.get_parameter("grid_rows").value)
        color = (90, 90, 90)
        for c in range(cols + 1):
            x = int(w * c / cols)
            cv2.line(frame, (x, roi_top), (x, h), color, 1)
        for r in range(rows + 1):
            y = int(roi_top + (h - roi_top) * r / rows)
            cv2.line(frame, (0, y), (w, y), color, 1)
        cv2.rectangle(frame, (0, roi_top), (w - 1, h - 1), (180, 180, 180), 2)


def main(args=None):
    rclpy.init(args=args)
    node = LaneCannyGridDebug()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
