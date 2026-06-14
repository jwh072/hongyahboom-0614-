'''
车身中轴线标定程序 Calibration program for the central axis of the vehicle body
'''
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os
from colorama import Fore
import yaml
import os
from ament_index_python.packages import get_package_share_directory
from colorama import Fore
from .utils.common_tools import get_rgb_topic,play_audio
class Cali_Midline(Node):
    def __init__(self):
        super().__init__('cali_midline')
        rgb_topic=get_rgb_topic()
        self.declare_parameter("config_file", os.path.join(get_package_share_directory("auto_drive"), 'config',"midline_points.yaml"))
        self.config_file = self.get_parameter("config_file").get_parameter_value().string_value
        print(Fore.GREEN+self.config_file+Fore.RESET)
        
        # ros通信 ros communication
        self.subscription = self.create_subscription(Image, rgb_topic, self.image_callback, 5)
        self.bridge = CvBridge()
        self.points = []
        self.line_drawn = False
        self.line_type = "midline_points"  
        cv2.namedWindow("cali_midline")
        cv2.setMouseCallback("cali_midline", self.mouse_callback)
        self.get_logger().info('open the cali_midline config file:'+Fore.GREEN+"cali_midline started."+Fore.RESET)
        self.get_logger().info('Press L for left line, M for middle line, R for right line')
    def image_callback(self, msg):
        # 将ROS图像转换为OpenCV格式Convert ROS images to OpenCV format
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        for (x, y) in self.points:
            cv2.circle(cv_image, (x, y), 5, (0, 255, 0), -1)  # 绿色圆点Green dots
            cv2.putText(cv_image, f"({x},{y})", (x+10, y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        if self.line_drawn and len(self.points) == 2:
            cv2.line(cv_image, self.points[0], self.points[1], (0, 0, 255), 2)  
        cv2.putText(cv_image, f"current mode: {self.line_type}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("cali_midline", cv_image)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('r'):
            self.points = []
            self.line_drawn = False
            self.get_logger().info(Fore.YELLOW+"Reset!, you can select the line segment again."+Fore.RESET)
        elif key == ord('s'):
            self.save_to_yaml(self.config_file)
        elif key == ord('l') or key == ord('L'):
            self.line_type = "leftline_points"
            self.get_logger().info(Fore.CYAN+"Switched to left line calibration mode."+Fore.RESET)
        elif key == ord('m') or key == ord('M'):
            self.line_type = "midline_points"
            self.get_logger().info(Fore.CYAN+"Switched to middle line calibration mode."+Fore.RESET)
        elif key == ord('k') or key == ord('K'):
            self.line_type = "rightline_points"
            self.get_logger().info(Fore.CYAN+"Switched to right line calibration mode."+Fore.RESET)
    def mouse_callback(self, event, x, y, flags, param):
        """鼠标回调函数，处理点击事件Mouse callback function to handle click events"""
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) < 2:
                self.points.append((x, y))
                self.get_logger().info(f"Selected point: ({x}, {y})")
                # 两个点都选好后绘制直线Draw a straight line after selecting both points.
                if len(self.points) == 2:
                    self.line_drawn = True
    def save_to_yaml(self, file_path):
        """将线段端点保存到yaml文件Save the endpoints of the line segment to a YAML file."""
        if len(self.points) != 2:
            self.get_logger().info(Fore.RED+"Please select two points to define the line segment!"+Fore.RESET)
            return
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                data = yaml.safe_load(f) or {} 
        else:
            data = {}
        if self.line_type not in data:
            data[self.line_type] = {}
        data[self.line_type]["start_point"] = {"x": self.points[0][0], "y": self.points[0][1]}
        data[self.line_type]["end_point"] = {"x": self.points[1][0], "y": self.points[1][1]}
        
        with open(file_path, 'w') as f:
            yaml.dump(data, f, sort_keys=False, default_flow_style=False, allow_unicode=True)
        self.get_logger().info(Fore.GREEN+f"Saved {self.line_type} to YAML file :{file_path}"+Fore.RESET)
def main(args=None):
    rclpy.init(args=args)
    node = Cali_Midline()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()
if __name__ == '__main__':
    main()