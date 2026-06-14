import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from auto_interfaces.msg import DetectionObject
from cv_bridge import CvBridge
import cv2
import time
import os
from .utils.yolov11_infer import Sign_Detect
import threading
from ament_index_python.packages import get_package_share_directory
from .utils.common_tools import get_rgb_topic
import queue
from colorama import Fore
class YOLODetection(Node):
    def __init__(self):
        super().__init__('YOLODetection')
        #获取参数Get parameters
        self.declare_parameter("config_file", os.path.join(get_package_share_directory("auto_drive"), 'config',"yolo_param.yaml"))
        self.config_file = self.get_parameter("config_file").get_parameter_value().string_value
        self.declare_parameter("DEBUG_MODE", True)
        self.DEBUG_MODE = self.get_parameter("DEBUG_MODE").get_parameter_value().bool_value
        self.declare_parameter("midline_file_path", os.path.join(get_package_share_directory("auto_drive"), 'config',"midline_points.yaml"))
        self.midline_file_path = self.get_parameter("midline_file_path").get_parameter_value().string_value
        self.declare_parameter('DEBUG_MODE_2', False)   #调试模式2,订阅视频话题，用于测试视频素材
        self.DEBUG_MODE_2=self.get_parameter("DEBUG_MODE_2").value
        # ros通信 ros communication

        rgb_topic = "/video_frames" if self.DEBUG_MODE_2 else get_rgb_topic()
        self.subscription = self.create_subscription(Image, rgb_topic, self.image_callback, 1)
        self.sign_publisher=self.create_publisher(DetectionObject,'/sign_detect',5)
        self.add_on_set_parameters_callback(self.parameters_callback)

        #创建路标检测对象实例和线程Create object detection object instances and threads
        self.sign_detect = Sign_Detect(self.config_file)
        if not self.sign_detect.init_yolo_engine():
            self.get_logger().error(Fore.RED+"Failed to init Sign_Detect model."+Fore.RESET)
            raise Exception
        handle_sign_thread = threading.Thread(target=self.handle_sign)#创建一个线程来处理路标、地标识别相关业务# Create a thread to handle road sign and landmark recognition related tasks.
        handle_sign_thread.daemon = True
        handle_sign_thread.start()

        self.ignored_signs = ["turnright_ground", "sidewalk_ground"]

        #帧率计算相关变量Frame rate calculation related variables
        self.prev_time = time.time()
        self.frame_count = 0
        self.fps = 0.0

        self.bridge = CvBridge()
        self.sign_pub_counter = 0

        self.get_logger().info(Fore.GREEN+"yolo_detect node started."+Fore.RESET)

    def parameters_callback(self, params):
        '''更新参数回调Update parameter callback'''
        for param in params:
            if param.name == 'DEBUG_MODE':
                self.DEBUG_MODE = param.value
            if param.name == 'smooth_factor':
                self.smooth_factor = param.value
            self.get_logger().info(f"{param.name} updated to {param.value}")

    def image_callback(self, msg: Image):
        '''ros图像回调函数,将ROS图像转换为OpenCV格式,加入处理队列中
        The ROS image callback function converts the ROS image to OpenCV format and adds it to the processing queue.
        '''
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.sign_detect.put_image(cv_image.copy())

    def handle_sign(self):
        '''处理图像中的道路标识检测结果'''
        while True:
            try:
                frame = self.sign_detect.image_queue.get(timeout=0.01)
            except queue.Empty:
                continue  
            infer_start = time.time()
            results=self.sign_detect.get_infer_result(frame,True)
            for res in results:
                if res.boxes is not None:
                    annotated_frame = res.plot()
                    boxes = res.boxes
                    for i in range(len(boxes)):
                        box_coords = boxes.xyxy[i].tolist()# 获取边界框坐标 (xyxy格式: xmin, ymin, xmax, ymax)
                        class_name = res.names[int(boxes.cls[i].item())]# 获取物体名称
                        confidence = boxes.conf[i].item()# 获取置信度

                        # 检查是否为需要忽略的标志
                        if class_name in self.ignored_signs:
                            # rospy.loginfo(f"Ignoring sign: {class_name}")
                            continue  # 跳过忽略的标志


                        # 发布检测结果
                        if self.sign_pub_counter % 5 == 0:
                            self.sign_publisher.publish(DetectionObject(
                                class_name=class_name,
                                confidence=confidence,
                                xmin=float(box_coords[0]),
                                ymin=float(box_coords[1]),
                                xmax=float(box_coords[2]),
                                ymax=float(box_coords[3])
                            ))
                        self.sign_pub_counter += 1
        
            if self.DEBUG_MODE:
                infer_end = time.time()
                # 更新FPS
                self.frame_count += 1
                curr_time = time.time()
                time_diff = curr_time - self.prev_time
                if time_diff >= 1.0:
                    self.fps = self.frame_count / time_diff
                    self.frame_count = 0
                    self.prev_time = curr_time
                # 在图像上显示FPS
                cv2.putText(annotated_frame,f"FPS: {self.fps:.2f}",(10, 25),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0, 255, 0),1,)
                # 显示推理时间
                infer_time = (infer_end - infer_start) * 1000
                cv2.putText(annotated_frame, f"Infer: {infer_time:.1f} ms", (10, 45),cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

            cv2.imshow("Sign-Detect Panel", annotated_frame)
            cv2.waitKey(1)

def main(args=None):
    rclpy.init(args=args)
    node = YOLODetection()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

