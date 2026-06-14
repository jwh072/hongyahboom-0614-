import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
import os
from datetime import datetime
from colorama import Fore

class ImageToVideoNode(Node):
    def __init__(self):
        super().__init__('image_to_video_node')
        
        self.declare_parameter('image_topic', '/ascamera_hp60c/camera_publisher/rgb0/image')
        self.declare_parameter('output_path', '.')
        self.declare_parameter('video_name', '')
        self.declare_parameter('fps', 30)
        self.declare_parameter('fourcc', 'mp4v')
        
        self.image_topic = self.get_parameter('image_topic').value
        self.output_path = self.get_parameter('output_path').value
        self.video_name = self.get_parameter('video_name').value
        self.fps = self.get_parameter('fps').value
        self.fourcc_code = self.get_parameter('fourcc').value
        
        self.bridge = CvBridge()
        self.out = None
        self.frame_width = 0
        self.frame_height = 0
        self.frame_count = 0
        self.is_recording = False 
        

        self.subscription = self.create_subscription(
            Image,
            self.image_topic,
            self.image_callback,
            10)
        self.subscription  
        
        os.makedirs(self.output_path, exist_ok=True)

        if not self.video_name:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.video_name = f"camera_recording_{timestamp}.mp4"
        
        self.get_logger().info(f"The video will be saved to: {os.path.join(self.output_path, self.video_name)}")
        self.get_logger().info(f" FPS: {self.fps}, coding: {self.fourcc_code}")
        self.get_logger().info(Fore.YELLOW+"Press 's' key in Record-Video-Panel to start/stop recording"+Fore.RESET)

    def image_callback(self, msg):
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            
            cv2.imshow("Record-Video-Panel", cv_image)
            key = cv2.waitKey(1) & 0xFF
            

            if key == ord('s'):
                if not self.is_recording:
                    # 开始录制Start recording
                    self.start_recording(cv_image)
                else:
                    # 停止录制Stop recording
                    self.stop_recording()
            
            # 如果正在录制，则写入帧If recording is in progress, write the frame.
            if self.is_recording and self.out is not None:
                self.out.write(cv_image)
                self.frame_count += 1
                if self.frame_count % 100 == 0:
                    self.get_logger().info(f"Recorded {self.frame_count} frames")
                    
        except Exception as e:
            self.get_logger().info(Fore.RED+f"Error processing image: {str(e)}"+Fore.RESET)

    def start_recording(self, first_frame):
        """开始录制视频Start recording video"""
        if self.out is None:
            self.frame_height, self.frame_width = first_frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*self.fourcc_code)
            video_path = os.path.join(self.output_path, self.video_name)
            self.out = cv2.VideoWriter(
                video_path, 
                fourcc, 
                self.fps, 
                (self.frame_width, self.frame_height)
            )
            
            if not self.out.isOpened():
                self.get_logger().error(Fore.RED+"Unable to open video editor. Please check the encoding format and output path."+Fore.RESET)
                return
                
            self.get_logger().info(Fore.GREEN+f"Start recording video - resolution: {self.frame_width}x{self.frame_height}"+Fore.RESET)
        
        self.is_recording = True
        self.get_logger().info(Fore.YELLOW+"Recording started... Press 's' to stop."+Fore.RESET)

    def stop_recording(self):
        """停止录制视频Stop recording video"""
        self.is_recording = False
        if self.out is not None:
            self.out.release()
            self.get_logger().info(Fore.GREEN+f"Video save path: {os.path.join(self.output_path, self.video_name)}"+Fore.RESET)
            
            self.out = None
            self.frame_count = 0
            
        self.get_logger().info(Fore.YELLOW+"Recording stopped. Press 's' to start a new recording."+Fore.RESET)

    def destroy_node(self):
        if self.is_recording:
            self.stop_recording()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = ImageToVideoNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info(Fore.YELLOW+"User interruption, recording stopped."+Fore.RESET)
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()