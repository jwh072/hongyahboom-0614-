
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
import cv2
from colorama import Fore
class VideoPublisher(Node):
    def __init__(self):
        super().__init__('video_publisher')
        
        # 创建图像发布者，话题名为 /video_frames
        self.publisher_ = self.create_publisher(Image, '/video_frames', 10)
        self.declare_parameter("video_path","/home/jetson/09.mp4")
        self.video_path = self.get_parameter("video_path").value
        
        # 设置发布频率（根据视频帧率调整）Set the release frequency (adjust according to the video frame rate).
        self.timer_period = 0.033  
        self.timer = self.create_timer(self.timer_period, self.timer_callback)
        
        # 创建CvBridge用于转换OpenCV图像到ROS图像消息Create CvBridge to convert OpenCV images to ROS image messages.
        self.bridge = CvBridge()
        
        # 打开视频文件Open video file
        self.cap = cv2.VideoCapture(self.video_path)
        
        if not self.cap.isOpened():
            self.get_logger().error(Fore.RED+f"Unable to open video file: {self.video_path}"+Fore.RESET)
            rclpy.shutdown()
        self.get_logger().info(Fore.GREEN+f"The video file opened successfully.: {self.video_path}"+Fore.RESET)
        self.get_logger().info("Start publishing video frames to /video_frames topic")

    def timer_callback(self):
        # 读取一帧视频Read a frame of video
        ret, frame = self.cap.read()
        
        if ret:
            # 将OpenCV图像转换为ROS图像消息并发布Convert an OpenCV image to a ROS image message and publish it.
            try:
                ros_image = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
                self.publisher_.publish(ros_image)
            except Exception as e:
                self.get_logger().error(Fore.RED+f"Image conversion error: {str(e)}"+Fore.RESET)
        else:
            # 视频播放完毕，重新从头开始The video has finished playing, so let's start over from the beginning.
            self.get_logger().info("The video has finished playing and will restart.")
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def destroy_node(self):
        self.cap.release()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    
    video_publisher = VideoPublisher()
    
    try:
        rclpy.spin(video_publisher)
    except KeyboardInterrupt:
        pass
    finally:
        video_publisher.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()