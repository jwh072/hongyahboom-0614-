import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge
import cv2
import numpy as np

class AutonomousParkingNode(Node):
    def __init__(self):
        super().__init__('autonomous_parking_node')
        
        # 이미지 구독 및 모터 제어 명령 발행 설정
        self.subscription = self.create_subscription(
            Image, '/camera/image_raw', self.image_callback, 10)
        self.publisher = self.create_publisher(Twist, '/cmd_vel', 10)
        
        self.bridge = CvBridge()
        self.parking_completed = False
        self.get_logger().info("주차 자율주행 노드가 시작되었습니다.")

    def image_callback(self, data):
        if self.parking_completed:
            return  # 주차가 완료되었으면 더 이상 동작하지 않음

        frame = self.bridge.imgmsg_to_cv2(data, "bgr8")
        height, width, _ = frame.shape
        screen_center = width // 2

        # 이미지 처리: 주차 가이드 마커 검출 (예: 파란색 주차 패드 필터링)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        lower_blue = np.array([100, 100, 50])
        upper_blue = np.array([140, 255, 255])
        mask = cv2.inRange(hsv, lower_blue, upper_blue)

        # 윤곽선(Contour)을 찾아 주차 마커의 크기와 위치 파악
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        twist = Twist()

        if len(contours) > 0:
            # 가장 큰 윤곽선(가장 가까운 주차 마커) 선택
            c = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(c)  # 마커의 크기 (정지 거리 판단 기준)
            
            # 마커의 중심점 계산
            M = cv2.moments(c)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                error = cx - screen_center
                
                # 1. 주차 공간 진입 판단 (마커가 화면에 크게 보이면 정지)
                # 이 area(면적) 임계값은 실제 환경에 맞춰 튜닝해야 합니다.
                if area > 50000:  
                    self.get_logger().info("주차 공간에 도착했습니다. 정지합니다.")
                    twist.linear.x = 0.0
                    twist.angular.z = 0.0
                    self.parking_completed = True
                else:
                    # 2. 주차 마커를 향해 부드럽게 조향하며 접근
                    kp = 0.005
                    twist.linear.x = 0.1  # 안정적인 주차를 위해 저속 주행 (m/s)
                    twist.angular.z = -float(error) * kp
            else:
                twist.linear.x = 0.0
                twist.angular.z = 0.0
        else:
            # 주차 마커가 보이지 않으면 제자리에서 탐색
            twist.linear.x = 0.0
            twist.angular.z = 0.1

        self.publisher.publish(twist)

def main(args=None):
    rclpy.init(args=args)
    node = AutonomousParkingNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()