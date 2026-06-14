import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan

class AutonomousParkingNode(Node):
    def __init__(self):
        super().__init__('autonomous_parking_node')
        
        # 모터 제어 속도 명령을 보내는 Publisher
        self.cmd_vel_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        
        # 라이다(LiDAR) 센서 데이터를 받아오는 Subscriber
        self.scan_sub = self.create_subscription(
            LaserScan,
            'scan',
            self.scan_callback,
            10
        )
        
        self.get_logger().info('장애물 회피 주행 노드가 시작되었습니다.')

    def scan_callback(self, msg):
        twist = Twist()
        
        # 로봇 정면 방향(보통 0도 근처)의 거리 데이터 추출
        # 라이다 센서 구성에 따라 인덱스 범위는 달라질 수 있습니다.
        # 여기서는 전방 30도 범위를 체크합니다.
        front_ranges = msg.ranges[0:15] + msg.ranges[-15:]
        
        # 유효한 거리 측정값 중 가장 가까운 거리 찾기
        valid_ranges = [r for r in front_ranges if msg.range_min < r < msg.range_max]
        
        if valid_ranges:
            min_distance = min(valid_ranges)
            self.get_logger().info(f'전방 장애물 거리: {min_distance:.2f}m')
            
            # 장애물이 0.5미터 이내로 가까워지면 회전하여 회피
            if min_distance < 0.5:
                self.get_logger().warn('장애물 감지! 회전합니다.')
                twist.linear.x = 0.0   # 전진 정지
                twist.angular.z = 0.5  # 제자리 회전 (우회전 또는 좌회전)
            else:
                # 장애물이 없으면 안전하게 전진
                twist.linear.x = 0.15  # 전진 속도
                twist.angular.z = 0.0
        else:
            # 센서 값이 안 들어올 경우 안전을 위해 정지
            twist.linear.x = 0.0
            twist.angular.z = 0.0
            
        self.cmd_vel_pub.publish(twist)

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