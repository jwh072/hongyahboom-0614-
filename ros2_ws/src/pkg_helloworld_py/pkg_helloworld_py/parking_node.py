import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import LaserScan
import time

class AutonomousParkingNode(Node):
    def __init__(self):
        super().__init__('autonomous_parking_node')
        
        # 모터 제어 Publisher
        self.cmd_vel_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        
        # 라이다 센서 Subscriber
        self.scan_sub = self.create_subscription(
            LaserScan,
            'scan',
            self.scan_callback,
            10
        )
        
        # 주차 알고리즘 상태 정의
        # 1. FIND_FIRST_OBSTACLE: 첫 번째 가방 더미를 찾으며 직진
        # 2. FIND_EMPTY_SPACE: 첫 번째 가방을 지나쳐 빈 주차 공간을 감지
        # 3. FIND_SECOND_OBSTACLE: 빈 공간 뒤에 나오는 두 번째 가방을 감지하면 스톱
        # 4. BACK_INTO_SPACE: 주차 공간으로 후진 조향 진입
        # 5. PARKED: 주차 완료 및 정지
        self.parking_state = "FIND_FIRST_OBSTACLE"
        self.state_timer = None
        self.get_logger().info('고급 후진 주차 알고리즘 노드가 시작되었습니다.')

    def scan_callback(self, msg):
        twist = Twist()
        
        # 야붐카 라이다 정면(0도), 우측 측면(90도 범위) 분할
        front_ranges = msg.ranges[0:15] + msg.ranges[-15:]
        right_ranges = msg.ranges[60:120]  # 보통 우측 평행 주차 기준

        def get_min_dist(ranges):
            valid = [r for r in ranges if msg.range_min < r < msg.range_max]
            return min(valid) if valid else 5.0

        front_dist = get_min_dist(front_ranges)
        right_dist = get_min_dist(right_ranges)

        self.get_logger().info(f'[{self.parking_state}] 전방: {front_dist:.2f}m | 우측 측면: {right_dist:.2f}m')

        # 정면 충돌 방지 기본 안전장치
        if front_dist < 0.25 and self.parking_state != "PARKED":
            self.get_logger().warn('정면 충돌 위험! 즉시 정지합니다.')
            twist.linear.x = 0.0
            twist.angular.z = 0.0
            self.cmd_vel_pub.publish(twist)
            return

        # 주차 시나리오 상태 머신
        if self.parking_state == "FIND_FIRST_OBSTACLE":
            # 1단계: 우측에 첫 번째 가방(장애물)이 감지될 때까지 서행 직진
            twist.linear.x = 0.1
            twist.angular.z = 0.0
            if right_dist < 0.7:  # 우측에 가방이 가까이 보이기 시작하면
                self.get_logger().info('-> 1번째 장애물 감지! 빈 공간을 탐색합니다.')
                self.parking_state = "FIND_EMPTY_SPACE"

        elif self.parking_state == "FIND_EMPTY_SPACE":
            # 2단계: 가방 옆을 지나가다가 우측이 멀어지면(빈 공간이 나오면) 상태 전환
            twist.linear.x = 0.1
            twist.angular.z = 0.0
            if right_dist > 1.2:  # 우측 거리가 확 늘어나면 (가방과 가방 사이 빈 공간)
                self.get_logger().info('-> 주차 가능 빈 공간 확인! 두 번째 장애물을 기다립니다.')
                self.parking_state = "FIND_SECOND_OBSTACLE"

        elif self.parking_state == "FIND_SECOND_OBSTACLE":
            # 3단계: 빈 공간을 지나 다시 우측에 두 번째 가방이 나타나면 브레이크!
            twist.linear.x = 0.1
            twist.angular.z = 0.0
            if right_dist < 0.7:  # 다시 우측 거리가 좁혀지면 (두 번째 가방 도달)
                self.get_logger().warn('-> 2번째 장애물 확인! 후진 주차를 시작합니다.')
                twist.linear.x = 0.0
                twist.angular.z = 0.0
                self.cmd_vel_pub.publish(twist)
                time.sleep(1.0) # 잠시 멈춤
                self.state_timer = time.time()
                self.parking_state = "BACK_INTO_SPACE"

        elif self.parking_state == "BACK_INTO_SPACE":
            # 4단계: 우측 후방 빈 공간으로 후진 조향 핸들 꺾기
            current_time = time.time()
            elapsed = current_time - self.state_timer
            
            if elapsed < 2.5:
                # 처음 2.5초간은 우측으로 후진하면서 엉덩이를 들이밀기
                twist.linear.x = -0.1
                twist.angular.z = 0.8  # 후진 우회전 효과
            elif elapsed < 4.5:
                # 그다음 2초간은 반대로 핸들을 꺾어 차체를 일자로 정렬
                twist.linear.x = -0.08
                twist.angular.z = -0.8 # 후진 좌회전 효과
            else:
                # 시간 다 되면 정지 후 완료 처리
                self.parking_state = "PARKED"

        elif self.parking_state == "PARKED":
            self.get_logger().info('★ 후진 평행 주차 성공! 안전하게 주차되었습니다. ★')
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
        stop_twist = Twist()
        node.cmd_vel_pub.publish(stop_twist)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()