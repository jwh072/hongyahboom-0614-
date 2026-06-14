#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import threading
import time
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist

class MyParking(Node):
    def __init__(self):
        super().__init__('my_parking')

        # ---------- 튜닝 파라미터 (안정적으로 속도 하향 및 조향 수정) ----------
        self.declare_parameter('drive_speed', 0.08)    # 탐색 전진 속도 (기존 0.12 -> 0.08로 감속)
        self.declare_parameter('park_speed', 0.08)     # 후진 주차 속도 (기존 0.12 -> 0.08로 감속)
        self.declare_parameter('turn', 0.8)            # 조향 크기 (살짝 부드럽게 조정)
        self.declare_parameter('wall_dist_thresh', 0.8) # 구멍(주차 공간) 판단 기준 거리 (m)

        # 주차 시퀀스 시간 제어 (속도가 느려졌으므로 시간을 살짝 늘려 정밀하게 맞춥니다)
        self.declare_parameter('t_pass_spot', 1.8)     # 구멍 발견 후 차 엉덩이가 지나갈 때까지 더 직진할 시간 (s)
        self.declare_parameter('t_back_left', 4.0)     # ★왼쪽 뒤로 후진하며 꺾는 시간 (s)
        self.declare_parameter('t_back_straight', 2.5) # 바퀴 펴고 칸 안으로 쏙 들어가는 후진 시간 (s)
        # ----------------------------------------------------------------------

        self.pub_vel = self.create_publisher(Twist, 'cmd_vel', 10)
        self.sub_scan = self.create_subscription(LaserScan, 'scan', self.scan_callback, 10)

        self.state = 'SEARCH'
        self._parking_thread = None

        self.get_logger().info('🚀 [속도 감속 및 방향 수정] 주차 노드 시작! 왼쪽 구멍을 찾습니다.')
        self.timer = self.create_timer(0.1, self.timer_callback)

    def p(self, name):
        return self.get_parameter(name).get_parameter_value().double_value

    def set_speed(self, linear_x=0.0, angular_z=0.0):
        twist = Twist()
        twist.linear.x = float(linear_x)
        twist.angular.z = float(angular_z)
        self.pub_vel.publish(twist)

    def timer_callback(self):
        if self.state == 'SEARCH':
            self.set_speed(self.p('drive_speed'), 0.0)

    def scan_callback(self, scan: LaserScan):
        if self.state != 'SEARCH':
            return

        ranges = np.array(scan.ranges)
        n = len(ranges)
        
        left_vals = []
        for i in range(n):
            ang = scan.angle_min + scan.angle_increment * i
            ang_deg = math.degrees(ang)
            
            # 차량 기준 왼쪽 측면 (80도 ~ 100도) 감지
            if 80.0 <= ang_deg <= 100.0:
                d = ranges[i]
                if scan.range_min < d < scan.range_max and not np.isinf(d):
                    left_vals.append(d)

        if not left_vals:
            return

        left_dist = min(left_vals)

        if left_dist >= self.p('wall_dist_thresh'):
            self.get_logger().info(f'🎯 [좌측 구멍 발견!] 거리: {left_dist:.2f}m -> 주차 시퀀스 시작!')
            self.state = 'PARKING'
            
            self._parking_thread = threading.Thread(target=self.do_parking_maneuver, daemon=True)
            self._parking_thread.start()

    def do_parking_maneuver(self):
        v = self.p('park_speed')
        turn = self.p('turn')

        # 1) 구멍을 발견했으니 차체(엉덩이)가 주차 공간을 완전히 지나칠 때까지 좀 더 전진
        self.get_logger().info('1단계: 차체 조정을 위해 조금 더 전진합니다.')
        self.set_speed(linear_x=v, angular_z=0.0)
        time.sleep(self.p('t_pass_spot'))

        # 잠시 완전히 정지
        self.set_speed(0.0, 0.0)
        time.sleep(0.8)

        # 2) ★ 변경 포인트: 후진하면서 핸들을 왼쪽으로 꺾도록 부호 반전 (-turn)
        self.get_logger().info('2단계: 왼쪽 뒤로 후진하며 주차 공간으로 진입합니다.')
        self.set_speed(linear_x=-v, angular_z=-turn) 
        time.sleep(self.p('t_back_left'))

        # 3) 차체가 칸 내부와 일직선이 되었을 때 바퀴를 펴고 뒤로 쏙 들어감
        self.get_logger().info('3단계: 바퀴를 정렬하고 일직선 후진합니다.')
        self.set_speed(linear_x=-v, angular_z=0.0)
        time.sleep(self.p('t_back_straight'))

        # 4) 주차 완료 및 완전 정지
        self.set_speed(0.0, 0.0)
        self.state = 'DONE'
        self.get_logger().info('🅿️ 좌측 주차 시퀀스 완료! (상태: DONE)')

def main(args=None):
    rclpy.init(args=args)
    node = MyParking()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.set_speed(0.0, 0.0)
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()