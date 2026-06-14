#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# parking_gap_A1.py  (v3)
# ROSMASTER A1 - 라이다 슬롯 주차 노드 (막다른 슬롯용: 직진 진입 후 벽에서 정지)
#
# [v3 변경]
#   - 근접점 방향(근접) 로그 추가 → 라이다 정면 보정(front_offset_deg) 측정용
#   - 기본 동작: 코드-정면(0도) 방향으로 직진하며 진입, 정면 벽 가까워지면 정지
#   - 좌우 장애물 거리 차이로 살짝 중앙 정렬(center_gain), 끄려면 0
#   - 안전장치: max_run_time 초과 시 정지
#
# [캘리브레이션 순서]  ★처음 한 번 필수
#   1) 차를 가만히 두고, 차 '코앞' 30~40cm 정면에 박스/벽을 둠
#   2) 아래로 실행 (안 움직이게):
#      ros2 run yahboomcar_laser parking_gap_A1 --ros-args -p drive_speed:=0.0 -p center_gain:=0.0
#   3) 로그의 '근접=...@XX도' 에서 XX 값을 읽음  → 그게 front_offset_deg 값
#   4) 그 값 넣고 실제 주행:
#      ros2 run yahboomcar_laser parking_gap_A1 --ros-args -p front_offset_deg:=XX

import math
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Twist


def normalize(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


class ParkingGapA1(Node):
    def __init__(self):
        super().__init__('parking_gap_A1')

        # ---------------- 튜닝 파라미터 ----------------
        self.declare_parameter('drive_speed', 0.10)      # 전진 속도 (m/s). 0이면 정지(캘리브용)
        self.declare_parameter('front_offset_deg', 180.0)  # ★라이다 정면 보정 (이 A1은 180도)
        self.declare_parameter('center_gain', 1.0)       # 좌우 중앙정렬 게인 (0이면 순수 직진)
        self.declare_parameter('max_steer', 0.8)         # 조향 최대 제한
        self.declare_parameter('side_deg', 50.0)         # 좌/우 장애물 보는 각도 (정면 기준 ±)
        self.declare_parameter('side_band', 25.0)        # 좌/우 각각 보는 폭 (deg)
        self.declare_parameter('front_cone_deg', 15.0)   # 정지 판정용 정면 폭 (deg)
        self.declare_parameter('stop_dist', 0.25)        # 정면 벽 이내면 정지(주차완료)
        self.declare_parameter('max_run_time', 8.0)      # 안전 정지 시간 (s)
        self.declare_parameter('min_valid_dist', 0.12)   # ★이 거리보다 가까운 건 무시(자기몸/노이즈)
        # -----------------------------------------------

        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.sub = self.create_subscription(LaserScan, 'scan', self.scan_cb, 10)

        self.state = 'RUN'
        self.start_t = time.time()
        self.log_t = 0.0
        self.get_logger().info('parking_gap_A1 v3 시작')

    def fp(self, name):
        return self.get_parameter(name).value

    def stop(self):
        self.pub.publish(Twist())

    def scan_cb(self, scan: LaserScan):
        if self.state != 'RUN':
            return

        elapsed = time.time() - self.start_t
        front_off = math.radians(self.fp('front_offset_deg'))
        cone = math.radians(self.fp('front_cone_deg'))
        side_c = math.radians(self.fp('side_deg'))
        side_b = math.radians(self.fp('side_band'))

        front_min = float('inf')
        left_min = float('inf')      # 정면기준 +쪽
        right_min = float('inf')     # 정면기준 -쪽
        near_r = float('inf')
        near_ang = 0.0

        n = len(scan.ranges)
        for i in range(n):
            r = scan.ranges[i]
            if math.isinf(r) or math.isnan(r):
                continue
            if not (scan.range_min < r < scan.range_max):
                continue
            if r < self.fp('min_valid_dist'):   # 자기 몸/노이즈 무시
                continue

            ang = normalize(scan.angle_min + i * scan.angle_increment - front_off)

            # 전체 근접점 (캘리브용)
            if r < near_r:
                near_r = r
                near_ang = ang
            # 정면 cone (정지 판정)
            if abs(ang) <= cone and r < front_min:
                front_min = r
            # 좌측 밴드 (+side_c 근처)
            if abs(ang - side_c) <= side_b and r < left_min:
                left_min = r
            # 우측 밴드 (-side_c 근처)
            if abs(ang + side_c) <= side_b and r < right_min:
                right_min = r

        # --- 안전 정지: 시간 초과 ---
        if elapsed > self.fp('max_run_time'):
            self.stop()
            self.state = 'DONE'
            self.get_logger().warn(f'시간 초과({elapsed:.1f}s) → 안전 정지')
            return

        # --- 정지 판정: 정면 벽 도달 ---
        if front_min < self.fp('stop_dist'):
            self.stop()
            self.state = 'DONE'
            self.get_logger().info(f'정면 {front_min:.2f}m 도달 → 주차 완료, 정지')
            return

        # --- 조향: 좌우 장애물(봉투) 거리 차이로 중앙 정렬 ---
        steer = 0.0
        if left_min != float('inf') and right_min != float('inf'):
            # 오른쪽이 더 가까우면(왼쪽이 더 멀면) 왼쪽으로? -> 중앙 맞추기
            err = right_min - left_min      # +면 왼쪽이 가까움
            steer = self.fp('center_gain') * err
            ms = self.fp('max_steer')
            steer = max(-ms, min(ms, steer))

        twist = Twist()
        twist.linear.x = float(self.fp('drive_speed'))
        twist.angular.z = float(steer)
        self.pub.publish(twist)

        now = time.time()
        if now - self.log_t > 0.5:
            self.log_t = now
            def fmt(x):
                return f'{x:.2f}' if x != float('inf') else 'inf'
            self.get_logger().info(
                f'[{elapsed:.1f}s] 근접={fmt(near_r)}m@{math.degrees(near_ang):.0f}도  '
                f'front={fmt(front_min)}  L={fmt(left_min)} R={fmt(right_min)}  '
                f'steer={steer:.2f}')


def main(args=None):
    rclpy.init(args=args)
    node = ParkingGapA1()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        for fn in (node.stop, node.destroy_node, rclpy.shutdown):
            try:
                fn()
            except Exception:
                pass


if __name__ == '__main__':
    main()