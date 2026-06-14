#!/usr/bin/env python3
# -*- coding: utf-8 -*-
#
# parking_perp_A1.py
# ROSMASTER A1 - 직각주차: 직진하다 옆 슬롯 감지 → 꺾어서 진입
#
# [동작]
#   SEARCH  : 직진하며 옆(park_side)을 감시. 봉투(가까움)→갭(멈) 전환되면 슬롯 발견
#   POSITION: 슬롯 입구 지나 position_time 만큼 더 전진(차 몸통을 슬롯에 맞춤)
#   PARK    : 꺾어서 진입 (후진 직각주차 시퀀스, 시간 기반)
#   DONE    : 정지
#
# [같이 켤 것]
#   ros2 run yahboomcar_bringup Ackman_driver_A1
#   ros2 launch sllidar_ros2 sllidar_c1_launch.py
#   ros2 run yahboomcar_laser parking_perp_A1

import math
import threading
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


class ParkingPerpA1(Node):
    def __init__(self):
        super().__init__('parking_perp_A1')

        # ---------------- 튜닝 파라미터 ----------------
        self.declare_parameter('front_offset_deg', 180.0)  # 라이다 정면 보정(이 A1=180)
        self.declare_parameter('min_valid_dist', 0.12)     # 이보다 가까운건 무시(자기몸)
        self.declare_parameter('drive_speed', 0.12)        # 전진/진입 속도 크기 (m/s)

        # --- 슬롯 탐지 (옆 감시) ---
        self.declare_parameter('park_side', 'right')       # 'right' or 'left'
        self.declare_parameter('side_center_deg', 90.0)    # 옆 보는 중심각 (정면=0 기준)
        self.declare_parameter('side_band_deg', 30.0)      # 옆 보는 폭
        self.declare_parameter('near_th', 0.5)             # 이보다 가까우면 '봉투 있음'
        self.declare_parameter('far_th', 0.9)              # 이보다 멀면 '갭(빈공간)'

        # --- 진입 시퀀스(시간 기반, 칸 맞게 튜닝) ---
        self.declare_parameter('position_time', 5.0)       # 슬롯 발견 후 더 전진하는 시간
        self.declare_parameter('turn_sign', -1.0)          # 진입 조향 방향(+좌/-우). 반대면 부호 바꿈
        self.declare_parameter('turn_mag', 1.0)            # 조향 크기
        self.declare_parameter('reverse_park', True)       # True=후진진입, False=전진진입
        self.declare_parameter('t_turn', 7.0)              # 꺾는 시간(고정)
        self.declare_parameter('t_straight', 2.0)          # (백업) 거리감지 실패시 최대 직진 시간
        self.declare_parameter('use_back_sensor', True)    # True=뒤 벽 거리로 정지, False=시간으로 정지
        self.declare_parameter('back_stop_dist', 0.20)     # 뒤 벽 이내면 정지 (m)
        self.declare_parameter('back_cone_deg', 25.0)      # 뒤쪽 보는 각도 폭 (180도 기준 ±)

        self.declare_parameter('max_search_time', 15.0)    # 슬롯 못찾으면 정지(안전)
        # -----------------------------------------------

        self.pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.sub = self.create_subscription(LaserScan, 'scan', self.scan_cb, 10)

        self.state = 'SEARCH'      # SEARCH -> PARK -> DONE
        self.back_dist = float('inf')   # 뒤쪽 최소거리(매 스캔 갱신)
        self.seen_bag = False      # 봉투를 한번 봤는지(갭 전환 감지용)
        self.start_t = time.time()
        self.log_t = 0.0
        self.get_logger().info('parking_perp_A1 시작: 직진하며 옆 슬롯 탐색...')

    def fp(self, name):
        return self.get_parameter(name).value

    def set_speed(self, lin=0.0, ang=0.0):
        t = Twist()
        t.linear.x = float(lin)
        t.angular.z = float(ang)
        self.pub.publish(t)

    def _rear_min(self, scan):
        front_off = math.radians(self.fp('front_offset_deg'))
        min_valid = self.fp('min_valid_dist')
        cone = math.radians(self.fp('back_cone_deg'))
        rear = float('inf')
        n = len(scan.ranges)
        for i in range(n):
            r = scan.ranges[i]
            if math.isinf(r) or math.isnan(r):
                continue
            if not (scan.range_min < r < scan.range_max):
                continue
            if r < min_valid:
                continue
            ang = normalize(scan.angle_min + i * scan.angle_increment - front_off)
            # 뒤 = 180도 근처
            if abs(normalize(ang - math.pi)) <= cone and r < rear:
                rear = r
        return rear

    def scan_cb(self, scan: LaserScan):
        # 뒤쪽(±180도) 최소거리 항상 갱신 (진입 중에도 사용)
        self.back_dist = self._rear_min(scan)

        if self.state != 'SEARCH':
            return

        elapsed = time.time() - self.start_t
        if elapsed > self.fp('max_search_time'):
            self.set_speed(0, 0)
            self.state = 'DONE'
            self.get_logger().warn(f'슬롯 못 찾고 {elapsed:.1f}s 경과 → 안전 정지')
            return

        front_off = math.radians(self.fp('front_offset_deg'))
        min_valid = self.fp('min_valid_dist')

        # 옆 감시 중심각 (오른쪽이면 -, 왼쪽이면 +)
        side = self.fp('side_center_deg')
        if self.fp('park_side') == 'right':
            side = -side
        side_c = math.radians(side)
        side_b = math.radians(self.fp('side_band_deg'))

        side_min = float('inf')
        n = len(scan.ranges)
        for i in range(n):
            r = scan.ranges[i]
            if math.isinf(r) or math.isnan(r):
                continue
            if not (scan.range_min < r < scan.range_max):
                continue
            if r < min_valid:
                continue
            ang = normalize(scan.angle_min + i * scan.angle_increment - front_off)
            if abs(normalize(ang - side_c)) <= side_b and r < side_min:
                side_min = r

        # --- 직진 ---
        self.set_speed(lin=self.fp('drive_speed'), ang=0.0)

        # --- 슬롯 탐지: 봉투(가까움) 본 뒤 → 갭(멈)으로 전환되면 발견 ---
        near_th = self.fp('near_th')
        far_th = self.fp('far_th')
        if side_min < near_th:
            self.seen_bag = True
        if self.seen_bag and side_min > far_th:
            self.get_logger().info(f'슬롯 발견! (옆거리 {side_min:.2f}m) → 진입 시작')
            self.state = 'PARK'
            threading.Thread(target=self.do_park, daemon=True).start()
            return

        now = time.time()
        if now - self.log_t > 0.4:
            self.log_t = now
            sm = f'{side_min:.2f}' if side_min != float('inf') else 'inf'
            self.get_logger().info(
                f'[{elapsed:.1f}s] SEARCH 옆거리={sm}m  봉투봄={self.seen_bag}')

    def do_park(self):
        v = self.fp('drive_speed')
        sign = self.fp('turn_sign')
        mag = self.fp('turn_mag')
        rev = self.fp('reverse_park')

        # 1) 위치 맞추기: 슬롯 입구 지나 조금 더 전진
        self.get_logger().info('POSITION: 슬롯 통과 위치 맞춤')
        self.set_speed(lin=v, ang=0.0)
        time.sleep(self.fp('position_time'))

        # 진입 방향 속도(후진/전진)
        drive = -v if rev else v

        # 2) 꺾어 진입: 정해진 시간(t_turn)만큼 확실히 꺾음 (벽 감지는 다음 단계에서)
        self.get_logger().info('PARK 1: 꺾어 진입 (시간)')
        self.set_speed(lin=drive, ang=sign * mag)
        time.sleep(self.fp('t_turn'))

        # 3) 똑바로 진입하면서 뒤 벽 감시 → 가까워지면 정지
        if self.fp('use_back_sensor') and rev:
            self.get_logger().info('PARK 2: 후진하며 뒤 벽 감시...')
            stop_d = self.fp('back_stop_dist')
            t0 = time.time()
            tmax = max(self.fp('t_straight') * 3.0, 6.0)  # 안전 최대시간
            while time.time() - t0 < tmax:
                self.set_speed(lin=drive, ang=0.0)
                bd = self.back_dist
                bs = f'{bd:.2f}' if bd != float('inf') else 'inf'
                self.get_logger().info(f'  뒤거리={bs}m')
                if bd < stop_d:
                    self.get_logger().info(f'뒤 벽 {bd:.2f}m 도달 → 정지')
                    break
                time.sleep(0.1)
        else:
            # 거리감지 안 쓰면(또는 전진주차) 기존 시간 방식
            self.get_logger().info('PARK 2: 직진 진입(시간)')
            self.set_speed(lin=drive, ang=0.0)
            time.sleep(self.fp('t_straight'))

        # 4) 정지
        self.set_speed(0.0, 0.0)
        self.state = 'DONE'
        self.get_logger().info('주차 완료 (DONE)')


def main(args=None):
    rclpy.init(args=args)
    node = ParkingPerpA1()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        for fn in (lambda: node.set_speed(0, 0), node.destroy_node, rclpy.shutdown):
            try:
                fn()
            except Exception:
                pass


if __name__ == '__main__':
    main()