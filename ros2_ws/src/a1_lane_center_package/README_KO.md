# ROSMASTER-A1 차선 중앙 유지 + 컵 장애물 회피 예제

이 패키지는 Yahboom ROSMASTER-A1에서 처음 ROS2를 배우는 사람을 위한 교육용 예제입니다.

목표는 "흰 선 하나 따라가기"가 아니라 "양쪽 차선 사이의 중앙을 맞춰 달리기"입니다. 카메라 영상에서 왼쪽/오른쪽 차선 경계를 찾고, 두 경계의 가운데가 화면 중앙에 오도록 `cmd_vel`을 보냅니다. 라이다가 앞의 컵을 감지하면 잠깐 천천히 옆으로 피한 뒤 다시 차선 중앙 유지로 돌아옵니다.

## 공식 자료에서 확인한 관련 항목

- Yahboom 학습 페이지: https://www.yahboom.net/study/ROSMASTER-A1
- ROSMASTER-A1 GitHub: https://github.com/YahboomTechnology/ROSMASTER-A1
- Orin 자율주행 확장에는 `Lane keeping`, `Steering decision`, `Comprehensive application` 항목이 있습니다.
- 공식 Lane keeping PDF의 기본 실행 흐름은 `ascamera`, `Ackman_driver_A1`, `auto_drive`를 각각 실행하는 구조입니다.
- 공식 LiDAR obstacle avoidance PDF의 기본 실행 흐름은 `Ackman_driver_A1`, 라이다 드라이버, `laser_Avoidance_A1`을 각각 실행하는 구조입니다.

## 안전

처음 테스트할 때는 반드시 바퀴가 바닥에 닿지 않게 로봇을 들어 올리거나 받침대 위에 올리세요. `/cmd_vel` 테스트를 하면 실제 바퀴가 돕니다.

## 빠른 실행 예시

아래 토픽 이름은 로봇마다 다를 수 있습니다. 먼저 `ros2 topic list`로 실제 이름을 확인하세요.

```bash
cd ~/a1_mission_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch a1_lane_center lane_center_obstacle.launch.py \
  image_topic:=/image_raw \
  scan_topic:=/scan \
  cmd_vel_topic:=/cmd_vel \
  base_speed:=0.10 \
  obstacle_distance:=0.55 \
  avoid_side:=auto
```

차가 반대로 꺾이면 `invert_steering:=true`를 붙여 다시 실행하세요.

```bash
ros2 launch a1_lane_center lane_center_obstacle.launch.py image_topic:=/image_raw scan_topic:=/scan invert_steering:=true
```

## 조정값

- `base_speed`: 평소 속도입니다. 처음에는 `0.08`에서 시작하세요.
- `kp_angular`: 중앙에서 벗어났을 때 핸들을 얼마나 세게 꺾을지 정합니다. 흔들리면 낮추고, 반응이 느리면 올립니다.
- `obstacle_distance`: 컵을 몇 m 앞에서 회피할지 정합니다.
- `avoid_side`: `auto`, `left`, `right` 중 하나입니다. 자동 판단이 이상하면 `left`나 `right`로 고정하세요.
- `invert_steering`: 차가 반대로 꺾일 때 `true`로 바꿉니다.

## 디버그 영상

노드는 `/a1_lane_center/debug_image`를 발행합니다. 원격 GUI가 가능하면 아래로 확인할 수 있습니다.

```bash
ros2 run rqt_image_view rqt_image_view
```

GUI가 어렵다면 터미널 로그와 실제 움직임으로 먼저 조정하세요.
