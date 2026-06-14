#! /bin/bash
source /opt/ros/humble/setup.bash
source /home/jetson/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash
source /home/jetson/Rosmaster/rosmaster/servo_init.bash
gnome-terminal -- bash -c "ros2 launch yahboomcar_ctrl yahboomcar_joy_launch.py;exec bash"
wait
exit 0
