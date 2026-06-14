from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = [
        DeclareLaunchArgument("image_topic", default_value="/image_raw"),
        DeclareLaunchArgument("scan_topic", default_value="/scan"),
        DeclareLaunchArgument("cmd_vel_topic", default_value="/cmd_vel"),
        DeclareLaunchArgument("base_speed", default_value="0.12"),
        DeclareLaunchArgument("obstacle_distance", default_value="0.55"),
        DeclareLaunchArgument("emergency_distance", default_value="0.25"),
        DeclareLaunchArgument("avoid_side", default_value="auto"),
        DeclareLaunchArgument("invert_steering", default_value="false"),
        DeclareLaunchArgument("show_debug_window", default_value="false"),
    ]

    node = Node(
        package="a1_lane_center",
        executable="lane_center_obstacle",
        name="lane_center_obstacle",
        output="screen",
        parameters=[
            {
                "image_topic": LaunchConfiguration("image_topic"),
                "scan_topic": LaunchConfiguration("scan_topic"),
                "cmd_vel_topic": LaunchConfiguration("cmd_vel_topic"),
                "base_speed": LaunchConfiguration("base_speed"),
                "obstacle_distance": LaunchConfiguration("obstacle_distance"),
                "emergency_distance": LaunchConfiguration("emergency_distance"),
                "avoid_side": LaunchConfiguration("avoid_side"),
                "invert_steering": LaunchConfiguration("invert_steering"),
                "show_debug_window": LaunchConfiguration("show_debug_window"),
            }
        ],
    )

    return LaunchDescription(args + [node])
