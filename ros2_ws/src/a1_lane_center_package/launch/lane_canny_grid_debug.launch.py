from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    args = [
        DeclareLaunchArgument("image_topic", default_value="/ascamera_hp60c/camera_publisher/rgb0/image"),
        DeclareLaunchArgument("debug_image_topic", default_value="/a1_lane_center/canny_grid_debug"),
        DeclareLaunchArgument("save_debug_dir", default_value="~/lane_debug_images"),
        DeclareLaunchArgument("roi_top_ratio", default_value="0.45"),
        DeclareLaunchArgument("grid_cols", default_value="8"),
        DeclareLaunchArgument("grid_rows", default_value="6"),
        DeclareLaunchArgument("canny_low", default_value="60"),
        DeclareLaunchArgument("canny_high", default_value="160"),
        DeclareLaunchArgument("default_lane_width_px", default_value="260.0"),
    ]

    node = Node(
        package="a1_lane_center",
        executable="lane_canny_grid_debug",
        name="lane_canny_grid_debug",
        output="screen",
        parameters=[
            {
                "image_topic": LaunchConfiguration("image_topic"),
                "debug_image_topic": LaunchConfiguration("debug_image_topic"),
                "save_debug_dir": LaunchConfiguration("save_debug_dir"),
                "roi_top_ratio": LaunchConfiguration("roi_top_ratio"),
                "grid_cols": LaunchConfiguration("grid_cols"),
                "grid_rows": LaunchConfiguration("grid_rows"),
                "canny_low": LaunchConfiguration("canny_low"),
                "canny_high": LaunchConfiguration("canny_high"),
                "default_lane_width_px": LaunchConfiguration("default_lane_width_px"),
            }
        ],
    )

    return LaunchDescription(args + [node])
