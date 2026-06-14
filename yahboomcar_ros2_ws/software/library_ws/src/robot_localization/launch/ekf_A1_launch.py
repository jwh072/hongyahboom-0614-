from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument, OpaqueFunction,LogInfo
from ament_index_python.packages import get_package_share_directory
import os


def launch_setup(context, *args, **kwargs):
    imu_model = context.launch_configurations['imu_model']
    if imu_model == "no_imu":
        param_file = os.path.join(
            get_package_share_directory("robot_localization"),
            'params',
            'ekf.yaml'
        )
        log_with_imu = LogInfo(msg="\n\n------------- Using NO IMU configuration ----------------\n")
    else:
        param_file = os.path.join(
            get_package_share_directory("robot_localization"),
            'params',
            'ekf_A1.yaml'
        )
        log_with_imu = LogInfo(msg="\n\n------------- Using IMU configuration ----------------\n")

    ekf_node = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_filter_node',
        output='screen',
        parameters=[param_file],
        remappings=[('/odometry/filtered', '/odom')]
    )

    return [ekf_node,log_with_imu]


def generate_launch_description():
    imu_arg = DeclareLaunchArgument(
        name='imu_model',
        default_value='',
    )

    


    return LaunchDescription([
        imu_arg,
        OpaqueFunction(function=launch_setup),
    ])
