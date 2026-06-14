import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.actions import IncludeLaunchDescription,TimerAction
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

def generate_launch_description():

    m1_bringup_dir=os.path.join(get_package_share_directory('auto_drive'))
    #相机类型检查，不同类型相机话题名称不同

    #启动参数
    declared_arguments = []
    declared_arguments.append(
        DeclareLaunchArgument(
            "yolo_config_file",
            default_value=os.path.join(m1_bringup_dir,'config','yolo_param.yaml'),
            description="yolo 参数文件路径",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "auto_drive_config_file",
            default_value=os.path.join(m1_bringup_dir,'config','auto_drive_node.yaml'),
            description="自动驾驶节点配置参数文件路径",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "midline_points",
            default_value=os.path.join(m1_bringup_dir,'config','midline_points.yaml'),
            description="车身中轴线标定参数文件路径",
        )
    )

    declared_arguments.append(
        DeclareLaunchArgument(
            "enable_route_nav",
            default_value='False',
            description="是否启动路网导航模式，默认关闭",
        )
    )

    enable_route_nav=LaunchConfiguration('enable_route_nav')
    yolo_config_file = LaunchConfiguration('yolo_config_file')
    auto_drive_config_file=LaunchConfiguration('auto_drive_config_file')
    midline_points = LaunchConfiguration('midline_points')

    service_group=TimerAction(
            period=5.0,
            actions=[
                Node(
                    package='auto_drive',
                    executable='yolo_detect',
                    name='yolo_detect',
                    output='screen',
                    parameters=[
                        {'config_file': yolo_config_file},
                        {'midline_file_path': midline_points}
                    ],
                ),
                Node(
                    package='auto_drive',
                    executable='auto_drive',
                    name='auto_drive',
                    parameters=[auto_drive_config_file,
                    {'enable_route_nav': enable_route_nav}],
                    output='screen'
                )
            ]
         )

    return LaunchDescription([
        *declared_arguments,    #声明启动参数
        service_group,
    ])





