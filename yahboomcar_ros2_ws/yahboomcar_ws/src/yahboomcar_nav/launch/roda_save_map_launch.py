import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, GroupAction, TimerAction
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from colorama import Fore
from launch.substitutions import Command

def generate_launch_description():
    map_folder_dir = os.path.join(os.path.expanduser('~'), 'map')

    # 声明变量Declare arguments
    declared_arguments = []
    declared_arguments.append(
        DeclareLaunchArgument(
            "map_name",
            default_value='map',
            description="保存地图的命名Naming the saved map",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "map_type",
            default_value="gridmap",
            description="需要保存地图的类型,三种类型可选The map type needs to be saved; three types are available.:gridmap、pbstream、posegraph",
        )
    )

    # 初始化变量Initialize Arguments 
    map_name = LaunchConfiguration("map_name")
    map_type = LaunchConfiguration("map_type")

    save_pbstream = GroupAction(
        condition=IfCondition(PythonExpression(["'", map_type, "' == 'pbstream'"])),
        actions=[
            ExecuteProcess(
                cmd=[['ros2 service call',
                      '/finish_trajectory', 'cartographer_ros_msgs/srv/FinishTrajectory', "{trajectory_id: 0}"]],
                shell=True
            ),
            TimerAction(
                period=5.0,
                actions=[
                    ExecuteProcess(
                        cmd=[f'ros2 service call /write_state cartographer_ros_msgs/srv/WriteState \
                             "{{filename: \'{os.path.join(map_folder_dir, str(map_name) + ".pbstream")}\'}}"'],
                        shell=True
                    ),
                ],
            )
        ]
    )

    save_posegraph = GroupAction(
        condition=IfCondition(PythonExpression(["'", map_type, "' == 'posegraph'"])),
        actions=[
            ExecuteProcess(
                cmd=[
                    'ros2', 'service', 'call', '/slam_toolbox/serialize_map', 
                    'slam_toolbox/srv/SerializePoseGraph',
                    ['{filename: "', PathJoinSubstitution([map_folder_dir, map_name]), '"}']
                ],
                shell=False,
                emulate_tty=True,
                output='screen'
            )
        ]
    )
    save_map = Node(
        package='nav2_map_server',
        executable='map_saver_cli',
        arguments=[
            '-f', PathJoinSubstitution([map_folder_dir, map_name]),
            '--free', '0.196',
            '--occ', '0.65'],
        condition=IfCondition(PythonExpression(["'", map_type, "' == 'gridmap'"]))
    )

    return LaunchDescription([
        *declared_arguments,
        save_map,
        save_pbstream,
        save_posegraph
    ])


