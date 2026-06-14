import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.actions import IncludeLaunchDescription,TimerAction
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.conditions import UnlessCondition

def generate_launch_description():
    camera_type = os.getenv('CAMERA_TYPE', 'nuwa')
    # 获取包的共享目录
    camera_usbpkg_share = get_package_share_directory('usb_cam')
    camera_demopkg_share = get_package_share_directory('ascamera')
    # Get the package's shared directory. / 获取包的共享目录。
    multi_brains_dir = get_package_share_directory('multi_brains')
    pkg_bringup = get_package_share_directory('yahboomcar_nav')
    
    # 相机类型检查，不同类型相机话题名称不同
    if camera_type == 'usb':
        camrea_kin_node = IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(os.path.join(camera_usbpkg_share,
                                        'launch',
                                        'camera.launch.py')))
        rgb_topic='/usb_cam/image_raw'

    else:
        camrea_kin_node = IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(os.path.join(camera_demopkg_share,
                                        'launch',
                                        'hp60c.launch.py')))
        rgb_topic='/ascamera_hp60c/camera_publisher/rgb0/image'

    bringup_node = IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(pkg_bringup, 'launch', 'laser_bringup_launch.py')))

    #启动参数
    declared_arguments = []
    declared_arguments.append(
        DeclareLaunchArgument(
            "text_chat_mode",
            default_value='False',
            description="是否为文本对话模式",
        )
    ) 
    declared_arguments.append(
        DeclareLaunchArgument(
            "config_file",
            default_value=os.path.join(multi_brains_dir,'config','multi_brains_setting.yaml'),
            description="配置文件路径",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "map_mapping_file",
            default_value=os.path.join(multi_brains_dir,'config','map_mapping.yaml'),
            description="地图映射文件路径",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "enable_route_nav",
            default_value='False',
            description="是否启动路网导航模式，默认关闭",
        )
    )

    text_chat_mode = LaunchConfiguration('text_chat_mode')
    config_file = LaunchConfiguration('config_file')
    map_mapping_file = LaunchConfiguration('map_mapping_file')
    enable_route_nav = LaunchConfiguration('enable_route_nav')
    # 根据camera_type选择不同的action service节点
    action_service_node = Node(
        package='multi_brains',
        executable=f'action_service_{camera_type}',
        name=f'action_service_{camera_type}',
        parameters=[
            {'text_chat_mode': text_chat_mode},
            {'image_topic': rgb_topic},
            {'config_file': config_file},
            {'map_mapping_file': map_mapping_file},
            {'enable_route_nav': enable_route_nav}
        ],
        output='screen'
    )

    service_group=TimerAction(
        period=10.0,
        actions=[
            Node(
                package='multi_brains',
                executable='model_service',
                name='model_service',
                parameters=[
                    {'text_chat_mode': text_chat_mode},
                    {'config_file': config_file}
                ],
                output='screen'
            ),
            action_service_node
        ]
    )
    return LaunchDescription([
        camrea_kin_node,       #启动相机和运动学结算节点
        bringup_node,          #小车底盘驱动
        *declared_arguments,    #声明启动参数
        service_group,          #延时启动服务节点
    ])





