import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.actions import IncludeLaunchDescription,TimerAction
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    CAMERA_TYPE = os.environ['CAMERA_TYPE']#获取相机类型Get camera type
    #相机类型检查，不同类型相机话题名称不同
    if CAMERA_TYPE == 'nuwa':
        bringup_camera_launch = IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                os.path.join(get_package_share_directory('ascamera'), 'launch'),
                '/hp60c.launch.py'
            ])
        )
    else:
        bringup_camera_launch = IncludeLaunchDescription(
            PythonLaunchDescriptionSource([
                os.path.join(get_package_share_directory('usb_cam'), 'launch'),
                '/camera.launch.py'
            ])
        ) 


    #启动参数Startup parameters
    declared_arguments = []
    declared_arguments.append(
        DeclareLaunchArgument(
            "output_path",
            default_value="/home/jetson",
            description="Video save path/视频保存路径 ",
        )
    )
    declared_arguments.append(
        DeclareLaunchArgument(
            "fps",
            default_value=30,
            description="Video frame rate/视频帧率 ",
        )
    )


    output_path=LaunchConfiguration('output_path')
    fps = LaunchConfiguration('fps')


    record_video_ndoe=Node(
        package='auto_drive',
        executable='record_video',
        name='record_video',
        output='screen',
        parameters=[
            {'output_path': output_path},
            {'fps': fps},
            {'image_topic': rgb_topic},
        ],
    )
    return LaunchDescription([
        *declared_arguments,    #声明启动参数Declare startup parameters
        bringup_camera_launch,  #启动相机驱动 /Start the camera driver
        record_video_ndoe,       #启动录制视频节点/Start recording video node
    ])





