from launch import LaunchDescription
from launch_ros.actions import Node
import os
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    camera_type = os.getenv('CAMERA_TYPE', 'usb')
    laser_driver_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([os.path.join(
        get_package_share_directory('yahboomcar_bringup'), 'launch'),
         '/laser_bringup_launch.py'])
    )
    if camera_type == 'usb':
        camera_launch = IncludeLaunchDescription(
            PythonLaunchDescriptionSource([os.path.join(
            get_package_share_directory('usb_cam'), 'launch'),
            '/camera.launch.py'])
            )
    else:
        camera_launch = IncludeLaunchDescription(
            PythonLaunchDescriptionSource([os.path.join(
            get_package_share_directory('ascamera'), 'launch'),
            '/hp60c.launch.py'])
        )

    return LaunchDescription([laser_driver_launch,camera_launch])

