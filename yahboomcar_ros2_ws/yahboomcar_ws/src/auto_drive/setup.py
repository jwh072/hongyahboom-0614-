from setuptools import find_packages, setup
import os
from glob import glob
package_name = 'auto_drive'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'system_vioce'), glob('system_vioce/**'))
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='jetson',
    maintainer_email='jetson-nx@example.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'record_video = auto_drive.record_video:main',
            'pub_video=auto_drive.pub_video:main',
            'auto_drive = auto_drive.auto_drive:main',
            "cali_midline=auto_drive.cali_midline:main",
            "yolo_detect=auto_drive.yolo_detect:main",

        ],
    },
)
