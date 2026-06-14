from setuptools import setup

package_name = "a1_lane_center"

setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            "share/" + package_name + "/launch",
            [
                "launch/lane_center_obstacle.launch.py",
                "launch/lane_canny_grid_debug.launch.py",
            ],
        ),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="student",
    maintainer_email="student@example.com",
    description="Educational lane-center keeping and obstacle avoidance for ROSMASTER-A1.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "lane_center_obstacle = a1_lane_center.lane_center_obstacle:main",
            "lane_canny_grid_debug = a1_lane_center.lane_canny_grid_debug:main",
        ],
    },
)
