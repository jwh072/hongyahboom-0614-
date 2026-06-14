cmake_minimum_required(VERSION 3.8)
project(auto_interfaces)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)

find_package(rosidl_default_generators REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "srv/WebSaveMap.srv"
  "action/Rot.action"
  "msg/LlmRequest.msg"
  "msg/DetectionObject.msg"
  "msg/LlmAutoDrive.msg"
  "msg/RoadRoute.msg"
  DEPENDENCIES geometry_msgs
)

ament_package()
