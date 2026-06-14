#include <string>
#include <memory>
#include <vector>

#include "cartographer/common/configuration_file_resolver.h"
#include "cartographer/io/proto_stream.h"
#include "cartographer/mapping/map_builder.h"
#include "cartographer_ros/node_constants.h"
#include "cartographer_ros/node_options.h"
#include "cartographer_ros/ros_log_sink.h"
#include "cartographer_ros_msgs/srv/finish_trajectory.hpp"
#include "cartographer_ros_msgs/srv/get_trajectory_states.hpp"
#include "cartographer_ros_msgs/srv/start_trajectory.hpp"
#include "cartographer_ros_msgs/msg/status_code.hpp"
#include "geometry_msgs/msg/pose_with_covariance_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>


namespace {
std::unique_ptr<cartographer::mapping::MapBuilder> map_builder_;
}  // namespace

class SetInitposeFromRvizNode : public rclcpp::Node {
 public:
  SetInitposeFromRvizNode() : Node("set_initpose_from_rviz") {
    this->declare_parameter<std::string>("configuration_directory", "");
    this->declare_parameter<std::string>("configuration_basename", "");
    this->declare_parameter<std::string>("load_state_filename", "default_file.pbstream");

    

    this->get_parameter("configuration_directory", configuration_directory_);
    this->get_parameter("configuration_basename", configuration_basename_);
    this->get_parameter("load_state_filename", load_state_filename_);


    // 打印参数值
    RCLCPP_INFO(this->get_logger(), "参数配置路径: %s", configuration_directory_.c_str());
    RCLCPP_INFO(this->get_logger(), "参数文件名称: %s", configuration_basename_.c_str());
    RCLCPP_INFO(this->get_logger(), "pbstream的地图名称: %s", load_state_filename_.c_str());

    




    if (configuration_directory_.empty() || configuration_basename_.empty()) {
      RCLCPP_ERROR(this->get_logger(), "缺少配置名称参数");
      throw std::runtime_error("Missing configuration parameters");
    }

    // Load pbstream
    cartographer::io::ProtoStreamReader reader(load_state_filename_);
    cartographer_ros::NodeOptions node_options;
    std::tie(node_options, std::ignore) = cartographer_ros::LoadOptions(
        configuration_directory_, configuration_basename_);
    map_builder_ = absl::make_unique<cartographer::mapping::MapBuilder>(
        node_options.map_builder_options);
    map_builder_->LoadState(&reader, true);

    // Create subscription
    RCLCPP_INFO(this->get_logger(), "********************************************");
    RCLCPP_INFO(this->get_logger(), "正在创建订阅'initialpose'节点");
    RCLCPP_INFO(this->get_logger(), "********************************************");
    sub_move_base_simple_ = this->create_subscription<geometry_msgs::msg::PoseWithCovarianceStamped>(
        "initialpose", 1,
        std::bind(&SetInitposeFromRvizNode::move_base_simple_callback, this, std::placeholders::_1));
  }

 private:
  void move_base_simple_callback(const geometry_msgs::msg::PoseWithCovarianceStamped::SharedPtr msg) {

    RCLCPP_INFO(this->get_logger(), "**************************************************");


    RCLCPP_INFO(this->get_logger(), "Timestamp: %u.%u", msg->header.stamp.sec, msg->header.stamp.nanosec);
        
    // 打印坐标框架
    RCLCPP_INFO(this->get_logger(), "Frame ID: %s", msg->header.frame_id.c_str());

    // 打印位置
    RCLCPP_INFO(this->get_logger(), "位置坐标: x=%.2f, y=%.2f, z=%.2f", 
                    msg->pose.pose.position.x, 
                    msg->pose.pose.position.y, 
                    msg->pose.pose.position.z);

    // 打印方位（四元数）
    RCLCPP_INFO(this->get_logger(), "四元数: x=%.2f, y=%.2f, z=%.2f, w=%.2f", 
                    msg->pose.pose.orientation.x, 
                    msg->pose.pose.orientation.y, 
                    msg->pose.pose.orientation.z, 
                    msg->pose.pose.orientation.w);

    RCLCPP_INFO(this->get_logger(), "**************************************************");
    // Create service clients
    auto client_get_trajectory_states = this->create_client<cartographer_ros_msgs::srv::GetTrajectoryStates>(
        cartographer_ros::kGetTrajectoryStatesServiceName);
    auto client_finish_trajectory = this->create_client<cartographer_ros_msgs::srv::FinishTrajectory>(
        cartographer_ros::kFinishTrajectoryServiceName);
    auto client_start_trajectory = this->create_client<cartographer_ros_msgs::srv::StartTrajectory>(
        cartographer_ros::kStartTrajectoryServiceName);

    // Get trajectory states
    auto srv_get_trajectory_states = std::make_shared<cartographer_ros_msgs::srv::GetTrajectoryStates::Request>();
    if (!client_get_trajectory_states->wait_for_service(std::chrono::seconds(5))) {
      RCLCPP_ERROR(this->get_logger(), "GetTrajectoryStates service not available.");
      return;
    }

    RCLCPP_INFO(this->get_logger(), "**************************************************");

    auto future_get_states = client_get_trajectory_states->async_send_request(srv_get_trajectory_states);
    if (rclcpp::spin_until_future_complete(this->get_node_base_interface(), future_get_states) !=
        rclcpp::FutureReturnCode::SUCCESS) {
      RCLCPP_ERROR(this->get_logger(), "Failed to call GetTrajectoryStates.");
      return;
    }

    RCLCPP_INFO(this->get_logger(), "********************34345******************************");

    auto response_get_states = future_get_states.get();


    RCLCPP_ERROR(this->get_logger(), "Error getting trajectory states: %s",
                   response_get_states->status.message.c_str());
    if (response_get_states->status.code != cartographer_ros_msgs::msg::StatusCode::OK) {
      RCLCPP_ERROR(this->get_logger(), "Error getting trajectory states: %s",
                   response_get_states->status.message.c_str());
      return;
    }

    RCLCPP_INFO(this->get_logger(), "********************34345********1**********************");

    int current_trajectory_id = -1;
    for (size_t i = 0; i < response_get_states->trajectory_states.trajectory_state.size(); i++) {
      if (response_get_states->trajectory_states.trajectory_state.at(i) ==
          cartographer_ros_msgs::msg::TrajectoryStates::ACTIVE) {
        current_trajectory_id = response_get_states->trajectory_states.trajectory_id.at(i);
      }
    }

    RCLCPP_INFO(this->get_logger(), "********************34345********2**********************");

    if (current_trajectory_id == -1) {
      RCLCPP_ERROR(this->get_logger(), "No active trajectory!");
      return;
    }

    // Finish current trajectory
    auto srv_finish_trajectory = std::make_shared<cartographer_ros_msgs::srv::FinishTrajectory::Request>();
    srv_finish_trajectory->trajectory_id = current_trajectory_id;

    RCLCPP_INFO(this->get_logger(), "********************34345********3**********************");

    if (!client_finish_trajectory->wait_for_service(std::chrono::seconds(5))) {
      RCLCPP_ERROR(this->get_logger(), "FinishTrajectory service not available.");
      return;
    }

    auto future_finish = client_finish_trajectory->async_send_request(srv_finish_trajectory);
    if (rclcpp::spin_until_future_complete(this->get_node_base_interface(), future_finish) !=
        rclcpp::FutureReturnCode::SUCCESS) {
      RCLCPP_ERROR(this->get_logger(), "Failed to call FinishTrajectory.");
      return;
    }

    // Start new trajectory
    tf2::Transform traj_ref_tf;
    auto node_poses = map_builder_->pose_graph()->GetTrajectoryNodePoses();
    const auto traj_ref_pose = node_poses.BeginOfTrajectory(0)->data.global_pose;
    traj_ref_tf.getOrigin() = tf2::Vector3(traj_ref_pose.translation().x(),
                                           traj_ref_pose.translation().y(),
                                           traj_ref_pose.translation().z());
    traj_ref_tf.setRotation(tf2::Quaternion(traj_ref_pose.rotation().x(),
                                            traj_ref_pose.rotation().y(),
                                            traj_ref_pose.rotation().z(),
                                            traj_ref_pose.rotation().w()));

    tf2::Transform map_tf;
    tf2::fromMsg(msg->pose.pose, map_tf);
    tf2::Transform relative_initpose_tf = traj_ref_tf.inverse() * map_tf;

    auto srv_start_trajectory = std::make_shared<cartographer_ros_msgs::srv::StartTrajectory::Request>();
    srv_start_trajectory->configuration_directory = configuration_directory_;
    srv_start_trajectory->configuration_basename = configuration_basename_;
    srv_start_trajectory->relative_to_trajectory_id = 0;
    srv_start_trajectory->use_initial_pose = true;
    tf2::toMsg(relative_initpose_tf, srv_start_trajectory->initial_pose);

    if (!client_start_trajectory->wait_for_service(std::chrono::seconds(5))) {
      RCLCPP_ERROR(this->get_logger(), "StartTrajectory service not available.");
      return;
    }

    auto future_start = client_start_trajectory->async_send_request(srv_start_trajectory);
    if (rclcpp::spin_until_future_complete(this->get_node_base_interface(), future_start) !=
        rclcpp::FutureReturnCode::SUCCESS) {
      RCLCPP_ERROR(this->get_logger(), "Failed to call StartTrajectory.");
      return;
    }
  }

  std::string configuration_directory_;
  std::string configuration_basename_;
  std::string load_state_filename_;
  rclcpp::Subscription<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr sub_move_base_simple_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);


  // 打印日志
  auto logger = rclcpp::get_logger("set_initpose_from_rviz");
  RCLCPP_INFO(logger, "rviz中设置初始化点节点启动");

  //auto node = rclcpp::Node::make_shared("SetInitposeFromRvizNode");

  auto node = std::make_shared<SetInitposeFromRvizNode>();


  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}