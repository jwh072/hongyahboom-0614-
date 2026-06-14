import rclpy
from rclpy.node import Node
import tf2_ros
import geometry_msgs.msg
from tf2_ros import TransformListener
from tf2_geometry_msgs import do_transform_pose
from scipy.spatial.transform import Rotation as R
from std_msgs.msg import Float32,Bool,Int16,UInt16
from geometry_msgs.msg import PoseStamped

class TfListenerNode(Node):
    def __init__(self):
        super().__init__('tf_listener_node')
        self.declare_parameter('robot_id', 'robot2')
        self.robot_id = self.get_parameter('robot_id').get_parameter_value().string_value
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        
        if self.robot_id == 'robot2':
            self.target_point = 'point2'
            self.pub_topic = f"/{self.robot_id}/goal_pose"
        elif self.robot_id == 'robot3':
            self.target_point = 'point3'
            self.pub_topic = f"/{self.robot_id}/goal_pose"
        else:
            self.get_logger().error(f"Unsupported robot_id: {self.robot_id}")
            raise ValueError(f"Unsupported robot_id: {self.robot_id}")

        self.pub_robot_pose = self.create_publisher(PoseStamped, self.pub_topic, 10)

        self.goal_pose = PoseStamped()
        self.goal_pose.header.frame_id = "map"
        
        # Initialize previous values to track changes
        self.prev_x = 0.0
        self.prev_y = 0.0
        self.prev_z = 0.0
        self.prev_w = 0.0

        self.timer = self.create_timer(0.1, self.timer_callback)
        
    def timer_callback(self):
        self.get_point()

    def get_point(self):
        try:
            transform = self.tf_buffer.lookup_transform('map', self.target_point, rclpy.time.Time())
            quaternion = [0, 0, transform.transform.rotation.z, transform.transform.rotation.w]
            rotation = R.from_quat(quaternion)
            euler_angles = rotation.as_euler('xyz', degrees=True)
            
            current_x = transform.transform.translation.x
            current_y = transform.transform.translation.y
            current_z = transform.transform.rotation.z
            current_w = transform.transform.rotation.w

            if current_z != self.prev_z or current_w != self.prev_w or abs(current_x - self.prev_x)>0.01 or abs(current_y - self.prev_y)>0.01:
                print("quaternion: ",quaternion)
                print("transform: ",transform.transform.translation)
                print("euler_angles: ",euler_angles)
                print("----------------------")

                self.goal_pose.pose.position.x = transform.transform.translation.x
                self.goal_pose.pose.position.y = transform.transform.translation.y
                self.goal_pose.pose.orientation.z = transform.transform.rotation.z
                self.goal_pose.pose.orientation.w = transform.transform.rotation.w
                self.pub_robot_pose.publish(self.goal_pose)

                self.prev_z = current_z
                self.prev_w = current_w
                self.prev_x = current_x
                self.prev_y = current_y

        except (tf2_ros.TransformException, KeyError) as e:
            self.get_logger().warn(f"Could not transform: {e}")

        
def main(args=None):
    rclpy.init(args=args)
    node = TfListenerNode()
    rclpy.spin(node)
    rclpy.shutdown()

if __name__ == '__main__':
    main()