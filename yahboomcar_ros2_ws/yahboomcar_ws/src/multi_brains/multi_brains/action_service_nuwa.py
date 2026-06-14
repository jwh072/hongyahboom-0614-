import os
import  yaml
from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from interfaces.action import Rot
from cv_bridge import CvBridge
from std_msgs.msg import String,Bool,Int32
from sensor_msgs.msg import Image
from nav2_msgs.action import NavigateToPose
from geometry_msgs.msg import PoseStamped,Twist
from rclpy.action import ActionClient,ActionServer

import tkinter as tk
from PIL import ImageTk, Image as PILImage


from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
import time
import threading
import re
from colorama import Fore
from auto_interfaces.msg import LlmRequest,LlmAutoDrive
from rclpy.executors import MultiThreadedExecutor
from concurrent.futures import Future
import subprocess
from multi_brains.utils.common_tools import kill_process_tree,LogTranslator

import cv2
import math


class ActionController(Node):
    def __init__(self):
        super().__init__("actioncontroller_node")
        self.init_param_config()#初始化参数配置 /Initialize parameter configuration
        self.init_ros_comunication()# 初始化ROS通信 / Initialize ROS communication
        self.load_target_points()# 加载地图映射文件 / Load map mapping file
        self.get_logger().info(Fore.GREEN+"ROS_Action_Service Initialization completed"+Fore.RESET)

    def init_param_config(self):
        """
        初始化参数配置 / Initialize parameter configuration
        """
        # 参数文件
        self.declare_parameter("config_file", os.path.join(get_package_share_directory("multi_brains"), "config/multi_brains_setting.yaml"))
        self.config_file = self.get_parameter("config_file").get_parameter_value().string_value
        #相机话题
        self.declare_parameter("image_topic", "/ascamera_hp60c/camera_publisher/rgb0/image")
        self.image_topic = self.get_parameter("image_topic").get_parameter_value().string_value
        # 地图映射文件
        self.declare_parameter("map_mapping_file", os.path.join(get_package_share_directory("multi_brains"), "config/map_mapping.yaml"))
        self.map_mapping_file = self.get_parameter("map_mapping_file").get_parameter_value().string_value
        # 是否启用路网导航，默认关闭
        self.declare_parameter("enable_route_nav", False)
        self.enable_route_nav = self.get_parameter("enable_route_nav").get_parameter_value().bool_value
        self.get_logger().info(Fore.GREEN+f"enable_route_nav: {self.enable_route_nav}"+Fore.RESET)
        

        # 图片缓存路径
        self.image_cache_path =os.path.join(os.path.expanduser('~'),'yahboomcar_ros2_ws','yahboomcar_ws','cache','image.png')

        with open(self.config_file, "r") as file:
                config_param = yaml.safe_load(file)

        self.language=config_param.get("LANGUAGE","zh")# 语言设置 / Language setting
        self.debug_mode=config_param.get("DEBUG_MODE",False)#是否开启调试模式 / Whether to enable debug mode
        self.actionlog=LogTranslator(self.language)#创建日志翻译对象
        self.actionlog.load_translations_file(os.path.join(get_package_share_directory("multi_brains"),"language"))#加载语言文件/load language file
        self.action_runing = False # 当前是否有动作在执行 / Whether there is an action currently being executed
        self.first_record = True    # 首次记录位置 / First record
        self.interrupt_event = threading.Event()#打断事件，每次语音唤醒时打断所有正在进行的动作
        self.IS_SAVING = False #是否正在保存图像

        #打断正在导航标志
        self.nav_runing = False 
        self.nav_status = False

        #初始化动作对象
        self.face_follow_future = Future()
        self.get_dist_future = Future()
        self.apriltagFollow_future = Future() 
        self.qrFollow_future = Future() 
        self.gestureFollow_future = Future() 
        self.colcor_follow_future = Future() 
        self.follow_line_future = Future() 
        self.poseFollow_future = Future() 
        self.KCF_follow_future = Future() 

        self.road_net_nav_future=None
        self.image_msg=None
    
    def init_ros_comunication(self):
        """
        初始化创建ros通信对象、函数 / Initialize creation of ROS communication objects and functions
        """
        # 创建速度话题发布者 / Create velocity topic publisher
        self.cmd_vel_pub = self.create_publisher(Twist, "cmd_vel", 5)

        # 创建路网导航发布者 / Create road network navigation publisher
        self.road_net_nav_pub= self.create_publisher(PoseStamped, "road_net_nav", 10)

        #创建取消路网导航发布者 / Create road network navigation cancel publisher
        self.cancel_nav_pub= self.create_publisher(Bool, "road_net_nav_cancel", 5)

        # 创建LLM自动驾驶事件发布者 / Create LLM auto-drive event publisher
        self.llm_event_pub = self.create_publisher(LlmAutoDrive,'/llm_event',1)

        # 创建语音唤醒订阅者 / Create voice wake-up subscriber
        self.wakeup_sub = self.create_subscription(Bool, "wakeup_event", self.wakeup_callback, 5)

        self.finished_sub = self.create_subscription(
            Bool, "finished", self.finished_callback, 5
        )

        # 创建导航功能客户端，请求导航动作服务器 / Create navigation function client, request navigation action server
        self.navclient = ActionClient(self, NavigateToPose, "navigate_to_pose")

        # 创建动作执行服务器，用于接受动作列表，并执行动作 / Create action execution server to accept action lists and execute actions
        self._action_server = ActionServer(self, Rot, "/action_service", self.execute_callback)
        
        # 创建向dify-agent反馈动作执行结果的发布者 / Create a publisher to feedback action execution results to dify-agent
        self.llm_request_pub = self.create_publisher(LlmRequest, "llm_request_handler", 1)
        
        # 创建打断状态发布者 / Create interrupt status publisher
        self.interrupt_flag_pub = self.create_publisher(Bool, "interrupt_flag", 1)
        
        # 创建图像订阅者 / Create image subscriber
        self.image_sub = self.create_subscription(Image, self.image_topic, self.image_callback, 1)

        #深度距离话题订阅者 / Subscribe to wakeup topic
        self.dist_sub = self.create_subscription(Int32,'dist_topic',self.dist_callback,10)

        # 创建动作反馈订阅者,订阅外部程序的动作执行情况 / Create action feedback subscriber
        self.action_feedback_sub = self.create_subscription(String, "/action_feedback", self.action_feedback_callback, 5)
        
        # 创建TF订阅者 / Create TF subscriber
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # 创建CvBridge对象 / Create CvBridge object
        self.bridge = CvBridge()


    def load_target_points(self):
        """
        加载地图映射文件 /Load map mapping file
        """
        self.navpose_dict = {}
        self.road_net_dict = {}
        with open(self.map_mapping_file, "r") as file:
            full_target_points = yaml.safe_load(file)
            common_target_points = full_target_points.get("common_map_areas", {})
            road_net_target_points = full_target_points.get("road_net_map_areas", {})

        for name, data in common_target_points.items():#加载常规导航点 / Load common navigation points
            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.pose.position.x = data["position"]["x"]
            pose.pose.position.y = data["position"]["y"]
            pose.pose.position.z = data["position"]["z"]
            pose.pose.orientation.x = data["orientation"]["x"]
            pose.pose.orientation.y = data["orientation"]["y"]
            pose.pose.orientation.z = data["orientation"]["z"]
            pose.pose.orientation.w = data["orientation"]["w"]
            self.navpose_dict[name] = pose

        for name, data in road_net_target_points.items():#加载路网导航点 / Load road network navigation points
            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.pose.position.x = data["position"]["x"]
            pose.pose.position.y = data["position"]["y"]
            pose.pose.position.z = data["position"]["z"]
            pose.pose.orientation.x = data["orientation"]["x"]
            pose.pose.orientation.y = data["orientation"]["y"]
            pose.pose.orientation.z = data["orientation"]["z"]
            pose.pose.orientation.w = data["orientation"]["w"]
            self.road_net_dict[name] = pose

    def image_callback(self, msg:Image): 
        ''' 图像回调函数 / Image callback function '''
        if not self.IS_SAVING:
            self.image_msg = msg
        else:
            self.get_logger().warning("The image is being saved and no new information will be accepted")
    
    def cancel_goal_async(self):
        self.get_logger().info("nav2 cancel")
        cmd1 = "ros2 service call /navigate_to_pose/_action/cancel_goal action_msgs/srv/CancelGoal"
        cmd2 = ''' "{}"'''
        cmd = cmd1 +cmd2
        os.system(cmd)

    def wakeup_callback(self, msg:Bool):
        ''' 语音唤醒回调函数 / Voice wake-up callback function '''
        self.get_logger().info("wakeup received")
        self.llm_event_pub.publish(LlmAutoDrive(instruct="off_auto_drive",value=1))
        # self.__disable_alarm()
        if msg.data:
            if self.nav_runing:
                self.nav_runing = False
                self.nav_status = True
                self.cancel_goal_async()
            if self.action_runing:
                self.interrupt_event.set()
                self.stop_follow()
            if self.debug_mode: self.get_logger().info(self.actionlog.get_text("interrupt_1"))#调试模式下输出信息 / Output information in debug mode

    def finished_callback(self, msg):
        if msg.data:
            self.stop_follow()

    def stop_follow(self):
        self.get_logger().info("stop procress.....")
        futures = [
            self.face_follow_future,
            self.apriltagFollow_future,
            self.qrFollow_future,
            self.poseFollow_future,
            self.gestureFollow_future,
            self.colcor_follow_future,
            self.follow_line_future,
            self.KCF_follow_future,
            self.get_dist_future,
        ]
        for future in futures:
            if not future.done():
                future.set_result(True)

        if self.interrupt_event.is_set():
            return
        else:
            msg=LlmRequest()
            msg.llm_request=self.actionlog.get_text("finish_task")
            msg.robot_feedback=True
            self.llm_request_pub.publish(msg)

    

    def execute_callback(self, goal_handle):
        """
        动作执行回调函数 action execution callback function
        """

        actions = goal_handle.request.actions
        feedback_result = None
        if self.debug_mode: self.get_logger().info(self.actionlog.get_text("debug_log_1",actions=actions))
        self.action_runing = True
        for action in actions:
            if self.interrupt_event.is_set():
                break
            match = re.match(r"(\w+)\((.*)\)", action)
            action_name, args_str = match.groups()
            args = [arg.strip() for arg in args_str.split(",")] if args_str else []
            if not hasattr(self, action_name):
                self.get_logger().error(Fore.RED+f"action_service: {action} is invalid action, skip execution"+Fore.RESET)
            else:
                method = getattr(self, action_name)
                feedback_result = method(*args)

        if not self.interrupt_event.is_set():#向dify-agent反馈动作执行结果执行结果
            msg=LlmRequest()
            if feedback_result==False:
                #动作执行失败
                msg.llm_request=self.actionlog.get_text("action_feedback_2",action_name=actions)
                msg.robot_feedback=True
                self.llm_request_pub.publish(msg)
            elif feedback_result==True:
                #动作执行成功
                msg.llm_request=self.actionlog.get_text("action_feedback_1",action_name=actions)
                msg.robot_feedback=True
                self.llm_request_pub.publish(msg)
            elif feedback_result==None:
                #空操作不反馈
                if self.debug_mode: self.get_logger().info(self.actionlog.get_text("system_log_1"))

            if self.debug_mode: self.get_logger().info(msg.llm_request)

        if self.debug_mode: self.get_logger().info(self.actionlog.get_text("system_log_2"))
        self.action_runing = False
        self.interrupt_event.clear()
        goal_handle.succeed()
        result = Rot.Result()
        result.success = True
        return result

    def set_cmdvel(self, linear_x:str, linear_y:str, angular_z:str, duration:str)->None:
        ''' 发布cmd_vel速度指令 / Publish cmd_vel velocity command '''
        linear_x = float(linear_x)
        linear_y = float(linear_y)
        angular_z = float(angular_z)
        duration = float(duration)
        twist = Twist()
        twist.linear.x = linear_x*1.15
        twist.linear.y = linear_y
        twist.angular.z = angular_z
        self._execute_action(twist, durationtime=duration)
        self.stop()
        return True

    def stop(self):  # 停止
        twist = Twist()
        twist.linear.x = 0.0
        twist.linear.y = 0.0
        twist.angular.z = 0.0
        self.cmd_vel_pub.publish(twist)

    def move_left(self, angle, angular_speed):
        '''左转x度 / Turn left x degrees '''
        angle = float(angle)
        angular_speed = float(angular_speed)
        angle_rad = math.radians(angle)  # 将角度转换为弧度
        duration = abs(angle_rad*2.2 / angular_speed) 
        angular_speed = abs(angular_speed)
        twist = Twist()
        twist.linear.x = 0.5
        twist.angular.z = angular_speed
        self._execute_action(twist, duration)
        self.stop()
        return True

    def move_right(self, angle, angular_speed):
        '''右转x度 / Turn right x degrees '''
        angle = float(angle)
        angular_speed = float(angular_speed)
        angle_rad = math.radians(angle)  # 将角度转换为弧度
        duration = abs(angle_rad*2.2 / angular_speed) 
        angular_speed = -abs(angular_speed)
        twist = Twist()
        twist.linear.x = 0.5
        twist.angular.z = angular_speed
        self._execute_action(twist, duration)
        self.stop()
        return True

    def _execute_action(self, twist, durationtime:float=3.0):
        '''执行动作的内部函数 / Internal function to execute action '''
        start_time = time.time()
        while (time.time() - start_time) < durationtime:
            self.cmd_vel_pub.publish(twist)
            time.sleep(0.1)
        
    def get_current_pose(self):
        """
        获取当前在全局地图坐标系下的位置 /Get the current position in the global map coordinate system
        """
        transform = self.tf_buffer.lookup_transform("map", "base_footprint", rclpy.time.Time())
        pose = PoseStamped()
        pose.header.frame_id = "map"
        pose.pose.position.x = transform.transform.translation.x
        pose.pose.position.y = transform.transform.translation.y
        pose.pose.position.z = 0.0
        pose.pose.orientation = transform.transform.rotation
        self.navpose_dict["zero"] = pose
        position = pose.pose.position
        orientation = pose.pose.orientation
        self.get_logger().info(f"Recorded Pose: Position: x={position.x}, y={position.y},z={position.z},Orientation: x={orientation.x}, y={orientation.y}, z={orientation.z}, w={orientation.w}")
        return True

    def navigation(self, point_name):
        """
        从navpose_dict字典中获取目标点坐标.并导航到目标点
        """
        if self.enable_route_nav:
            # 使用路网导航 / Use road network navigation
            if self.__road_net_navigation(point_name):
                return True
            else:
                return None
        else:
            # 使用普通导航 / Use normal navigation
            if self.__normal_navigation(point_name):
                return True
            else:
                return None

    def __normal_navigation(self, point_name)->None:
        '''常规导航功能 / Normal navigation function '''
        msg=LlmRequest()
        self.nav_runing = True
        goal_handle = None
        point_name = point_name.strip("'\"")
        if point_name not in self.navpose_dict:
            self.get_logger().error(f"Target point '{point_name}' does not exist in the navigation dictionary." )
            msg.llm_request=self.actionlog.get_text("navigation_3",point_name=point_name)
            msg.robot_feedback=True
            self.llm_request_pub.publish(msg)
            return None

        if self.first_record:
            # 出发前记录当前在全局地图中的坐标(只有在每个任务周期的第一次执行时才会记录)/ before starting a new task, record the current pose in the global map
            transform = self.tf_buffer.lookup_transform(
                "map", "base_footprint", rclpy.time.Time()
            )
            pose = PoseStamped()
            pose.header.frame_id = "map"
            pose.pose.position.x = transform.transform.translation.x
            pose.pose.position.y = transform.transform.translation.y
            pose.pose.position.z = 0.0
            pose.pose.orientation = transform.transform.rotation
            self.navpose_dict["zero"] = pose
            self.road_net_dict["zero"] = pose
            self.first_record = False

        # 获取目标点坐标 /get_target_pose
        target_pose = self.navpose_dict.get(point_name)
        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = target_pose
        send_goal_future = self.navclient.send_goal_async(goal_msg)

        def goal_response_callback(future):
            goal_handle = future.result()
            if not goal_handle or not goal_handle.accepted:
                self.get_logger().error("Goal was rejected!")
                msg.llm_request=self.actionlog.get_text("goal_rejected",point_name=point_name)
                msg.robot_feedback=True
                self.llm_request_pub.publish(msg)
                return None

            get_result_future = goal_handle.get_result_async()

            def result_callback(future_result):
                result = future_result.result()

                if self.nav_status:
                    self.nav_status = False
                    self.nav_runing = False
                    msg.llm_request=self.actionlog.get_text("navigation_5",point_name=point_name)
                    msg.robot_feedback=True
                    self.llm_request_pub.publish(msg)
                    return None
                else:
                    if result.status == 4:
                        self.nav_runing = False
                        msg.llm_request=self.actionlog.get_text("navigation_2",point_name=point_name)
                        msg.robot_feedback=True
                        self.llm_request_pub.publish(msg)
                        # self.get_logger().info("Navigation  success!")
                        return None
                    else:
                        # self.get_logger().info(f"Navigation failed with status: {self.result.status}")
                        self.nav_runing = False
                        msg.llm_request=self.actionlog.get_text("navigation_4",point_name=point_name)
                        msg.robot_feedback=True
                        self.llm_request_pub.publish(msg)
                        return None

            get_result_future.add_done_callback(result_callback)
        send_goal_future.add_done_callback(goal_response_callback)


    def __road_net_navigation(self, point_name):
        '''路网导航功能 / Road network navigation function '''
        msg=LlmRequest()
        self.road_net_nav_future = Future()
        goal_msg=PoseStamped()
        #构造终点
        point_name = point_name.strip("'\"")
        goal_msg = self.road_net_dict.get(point_name)

        self.road_net_nav_pub.publish(goal_msg)

        while not self.road_net_nav_future.done():
            if self.interrupt_event.is_set():
                self.cancel_nav_pub.publish(Bool(data=True))
                self.get_logger().info(Fore.GREEN+"Road net navigation None"+Fore.RESET)
                return None
            time.sleep(0.1)
        result = self.road_net_nav_future.result()
        # self.__disable_alarm()
        self.get_logger().info(f"Navigation result: {result.data}")
        if result.data =="road_net_nav_succeeded":
            self.get_logger().info(Fore.GREEN+"Road net navigation succeeded"+Fore.RESET)
            # msg.llm_request=self.actionlog.get_text("navigation_2",point_name=point_name)
            # msg.robot_feedback=True
            # self.llm_request_pub.publish(msg)
            return True
        else: 
            # msg.llm_request=self.actionlog.get_text("navigation_4",point_name=point_name)
            # msg.robot_feedback=True
            # self.llm_request_pub.publish(msg)
            return False

    def control_sign(self, mode)->None:
        '''控制自动驾驶中的标志物的使能'''
        if mode=="enable":
            self.llm_event_pub.publish(LlmAutoDrive(instruct="enable",value=9))
        elif mode=="disable":
            self.llm_event_pub.publish(LlmAutoDrive(instruct="disable",value=9))
        return True

    def control_autodrive(self, mode)->None:
        '''是否启动自动驾驶模式
        mode:enable启动自动驾驶模式,disable关闭自动驾驶模式
        value:在接收端未使用
        '''
        if mode=="enable":
            self.llm_event_pub.publish(LlmAutoDrive(instruct="start_auto_drive",value=1))
        elif mode=="disable":
            self.llm_event_pub.publish(LlmAutoDrive(instruct="off_auto_drive",value=1))
        return True#返回执行结果,该动作必定成功

    def alarm(self,mode)->None:
        '''灯光和声音报警 / Alarm action '''
        if mode=="on":
            self.llm_event_pub.publish(LlmAutoDrive(instruct="alarm", value=1))
        elif mode=="off":
            self.llm_event_pub.publish(LlmAutoDrive(instruct="alarm", value=0))
        return True#返回执行结果,该动作必定成功

    def __disable_alarm(self):
        '''中断灯光和声音报警'''
        self.llm_event_pub.publish(LlmAutoDrive(instruct="alarm", value=0))

    def action_feedback_callback(self, msg:String):
        ''' 外部动作反馈回调函数 / External action feedback callback function '''
 
        if msg.data =="road_net_nav_succeeded":
            if self.road_net_nav_future and not self.road_net_nav_future.done():
                self.road_net_nav_future.set_result(msg)
        elif msg.data =="road_net_nav_failed":
            if self.road_net_nav_future and not self.road_net_nav_future.done():
                self.road_net_nav_future.set_result(msg)

    def seewhat(self):
        """
        保存当前视角图像,反馈给dify-agent
        """
        self.save_single_image()
        msg=LlmRequest()
        msg.llm_request=self.actionlog.get_text("image_feedback")
        msg.robot_feedback=True
        self.llm_request_pub.publish(msg)
        return None

    def save_single_image(self):
        """
        保存一张图片 / Save a single image
        """
        self.IS_SAVING=True
        time.sleep(0.1)
        if self.image_msg is None:
            self.get_logger().info("No image received yet.")  # 尚未接收到图像...
            return
        try:
            # 将ROS图像消息转换为OpenCV图像 / Convert ROS image message to OpenCV image
            cv_image = self.bridge.imgmsg_to_cv2(self.image_msg, "bgr8")
            # 保存图片 / Save the image
            cv2.imwrite(self.image_cache_path, cv_image)
            display_thread = threading.Thread(target=self.display_saved_image)
            display_thread.start()

        except Exception as e:
            self.get_logger().info(f"The saving image: {e}")  # 保存图像时出错...
        self.IS_SAVING=False

        return True


    def display_saved_image(self):
        try:
            root = tk.Tk()
            root.title("Image Viewer")    
            img = PILImage.open(self.image_cache_path)
            photo = ImageTk.PhotoImage(img)
            label = tk.Label(root, image=photo)
            label.pack()
            root.after(4000, root.destroy)
            root.mainloop()
        except Exception as e:
            print(f"Unable to display image: {e}")
        
        return True

    def cancel(self):
        cmd1 = "ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "
        cmd2 = '''"{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"'''
        cmd = cmd1 +cmd2
        os.system(cmd)

    def follow_line(self,color):
        self.follow_line_future = Future() #复位Future对象 
        color = color.strip("'\"")  # 去掉单引号和双引号
        if color == 'red':
            target_color = float(1)
        elif color == 'green':
            target_color = float(2)
        elif color == 'blue':
            target_color = float(3)
        elif color == 'yellow':
            target_color = float(4)
        else:
            self.get_logger().info('color_sort:error')
            return

        process_1= subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl_depth', 'voice_follow_line','--ros-args','-p',f'colcor:={target_color}'])
        while not self.follow_line_future.done():
            if self.interrupt_event.is_set():
                break
            time.sleep(0.1)

        kill_process_tree(process_1.pid)
        self.cancel()
        return None

    def colcor_follow(self,color):
        self.colcor_follow_future = Future() #复位Future对象 
        color = color.strip("'\"")  # 去掉单引号和双引号
        if color == 'red':
            target_color = float(1)
        elif color == 'green':
            target_color = float(2)
        elif color == 'blue':
            target_color = float(3)
        elif color == 'yellow':
            target_color = float(4)
        else:
            self.get_logger().info('color_sort:error')
            return

        process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl_depth', 'voice_colorTracker','--ros-args','-p',f'colcor:={target_color}'])
        while not self.colcor_follow_future.done():
            if self.interrupt_event.is_set():
                break
            time.sleep(0.1)

        kill_process_tree(process_1.pid)
        self.cancel()
        return None

    def face_follow(self):
        self.face_follow_future = Future() #复位Future对象 
        process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl_depth', 'voice_face_follow'])
        while not self.face_follow_future.done():
            if self.interrupt_event.is_set():
                break
            time.sleep(0.1)
        kill_process_tree(process_1.pid)
        self.cancel()
        return None

    def apriltagFollow(self):
        self.apriltagFollow_future = Future() #复位Future对象
        process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl_depth', 'voice_apriltagFollow'])
        while not self.apriltagFollow_future.done():
            if self.interrupt_event.is_set():
                break
            time.sleep(0.1)
            
        kill_process_tree(process_1.pid)
        self.cancel()
        return None

    def qrFollow(self):
        self.qrFollow_future = Future() #复位Future对象 
        process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl_depth', 'voice_qrFollow'])
        while not self.qrFollow_future.done():
            if self.interrupt_event.is_set():
                break
            time.sleep(0.1)
        kill_process_tree(process_1.pid)
        self.cancel()
        return None

    def gestureFollow(self):
        self.gestureFollow_future = Future() #复位Future对象 
        process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl_depth', 'voice_gestureFollow'])
        while not self.gestureFollow_future.done():
            if self.interrupt_event.is_set():
                break
            time.sleep(0.1)
        kill_process_tree(process_1.pid)
        self.cancel()
        return None

    def poseFollow(self):
        self.poseFollow_future = Future() #复位Future对象 
        process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl_depth', 'voice_poseFollow'])
        while not self.interrupt_event.is_set():
            if self.interrupt_event.is_set():
                break
            time.sleep(0.1)
        kill_process_tree(process_1.pid)
        self.cancel()
        return None

    def get_dist(self,x,y):
        self.get_dist_future = Future() #复位Future对象 
        x1 = int(x)
        y1 = int(y)
        process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl_depth', 'voice_get_dist','--ros-args','-p',f'x:={x1}','-p',f'y:={y1}'])
        while not self.get_dist_future.done():
            if self.interrupt_event.is_set():
                break
            time.sleep(0.1)

        kill_process_tree(process_1.pid)
        return None
    
    def KCF_follow(self,x1,y1,x2,y2):
        self.KCF_follow_future = Future() #复位Future对象 
        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)

        process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl_depth', 'voice_KCF_Tracker','--ros-args','-p',f'x1:={x1}','-p',f'y1:={y1}','-p',f'x2:={x2}','-p',f'y2:={y2}'])
        # time.sleep(1.0)#睡眠2秒等待线程稳定

        while not self.KCF_follow_future.done():
            if self.interrupt_event.is_set():
                break
            time.sleep(0.1)

        kill_process_tree(process_1.pid)
        self.cancel()
        return None

    def dist_callback(self,msg):
        self.get_logger().info(f"进入距离回调函数")
        self.get_dist_future.set_result(True)
        self.dist = msg.data
        self.dist = self.dist*0.001
        
        if self.language ==  "zh":
            llm_request_msg = LlmRequest()
            llm_request_msg.llm_request = self.actionlog.get_text("action_feedback_dist", action_name=f"{self.dist:.2f}")
            llm_request_msg.robot_feedback=True
            self.llm_request_pub.publish(llm_request_msg)
        else:
            self.dist_status_pub(f'Robot feedback: Detected a distance of {self.dist} meters')

    def finishtask(self):
        """空操作,不反馈消息，用于结束反馈/No operation, no feedback message, used to end feedback"""
        return None
    def finish_dialogue(self):
        '''结束任务周期,通知model_service重置会话/End the task cycle and notify model_service to reset the session'''
        self.first_record = True  # 重置导航记录标志位 # Reset navigation record flag
        self.is_recording = False  # 重置录音标志位  # Reset recording flag
        self.interrupt_event.clear()  # 清除打断标志  # Clear interrupt flag

        msg=LlmRequest()
        msg.llm_request="finish"
        msg.robot_feedback=True
        self.llm_request_pub.publish(msg)
        return None

def main(args=None):
    rclpy.init(args=args)
    action_service = ActionController()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(action_service)
    executor.spin()
    action_service.destroy_node()
    executor.shutdown()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
