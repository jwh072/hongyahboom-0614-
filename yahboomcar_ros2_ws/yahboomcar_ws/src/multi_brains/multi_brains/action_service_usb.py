import os
import re
import time
import yaml
import math
import cv2
import threading
import subprocess

from ament_index_python.packages import get_package_share_directory
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient, ActionServer
from rclpy.executors import MultiThreadedExecutor
from concurrent.futures import Future

from interfaces.action import Rot
from std_msgs.msg import String, Bool, Int16MultiArray
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist, PoseStamped
from nav2_msgs.action import NavigateToPose
from cv_bridge import CvBridge

from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener

import tkinter as tk
from PIL import ImageTk, Image as PILImage

from colorama import Fore
from auto_interfaces.msg import LlmRequest, LlmAutoDrive
from yahboomcar_msgs.msg import ServoControl
from Rosmaster_Lib import Rosmaster
from multi_brains.utils.common_tools import kill_process_tree, LogTranslator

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
        self.interrupt_event.clear()
        self.is_recording = False #录音状态 / Recording status
        self.IS_SAVING = False #是否正在保存图像 /Is saving image
        self.image_msg = None #图像处理对象 / Image processing object

        # 打断正在导航标志
        self.nav_runing = False 
        self.nav_status = False

        #外部动作相关对象/external action related objects
        self.apriltagTracker_future = Future()
        self.faceTracker_future = Future()
        self.gestureTracker_future = Future()
        self.poseTracker_future = Future()
        self.qrTracker_future = Future()
        self.colorTracker_future = Future()
        self.monoTracker_future = Future()

        self.apriltagFollow_future = Future()
        self.faceFollow_future = Future()
        self.gestureFollow_future = Future()
        self.poseFollow_future = Future()
        self.qrFollow_future = Future()
        self.colorFollow_future = Future()
        self.follow_line_future = Future()

        self.road_net_nav_future=None

    def init_ros_comunication(self):
        """
        初始化创建ros通信对象、函数 / Initialize creation of ROS communication objects and functions
        """

        #创建舵机话题发布者
        self.pub_Servo = self.create_publisher(ServoControl, "/Servo", 10)
        self.servo_angle = ServoControl()
        self.servo_angle_temp = 0
        self.servo_angle.s1 = self.init_servos1 = int(os.environ.get("INIT_SERVO_S1"))
        self.servo_angle.s2 = self.init_servos2 = int(os.environ.get("INIT_SERVO_S2"))
        bot = Rosmaster()
        bot.set_pwm_servo(2, self.init_servos1)
        bot.set_pwm_servo(3, self.init_servos2)
        del bot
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
                
        # 创建图像订阅者 / Create image subscriber
        self.image_sub = self.create_subscription(Image, self.image_topic, self.image_callback, 1)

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

    def action_feedback_callback(self, msg:String):
        ''' 外部动作反馈回调函数 / External action feedback callback function '''
 
        if msg.data =="road_net_nav_succeeded":
            if self.road_net_nav_future and not self.road_net_nav_future.done():
                self.road_net_nav_future.set_result(msg)
        elif msg.data =="road_net_nav_failed":
            if self.road_net_nav_future and not self.road_net_nav_future.done():
                self.road_net_nav_future.set_result(msg)

    def wakeup_callback(self,msg): 
        ''' 语音唤醒回调函数 / Voice wake-up callback function '''
        self.get_logger().info("wakeup received")
        self.llm_event_pub.publish(LlmAutoDrive(instruct="off_auto_drive",value=1))
        #self.__disable_alarm()
        if msg.data:
            if self.nav_runing:
                self.nav_runing = False
                self.nav_status = True
                self.cancel_goal_async()
            if self.action_runing:
                self.interrupt_event.set()
                self.stop_track()
            if self.debug_mode: self.get_logger().info(self.actionlog.get_text("interrupt_1"))#调试模式下输出信息 / Output information in debug mode



    def cancel_goal_async(self):
        cmd1 = "ros2 service call /navigate_to_pose/_action/cancel_goal action_msgs/srv/CancelGoal"
        cmd2 = ''' "{}"'''
        cmd = cmd1 +cmd2
        os.system(cmd)

    def finished_callback(self,msg): 
        if msg.data:     
            self.stop_track()
            #self.cancel()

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
    
    def action_status_pub(self, key, **kwargs):
        """
        多语言版本的动作结果发布方法
        :param key: 文本标识
        :param**kwargs: 占位符参数
        """
        text_template = self.feedback_largemoel_dict[self.language].get(key)

        try:
            message = text_template.format(**kwargs)
        except KeyError as e:
            self.get_logger().error(f"Translation placeholder error: {e} (key: {key})")
            message = f"[Translation failed: {key}]"

        # 发布消息
        self.actionstatus_pub.publish(String(data=message))
        self.get_logger().info(f"Published message: {message}")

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
                    #return False
                else:
                    if result.status == 4:
                        self.nav_runing = False
                        msg.llm_request=self.actionlog.get_text("navigation_2",point_name=point_name)
                        msg.robot_feedback=True
                        self.llm_request_pub.publish(msg)
                        return None
                        #return True
                    else:
                        self.nav_runing = False
                        #self.get_logger().info(f"Navigation failed with status: {result.status}")
                        msg.llm_request=self.actionlog.get_text("navigation_4",point_name=point_name)
                        msg.robot_feedback=True
                        self.llm_request_pub.publish(msg)
                        return None
                        #return False

            get_result_future.add_done_callback(result_callback)
        send_goal_future.add_done_callback(goal_response_callback)

    def __road_net_navigation(self, point_name):
        '''路网导航功能 / Road network navigation function '''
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
            return True
        else: 
            return False

    def wait(self, duration):
        duration = float(duration)
        time.sleep(duration)
        return True     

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
        
    def set_cmdvel(self,linear_x,linear_y, angular_z,duration):#发布cmd_vel
        # 将参数从字符串转换为浮点数
        linear_x = float(linear_x)
        linear_y = float(linear_y)
        angular_z = float(angular_z)
        duration = float(duration)
        twist = Twist()       
        twist.linear.x =  linear_x*1.15
        twist.linear.y = linear_y
        twist.angular.z = angular_z
        self._execute_action(twist,durationtime=duration)
        self.stop()
        return True
        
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

    def stop(self):# 停止
        twist = Twist()
        twist.linear.x = 0.0
        twist.linear.y = 0.0        
        twist.angular.z = 0.0
        self._execute_action(twist,1)

    def stop_servo(self):# 停止舵机
        self.servo_angle.s1 = self.init_servos1
        self.servo_angle.s2 = self.init_servos2
        for i in range(3):
            self.pub_Servo.publish(self.servo_angle) 
    
    def servo1_move(self,angular): # 1号舵机转到x度
        angular = int(angular)
        self.servo_angle.s1 = int(max(0, min(180, angular)))
        self.pub_Servo.publish(self.servo_angle)
        return True

    def servo2_move(self,angular): # 2号舵机转到x度
        angular = int(angular)
        self.servo_angle_temp = self.servo_angle.s2 = int(max(0, min(100, angular)))
        if not 30 <= self.servo_angle.s1 <= 150:
            self.servo_angle.s2 = max(10, self.servo_angle.s2)
        self.pub_Servo.publish(self.servo_angle)
        self.servo_angle.s2 = self.servo_angle_temp
        return True

    def servo_init(self): # 舵机复位
        self.servo_angle.s1 = self.init_servos1
        self.servo_angle.s2 = self.init_servos2
        self.pub_Servo.publish(self.servo_angle)
        return True

    def servo_shake(self): #舵机摇头30度
        bot = Rosmaster()
        delay = 0.3
        bot.set_pwm_servo(2, self.init_servos1)
        bot.set_pwm_servo(3, self.init_servos2 )
        for _ in range(2):
            bot.set_pwm_servo(2, self.init_servos1 - 30)
            time.sleep(0.3)
            bot.set_pwm_servo(2, self.init_servos1 + 30)
            time.sleep(0.3)
        time.sleep(0.5)
        bot.set_pwm_servo(2, self.init_servos1)
        del bot
        return True

    def servo_nod(self): #舵机点头30度
        bot = Rosmaster()
        delay = 0.3
        bot.set_pwm_servo(2, self.init_servos1)
        bot.set_pwm_servo(3, self.init_servos2)
        for _ in range(2):
            bot.set_pwm_servo(3, self.init_servos2 - 30)
            time.sleep(0.3)
            bot.set_pwm_servo(3, self.init_servos2 + 30)
            time.sleep(0.3)
        time.sleep(0.5)
        bot.set_pwm_servo(2, self.init_servos1)
        bot.set_pwm_servo(3, self.init_servos2)
        del bot
        return True

    def _execute_action(self, twist, durationtime:float=3.0):
        '''执行动作的内部函数 / Internal function to execute action '''
        start_time = time.time()
        while (time.time() - start_time) < durationtime:
            self.cmd_vel_pub.publish(twist)
            time.sleep(0.1)

    def cancel(self):
        cmd1 = "ros2 topic pub --once /cmd_vel geometry_msgs/msg/Twist "
        cmd2 = '''"{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"'''
        cmd = cmd1 +cmd2
        os.system(cmd)

        cmd1 = "ros2 topic pub -1 /Servo yahboomcar_msgs/msg/ServoControl "
        cmd2 = f'''"{{'s1': {self.init_servos1}, 's2': {self.init_servos2}}}"'''
        cmd = cmd1 +cmd2
        os.system(cmd)

    def stop_track(self):
        self.get_logger().info("stop procress.....")
        futures = [
            self.apriltagTracker_future,
            self.faceTracker_future,
            self.gestureTracker_future,
            self.poseTracker_future,
            self.qrTracker_future,
            self.colorTracker_future,
            self.monoTracker_future,

            self.apriltagFollow_future,
            self.faceFollow_future,
            self.gestureFollow_future,
            self.poseFollow_future,
            self.qrFollow_future,
            self.colorFollow_future,
            self.follow_line_future,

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
        
    def apriltagTracker(self):
        try:
            self.apriltagTracker_future = Future()
            process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl', 'apriltagTracker'])
            while not self.apriltagTracker_future.done():
                if self.interrupt_event.is_set():
                    break
                time.sleep(0.1)
            self.get_logger().info(f'killed process_pid')
            kill_process_tree(process_1.pid)
            self.cancel()
            return None
        except:
            self.get_logger().error('apriltagTracker Startup failure')
            return False

    def faceTracker(self):
        try:
            self.faceTracker_future = Future()
            process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl', 'faceTracker'])
            while not self.faceTracker_future.done():
                if self.interrupt_event.is_set():
                    break
                time.sleep(0.1)  
            self.get_logger().info(f'killed process_pid')
            kill_process_tree(process_1.pid)
            self.cancel()
            return None
        except:
            self.get_logger().error('faceTracker Startup failure')
            return False

    def gestureTracker(self):
        try:
            self.gestureTracker_future = Future()
            process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl', 'gestureTracker'])
            while not self.gestureTracker_future.done():
                if self.interrupt_event.is_set():
                    break
                time.sleep(0.1)    
            self.get_logger().info(f'killed process_pid')
            kill_process_tree(process_1.pid)
            self.cancel()
            return None
        except:
            self.get_logger().error('gestureTracker Startup failure')
            return False
    
    def poseTracker(self):
        try:
            self.poseTracker_future = Future()
            process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl', 'poseTracker'])
            while not self.poseTracker_future.done():
                if self.interrupt_event.is_set():
                    break
                time.sleep(0.1)    
            self.get_logger().info(f'killed process_pid')
            kill_process_tree(process_1.pid)
            self.cancel()
            return None
        except:
            self.get_logger().error('poseTracker Startup failure')
            return False
          
    def qrTracker(self):
        try:
            self.qrTracker_future = Future()
            process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl', 'qrTracker'])
            while not self.qrTracker_future.done():
                if self.interrupt_event.is_set():
                    break
                time.sleep(0.1)
            self.get_logger().info(f'killed process_pid')
            kill_process_tree(process_1.pid)
            self.cancel()
            return None
        except:
            self.get_logger().error('qrTracker Startup failure')
            return False


    def colorTrack(self,color):
        try:
            self.colorTracker_future = Future()
            color = color.strip("'\"")
            if color == 'red':
                target_color = int(1)
            elif color == 'green':
                target_color = int(2)
            elif color == 'blue':
                target_color = int(3)
            elif color == 'yellow':
                target_color = int(4)
            else:
                target_color = int(1)
            process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl', 'colorTracker','--ros-args','-p',f'target_color:={target_color}'])
            while not self.colorTracker_future.done():
                if self.interrupt_event.is_set():
                    break
                time.sleep(0.1)
            self.get_logger().info(f'killed process_pid')
            kill_process_tree(process_1.pid)
            self.cancel()
            return None
        except:
            self.get_logger().error('colorTrack Startup failure')
            return False
            
    def monoTracker(self,x1,y1,x2,y2):
        try:
            self.monoTracker_future = Future()
            x1 = int(x1)
            x2 = int(x2)
            y1 = int(y1)
            y2 = int(y2)
            process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl', 'monoTracker','--ros-args','-p',f'x1:={x1}','-p',f'y1:={y1}','-p',f'x2:={x2}','-p',f'y2:={y2}'])
            while not self.monoTracker_future.done():
                if self.interrupt_event.is_set():
                    break
                time.sleep(0.1)
            self.get_logger().info(f'killed process_pid')   
            kill_process_tree(process_1.pid)
            self.cancel()
            return None
        except:
            self.get_logger().error('monoTracker Startup failure')
            return False
        
    def apriltagFollow(self):
        try:
            self.apriltagFollow_future = Future()
            process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl', 'apriltagFollow'])
            while not self.apriltagFollow_future.done():
                if self.interrupt_event.is_set():
                    break
                time.sleep(0.1)
            self.get_logger().info(f'killed process_pid') 
            kill_process_tree(process_1.pid)
            self.cancel()
            return None
        except:
            self.get_logger().error('apriltagFollow Startup failure')
            return False
        
    def faceFollow(self):
        try:  
            self.faceFollow_future = Future()
            process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl', 'faceFollow'])
            while not self.faceFollow_future.done():
                if self.interrupt_event.is_set():
                    break
                time.sleep(0.1)
            self.get_logger().info(f'killed process_pid') 
            kill_process_tree(process_1.pid)
            self.cancel()
            return None
        except:
            self.get_logger().error('faceFollow Startup failure')
            return False

    def gestureFollow(self):
        try:
            self.gestureFollow_future = Future()
            process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl', 'gestureFollow'])
            while not self.gestureFollow_future.done():
                if self.interrupt_event.is_set():
                    break
                time.sleep(0.1)
            self.get_logger().info(f'killed process_pid') 
            kill_process_tree(process_1.pid)
            self.cancel()
            return None
        except:
            self.get_logger().error('gestureFollow Startup failure')
            return False

    def poseFollow(self):
        try:
            self.poseFollow_future = Future()
            process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl', 'poseFollow'])
            while not self.poseFollow_future.done():
                if self.interrupt_event.is_set():
                    break
                time.sleep(0.1)
            self.get_logger().info(f'killed process_pid') 
            kill_process_tree(process_1.pid)
            self.cancel()
            return None
        except:
            self.get_logger().error('poseFollow Startup failure')
            return False

    def qrFollow(self):
        try:
            self.qrFollow_future = Future()
            process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl', 'qrFollow'])
            while not self.qrFollow_future.done():
                if self.interrupt_event.is_set():
                    break
                time.sleep(0.1)
            self.get_logger().info(f'killed process_pid') 
            kill_process_tree(process_1.pid)
            self.cancel()
            return None
        except:
            self.get_logger().error('qrFollow Startup failure')
            return False

    def colorFollow(self,color):
        try:
            self.colorFollow_future = Future() 
            color = color.strip("'\"")
            if color == 'red':
                target_color = int(1)
            elif color == 'green':
                target_color = int(2)
            elif color == 'blue':
                target_color = int(3)
            elif color == 'yellow':
                target_color = int(4)
            else:
                target_color = int(1)
            process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl', 'colorFollow','--ros-args','-p',f'target_color:={target_color}'])
            while not self.colorFollow_future.done():
                if self.interrupt_event.is_set():
                    break
                time.sleep(0.1)
            self.get_logger().info(f'killed process_pid') 
            kill_process_tree(process_1.pid)
            self.cancel()
            return None
        except:
            self.get_logger().error('colorFollow Startup failure')
            return False

    def follow_line(self,color):
        try:
            self.follow_line_future = Future()
            color = color.strip("'\"")
            if color == 'red':
                target_color = int(1)
            elif color == 'green':
                target_color = int(2)
            elif color == 'blue':
                target_color = int(3)
            elif color == 'yellow':
                target_color = int(4)
            else:
                target_color = int(1)
            process_1 = subprocess.Popen(['ros2', 'run', 'yahboomcar_voice_ctrl', 'follow_line','--ros-args','-p',f'target_color:={target_color}'])
            while not self.follow_line_future.done():
                if self.interrupt_event.is_set():
                    break
                time.sleep(0.1)
            self.get_logger().info(f'killed process_pid')   
            kill_process_tree(process_1.pid)
            self.cancel() 
            return None
        except:
            self.get_logger().error('follow_line Startup failure')
            return False

    # 核心程序，解析动作列表并执行  # Core program, parse and execute action list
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

    def finishtask(self):
        """空操作,不反馈消息，用于结束反馈/No operation, no feedback message, used to end feedback"""
        return None
        
    def save_single_image(self):
        """
        保存一张图片 / Save a single image
        """
        self.IS_SAVING=True
        time.sleep(0.1)
        if self.image_msg is None:
            self.get_logger().warning("No image received yet.")  # 尚未接收到图像...
            return
        try:
            # 将ROS图像消息转换为OpenCV图像 / Convert ROS image message to OpenCV image
            cv_image = self.bridge.imgmsg_to_cv2(self.image_msg, "bgr8")
            # 保存图片 / Save the image
            cv2.imwrite(self.image_cache_path, cv_image)
            display_thread = threading.Thread(target=self.display_saved_image)
            display_thread.start()

        except Exception as e:
            self.get_logger().error(f"Error saving image: {e}")  # 保存图像时出错...
        self.IS_SAVING=False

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

    def image_callback(self, msg):  # 图像回调函数 / Image callback function
        if not self.IS_SAVING:
            self.image_msg = msg
        else:
            self.get_logger().warning("The image is being saved and no new information will be accepted")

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

