#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import time
import os
import threading
from auto_interfaces.msg import DetectionObject
from .utils.common_tools import PID_CONTROLLER,get_rgb_topic
import queue
from geometry_msgs.msg import Twist
from std_msgs.msg import ColorRGBA,String,Bool
from auto_interfaces.msg import LlmAutoDrive
from colorama import Fore
from ament_index_python.packages import get_package_share_directory
from rclpy.executors import MultiThreadedExecutor
import cv2
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from .utils.yolov11_infer import Lane_Detect
import pygame
from geometry_msgs.msg import PoseStamped
from tf2_ros.buffer import Buffer
from tf2_ros.transform_listener import TransformListener
import math
###########################################################
#                     yolo目标检测
###########################################################
# 0: greenlight                 绿灯
# 1: honking                    鸣笛
# 2: parkA                      停车场A
# 3: parkB                      停车场B
# 4: redlight                   红灯
# 5: school                     学校
# 6: sidewalk                   人行道 
# 7: sidewalk_ground            地面人行道
# 8: speedlimit                 限速
# 9: stop                       停止
# 10: straight                  直行
# 11: turnright                 右转    
# 12: turnright_ground          地面右转
# 13: yellowlight               黄灯
###########################################################
#                 yolo车道线检测
# 0: lane
###########################################################
class Object():
    '''存放目标检测结果类'''
    def __init__(self,class_name,confidence,object_distance):
        self.class_name=class_name
        self.confidence=confidence
        self.object_distance=object_distance


class AutoDrive(Node):
    def __init__(self):
        super().__init__('AutoDrive')
        #声明参数 declare parameters
        self.declare_parameter('turn_radius', 0.4)      # 转弯半径
        self.declare_parameter('drive_speed', 0.15)     # 线速度大小
        self.declare_parameter('angular_speed', -0.70)    # 角速度大小
        self.declare_parameter('duration',2.0)          # 转向时间
        self.declare_parameter('cooldown_time', 3.0)    # 检测事件响应时间间隔（秒）
        
        self.declare_parameter('DEBUG_MODE', False)     
        self.declare_parameter('DEBUG_MODE_2', False)   
        self.declare_parameter('DEBUG_MODE_3', False)   
        self.declare_parameter('DEBUG_MODE_4', True)   
        self.declare_parameter('START_AutoDrive',False)

        self.declare_parameter('Kp', -1.0)
        self.declare_parameter('Ki', 0.0)
        self.declare_parameter('Kd', 0.0)
        self.declare_parameter('Kp_1', -0.3)
        self.declare_parameter('Ki_1', 0.0)
        self.declare_parameter('Kd_1', 0.0)

        self.declare_parameter('initial_error', 0.0)
        self.declare_parameter('max_integral', 1000.0)
        self.declare_parameter('angular_factor', 1.5)
        self.declare_parameter('image_size', [640,480])
        self.declare_parameter('out_park', False)
        self.declare_parameter('min_error_angular', 0.03)
        self.declare_parameter('enable_route_nav', False)
        self.declare_parameter('tr_threshold', 7)
        self.declare_parameter('enable_smart_right_turn', False)
        #获取参数Get parameters
        self.declare_parameter("config_file", os.path.join(get_package_share_directory("auto_drive"), 'config',"yolo_param.yaml"))
        self.config_file = self.get_parameter("config_file").get_parameter_value().string_value
        self.declare_parameter("midline_file_path", os.path.join(get_package_share_directory("auto_drive"), 'config',"midline_points.yaml"))
        self.midline_file_path = self.get_parameter("midline_file_path").get_parameter_value().string_value


        # 获取参数 get parameters
        self.R = self.get_parameter('turn_radius').value
        self.drive_speed = self.get_parameter('drive_speed').value
        self.angular_speed = self.get_parameter('angular_speed').value
        self.duration = self.get_parameter('duration').value
        self.cooldown_time = self.get_parameter('cooldown_time').value
        self.DEBUG_MODE = self.get_parameter("DEBUG_MODE").value
        self.START_AutoDrive = self.get_parameter("START_AutoDrive").value
        self.Kp = self.get_parameter('Kp').value
        self.Ki = self.get_parameter('Ki').value
        self.Kd = self.get_parameter('Kd').value
        self.Kp_1 = self.get_parameter('Kp_1').value
        self.Ki_1 = self.get_parameter('Ki_1').value
        self.Kd_1 = self.get_parameter('Kd_1').value

        self.max_integral = self.get_parameter('max_integral').value
        self.angular_factor = self.get_parameter('angular_factor').value
        self.image_size=self.get_parameter("image_size").value
        self.out_park=self.get_parameter('out_park').value
        self.DEBUG_MODE = self.get_parameter("DEBUG_MODE").value
        self.DEBUG_MODE_2=self.get_parameter("DEBUG_MODE_2").value
        self.DEBUG_MODE_3=self.get_parameter("DEBUG_MODE_3").value
        self.DEBUG_MODE_4=self.get_parameter("DEBUG_MODE_4").value

        self.enable_smart_right_turn = self.get_parameter('enable_smart_right_turn').value

        #导航
        self.min_error_angular = self.get_parameter('min_error_angular').value
        self.enable_route_nav = self.get_parameter('enable_route_nav').value
        self.initial_error = self.get_parameter('initial_error').value
        self.tr_threshold = self.get_parameter('tr_threshold').value
        
        #音效
        self.honk_audio_path = os.path.join(get_package_share_directory('auto_drive'),'system_vioce','honk.mp3')#鸣笛 honk sound
        self.unlock_audio_path = os.path.join(get_package_share_directory('auto_drive'),'system_vioce','unlock.mp3')#解锁 unlock sound
        self.alarm_audio_path=os.path.join(get_package_share_directory('auto_drive'),'system_vioce','fire_alarm.mp3')#警报 alert sound
        
        #ros通信 ros communication
        self.sign_sub=self.create_subscription(DetectionObject,'/sign_detect',self.sign_callback,1)
        self.llm_event_sub = self.create_subscription(LlmAutoDrive,'/llm_event',self.llm_event_callback,5)
        rgb_topic = "/video_frames" if self.DEBUG_MODE_2 else get_rgb_topic()
        self.subscription = self.create_subscription(Image, rgb_topic, self.image_callback, 1)
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.rgb_pub = self.create_publisher(ColorRGBA, '/rgb', 3)
        self.add_on_set_parameters_callback(self.parameters_callback)

        self.road_net_nav_sub= self.create_subscription(PoseStamped, "road_net_nav", self.recentest_pose_callback, 10)
        self.road_net_nav_pub= self.create_publisher(PoseStamped, "road_net_nav", 1)
        self.cancel_nav_pub= self.create_publisher(Bool, "/cancel_net_nav", 1)


        self.pid_controller = PID_CONTROLLER(self.Kp, self.Ki, self.Kd,self.max_integral)
        self.pid_controller_1 = PID_CONTROLLER(self.Kp_1, self.Ki_1, self.Kd_1,self.max_integral)
        self.current_speed=Twist()
        self.bridge = CvBridge()
        self.event_queue=queue.Queue(1)

        
        #创建车道线检测实例和线程Create lane line detection instances and threads
        self.lane_detect = Lane_Detect(self.config_file,self.midline_file_path)
        if not self.lane_detect.init_yolo_engine():
            self.get_logger().error(Fore.RED+"Failed to init Lane_Detect model."+Fore.RESET)
            raise Exception
        handle_event_thread = threading.Thread(target=self.handle_events)#创建一个线程来处理yolo目标识别事件
        handle_event_thread.daemon = True
        handle_event_thread.start()

        handle_lane_thread = threading.Thread(target=self.handle_lane)#创建一个线程来处理车道线识别相关业务Create a thread to handle lane line recognition related tasks.
        handle_lane_thread.daemon = True
        handle_lane_thread.start()


        self.last_processed_time = {}  # 记录每个类别最后一次处理的时间
        self.recentest_pose=PoseStamped()
        self.error_mode=99
        self.lanekeeping_enable=False
        self.last_sign = None  # 记录上一次处理的路标
        self.action_runing=False

        self.turn_is_runing=False
        self.turn_action_active=False  # 转向动作执行标志，此模式下暂停车道线速度控制
      
        self.prev_time_1 = time.time()
        self.frame_count_1 = 0
        self.fps_1 = 0.0
        self.sign_enable_list = [True] * 14
        self.last_error_mode=99

        if self.enable_route_nav:
            self.enable_auto_drive(False)
            self.recentest_pose=PoseStamped()
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)

        # 初始化初始误差补偿相关变量Initialize the relevant variables for initial error compensation
        self.initial_error_sum = 0.0
        self.initial_error_count = 0
        self.initial_error_calculated = False
        self.initial_error_samples=100
        self.turn_right_conunt=0
        self.__set_current_speed()
        self.get_logger().info(Fore.GREEN+'AutoDrive node started'+Fore.RESET)
        self.get_logger().info(Fore.GREEN+f'enable_route_nav: {self.enable_route_nav}'+Fore.RESET)

        
    def recentest_pose_callback(self, msg:PoseStamped):
        '''记录最近一次的导航目标'''
        self.recentest_pose = msg
        self.get_logger().info(Fore.GREEN+f'recentest_pose:{self.recentest_pose}'+Fore.RESET)


    def image_callback(self, msg: Image):
        '''ros图像回调函数,将ROS图像转换为OpenCV格式,加入处理队列中
        The ROS image callback function converts the ROS image to OpenCV format and adds it to the processing queue.
        '''
        cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self.lane_detect.put_image(cv_image.copy())

    def handle_lane(self)->None:
        '''处理车道线识别的检测结果Processing lane line recognition detection results'''
        while True:
            try:
                frame = self.lane_detect.image_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            infer_start = time.time()
            results =self.lane_detect.get_infer_result(frame, stream=True)
            #初始化默认值Initialize default values
            left_box = None
            right_box = None
            left_candidates = []
            right_candidates = []

            for res in results:
                boxes = res.boxes  # 检测对象边界框Boxes object for bounding box outputs
                if self.DEBUG_MODE: frame = res.plot()
                if boxes is not None:
                    for i in range(len(boxes)):
                        box_coords = boxes.xyxy[i].tolist()        # 获取边界框坐标 (xyxy格式: xmin, ymin, xmax, ymax) Get the bounding box coordinates (xyxy format: xmin, ymin, xmax, ymax)
                        lane=self.lane_detect.classify_lane_direction(frame,box_coords,debug=self.DEBUG_MODE)
                        if lane=="left":
                            left_candidates.append(box_coords)
                        elif lane=="right":
                            right_candidates.append(box_coords)

            if len(left_candidates)>0 :
                left_box = max(left_candidates, key=lambda box: box[3]) # 选择最靠近底部的边界框（ymax最大）Select the bounding box closest to the bottom (with the largest ymax).
            if len(right_candidates)>0:
                right_box = max(right_candidates, key=lambda box: ((box[2] - box[0])**2 + (box[3] - box[1])**2)**0.5)
            
            # Process the frame and get the result
            frame = self.__handle_lane_detect_result(left_box, right_box, frame)
            infer_end = time.time()
            
            self.frame_count_1 += 1
            curr_time = time.time()
            time_diff = curr_time - self.prev_time_1
            if time_diff >= 1.0:
                self.fps_1 = self.frame_count_1 / time_diff
                self.frame_count_1 = 0
                self.prev_time_1 = curr_time
            cv2.putText(frame,f"FPS: {self.fps_1:.2f}",(10, 25),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0, 255, 0),1,)
            
            infer_time = (infer_end - infer_start) * 1000
            cv2.putText(frame, f"Infer: {infer_time:.1f} ms", (10, 45),cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)

            cv2.imshow("Auto-Drive Panel", frame)
            cv2.waitKey(1)

            
    def __handle_lane_detect_result(self,left_box,right_box,frame):
        '''车道居中保持处理Lane centering processing'''
        error_mode = 99
        angular_z=0.0
        error_angular = [0.0, 0.0]  # 默认角度偏差Default angle deviation
        if left_box is not None: k_left=self.lane_detect.draw_left_line(frame, left_box)
        if right_box is not None: k_right=self.lane_detect.draw_right_line(frame, right_box)

        if left_box is not None and right_box is not None and left_box[0]<right_box[0] :
            #如果左右车道线都存在，则绘制左右车道线和交点If both left and right lane lines exist, draw the left and right lane lines and their intersection.
            error_mode=0  #标记误差模式，居中模式：0，左偏模式：1，右偏模式：2Marking error modes: Centering mode: 0, Left-skewed mode: 1, Right-skewed mode: 2
            frame,x_center,y_center=self.lane_detect.draw_center_point(frame,left_box,right_box,debug=self.DEBUG_MODE_4) #绘制实时车道中心点 Draw the real-time lane center 
            avg_offset=self.lane_detect.cal_point_to_lane_line_distance(left_box,right_box)
            if self.DEBUG_MODE_3 : self.__calculate_init_error(avg_offset)
            error_angular=self.lane_detect.cal_error_angular(x_center,y_center)#计算车身与中心点的角度误差Calculate the angular error between the vehicle body and the center point
            
        elif left_box is not None and right_box is None:
            error_mode=1
            self.lane_detect.prev_center=None
        elif right_box is not None and left_box is None :
            error_mode=2
            self.lane_detect.prev_center=None
        elif left_box is None and right_box is None:
            error_mode=3
            self.lane_detect.prev_center=None
        #self.get_logger().info(f"error_mode{error_mode}")

        # 转向动作激活时，暂停车道线速度控制
        if self.turn_action_active:
            return frame

        if error_mode==0 :
            '''左右车道线均存在 Both left and right lane lines exist'''
            # if error_angular[1]>= self.min_error_angular or error_angular[1]<=-abs(self.min_error_angular):
            if abs(error_angular[1])> self.min_error_angular:
                angular_z=self.pid_controller.pid_control(error_angular[1])
                angular_z=min(angular_z,0.3)
                angular_z=max(angular_z,-0.3)
                self.__set_current_speed(linear_x=self.drive_speed,angular_z=angular_z)
            # else:
            #     linear_y=self.pid_controller_1.pid_control(avg_offset-10.18)
            #     linear_y=min(linear_y,0.05)
            #     linear_y=max(linear_y,-0.05)
            #     self.__set_current_speed(linear_x=self.drive_speed,linear_y=linear_y)
        elif error_mode==1:
            '''只有左边车道线Only the left lane line'''
            if_infer=self.lane_detect.IF_lane_intersection(left_box)
            if if_infer is not None:
                # 如果 infer_result 为真，则说明有交点，则根据角度偏差进行控制If infer_result is true, it means there is an intersection point, and control is then performed based on the angle deviation.
                angular_z=self.angular_speed
            else:
                if left_box[0]>self.lane_detect.start_point[0]:
                    angular_z=self.angular_speed
                else:
                    angular_z=0.0
            self.__set_current_speed(linear_x=self.drive_speed,angular_z=angular_z)
        elif error_mode==2:
            '''只有右边车道线Only the right lane line'''
            if self.enable_smart_right_turn:
                # 新的智能右转逻辑 New smart right turn logic
                if right_box[0]<self.lane_detect.start_point[0]:
                    self.turn_right_conunt+=1
                    if self.turn_right_conunt>self.tr_threshold:
                        angular_z=-self.angular_speed
                        self.__set_current_speed(linear_x=0.1,angular_z=angular_z)
                        self.turn_right_conunt=0
                else:
                    self.turn_right_conunt=0
            else:
                # 原有的直行逻辑 Original straight-line logic
                angular_z=0.0
                self.__set_current_speed(linear_x=self.drive_speed,angular_z=0.0)
        elif error_mode==3:
            '''左右车道线均不存在 Both left and right lane lines do not exist'''
            if self.last_error_mode==1:
                '''视野盲区，看不到面前的车道线，则向左转 Blind area, cannot see lane lines ahead, turn left'''
                self.__set_current_speed(linear_x=self.drive_speed,angular_z=-0.2)

        else:
            '''其余情况 Other cases'''
            angular_z=0.0
            self.__set_current_speed(linear_x=self.drive_speed,angular_z=0.0)
            
        self.last_error_mode=error_mode

        # 在图像上显示角度偏差Display angular deviation on the image 
        cv2.putText(frame, f"angle-dev: {error_angular[1]:.2f} rad", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
        if self.DEBUG_MODE_4: self.lane_detect.draw_midline(frame)
        return frame

    def llm_event_callback(self,msg:LlmAutoDrive):
        '''llm事件回调函数'''
        if msg.instruct=='start_auto_drive':
            self.enable_auto_drive(True)#启动自动驾驶(使能速度自动驾驶的话题)
            self.turn_action_active = False
            self.play_audio(self.unlock_audio_path)
            self.__set_current_speed(self.drive_speed)
        if msg.instruct=='off_auto_drive':
            self.enable_auto_drive(False)
            self.turn_action_active = True
        if msg.instruct=='enable':
            #打开交通信号响应
            self.__enable_sign(4)
            self.__enable_sign(9)
            self.__enable_sign(13)
        if msg.instruct=='disable':
            #关闭交通信号响应
            self.__disable_sign(4)
            self.__disable_sign(9)
            self.__disable_sign(13)
        if msg.instruct=='alarm':
            self.alarm(msg.value)
    
    def enable_auto_drive(self,state:bool):
        if state:
            self.START_AutoDrive=True
            self.get_logger().info("enable_auto_drive")
        else:
            self.get_logger().info("disable_auto_drive")
            self.START_AutoDrive=False
            self.__set_current_speed()
            self.cmd_vel_pub.publish(self.current_speed)



    def parameters_callback(self, params):
        '''更新参数回调'''
        for param in params:
            if param.name == 'turn_radius':
                self.R = param.value
            elif param.name == 'drive_speed':
                self.drive_speed = param.value
            elif param.name == 'angular_speed':
                self.angular_speed = param.value
            elif param.name == 'duration':
                self.duration = param.value
            elif param.name == 'cooldown_time':
                self.cooldown_time = param.value
            elif param.name == 'DEBUG_MODE':
                self.DEBUG_MODE = param.value
            elif param.name == 'START_AutoDrive':
                self.START_AutoDrive = param.value
                if self.START_AutoDrive:
                    self.play_audio(self.unlock_audio_path)
                    self.__set_current_speed(self.drive_speed)
                else:
                    self.__set_current_speed()
                    self.cmd_vel_pub.publish(self.current_speed)

            elif param.name == 'enable_route_nav':
                self.enable_route_nav = param.value
                self.pid_controller.set_param(kp=self.enable_route_nav)

            elif param.name == 'Kp':
                self.Kp = param.value
                self.pid_controller.set_param(kp=self.Kp)
            elif param.name == 'Ki':
                self.Ki = param.value
                self.pid_controller.set_param(ki=self.Ki)
            elif param.name == 'Kd':
                self.Kd = param.value
                self.pid_controller.set_param(kd=self.Kd)
            elif param.name == 'max_integral':
                self.max_integral = param.value
                self.pid_controller.set_param(integral_limit=self.max_integral)
            elif param.name == 'angular_factor':
                self.angular_factor = param.value
            elif param.name == 'out_park':
                self.out_park=param.value
                if self.out_park:
                    object=Object("out_park",1.0,0)
                    self.event_queue.put(object)

            elif param.name == 'DEBUG_MODE':
                self.DEBUG_MODE = param.value
            elif param.name == 'DEBUG_MODE_2':
                self.DEBUG_MODE_2=param.value
            elif param.name == 'DEBUG_MODE_3':
                self.DEBUG_MODE_3=param.value
            elif param.name == 'DEBUG_MODE_4':
                self.DEBUG_MODE_4=param.value
            elif param.name == 'initial_error':
                self.initial_error=param.value
            elif param.name == 'tr_threshold':
                self.tr_threshold=param.value
            elif param.name == 'Kp_1':
                self.Kp_1 =param.value
                self.pid_controller_1.set_param(kp=self.Kp_1)

            elif param.name == 'Ki_1':
                self.Ki_1 =param.value
                self.pid_controller_1.set_param(Ki=self.Ki_1)

            elif param.name == 'Kd_1':
                self.Kd_1 =param.value
                self.pid_controller_1.set_param(Kd=self.Kd_1)

            self.get_logger().info(f"{param.name} updated to {param.value}")

    def sign_callback(self,msg:DetectionObject):
        '''订阅yolo识别结果'''
        class_name = msg.class_name
        object_distance=self._get_distance(msg.ymin)
        object=Object(msg.class_name,msg.confidence,object_distance)

        if self.enable_route_nav != True:
            if self.error_mode == 1:
                return
        
        # 检查是否正在运行动作
        if self.action_runing:
            return
        
        # 检查冷却时间（基于类别的冷却）
        current_time = time.time()
        if class_name in self.last_processed_time:
            time_diff = current_time - self.last_processed_time[class_name]
            if time_diff < self.cooldown_time:
                # 该类别仍在冷却期内，跳过处理
                return
        
        # 检查是否是重复路标（与上一次处理的路标相同）
        if class_name == self.last_sign:
            return

        # 将事件加入队列
        try:
            self.event_queue.put(object, block=False)
        except queue.Full:
            self.get_logger().warn("Event queue is full, skipping sign")

    def handle_events(self):
        '''处理目标识别事件'''
        while True:
            if not self.event_queue.empty(): 
                try:
                    object:Object = self.event_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                    
                self.action_runing = True
                current_sign = object.class_name
                # self.get_logger().info(f"current_sign {current_sign}")
                try:
                    if object.class_name=="straight" and self.sign_enable_list[10]:
                        self.go_straight()
                    elif object.class_name=="turnright" and self.sign_enable_list[11]:
                        self.turn('right')
                    elif object.class_name=="turnright_ground":
                        pass
                    elif object.class_name=="honking" and self.sign_enable_list[1]:
                        self.car_horn()
                    elif object.class_name== "sidewalk" and self.sign_enable_list[6]:
                        self.slow_down()
                    elif object.class_name=="sidewalk_ground" and self.sign_enable_list[7]:
                        pass
                    elif object.class_name=="speedlimit" and self.sign_enable_list[8]:
                        self.slow_down()
                    elif object.class_name=="stop" and self.sign_enable_list[9]:
                        self.stop()
                    elif object.class_name=="school" and self.sign_enable_list[5]:
                        self.school()
                    elif object.class_name=="parkA" and self.sign_enable_list[2]:
                        self.parking_A()
                    elif object.class_name=="parkB" and self.sign_enable_list[3]:
                        self.parking_B()
                    elif object.class_name=="greenlight" and self.sign_enable_list[0]:
                        self.greenlight()
                    elif object.class_name =="redlight" and self.sign_enable_list[4]:
                        self.red_stop()
                    elif object.class_name=="yellowlight" and self.sign_enable_list[13]:
                        self.stop()
                    elif object.class_name=="out_park" :
                        self.out_parking()
                    
                    # 记录该类别最后一次处理时间
                    self.last_processed_time[current_sign] = time.time()
                    # 记录上一次处理的路标

                    self.last_sign = current_sign
                    
                except Exception as e:
                    self.get_logger().error(f"Error processing sign {current_sign}: {str(e)}")
                finally:
                    self.action_runing = False
            else:
                time.sleep(0.1)

    def __calculate_init_error(self,avg_offset):
        '''计算居中位置的误差初始化Calculate the initial error of the center position'''
        if self.initial_error_count < self.initial_error_samples:
            self.initial_error_sum += avg_offset
            self.initial_error_count += 1
            self.get_logger().info(f"Collecting initial error sample {self.initial_error_count}/{self.initial_error_samples}: {avg_offset:.2f}")
        else:
            self.initial_error = self.initial_error_sum / self.initial_error_samples
            self.initial_error_calculated = True
            self.get_logger().info(f"Initial error calculated: {self.initial_error:.2f}")
            self.initial_error_sum=0
            self.initial_error_count=0
            self.DEBUG_MODE_3=False
            

    def turnright_ground(self):
        '''地面右转标识转向'''
        self.get_logger().info('turn right by ground_sign')
        self.turn_is_runing=True
        time.sleep(self.duration)
        self.turn_is_runing=False
        pass

    def turn(self,direction):
        '''转向'''
             
        self.get_logger().info(f'Turn action started: {direction}')


        if self.R == 0:#原地转向
            if direction == 'left':
                # self.get_logger().info('turn left')
                self.__set_current_speed(angular_z=self.angular_speed )
            elif direction == 'right':
                # self.get_logger().info('turn right')
                self.__set_current_speed(angular_z=-self.angular_speed  )
        else:#带半径转弯
            if direction == 'left':
                self.get_logger().info('turn left')
                self.__set_current_speed(linear_x=self.drive_speed, angular_z=self.drive_speed / self.R )
            elif direction == 'right':
                # self.get_logger().info('turn right')
                # self.__set_current_speed(linear_x=self.drive_speed, angular_z=0.02)
                time.sleep(3.6)
                self.turn_action_active = True  # 设置转向动作标志
                self.__set_current_speed(linear_x=self.drive_speed, angular_z=-0.70)
                time.sleep(self.duration)
                
        self.turn_action_active = False  # 清除转向动作标志

    def go_straight(self):
        '''直行 go straight'''
        self.turn_action_active = False
        self.get_logger().info('go straight')
        self.__set_current_speed(linear_x=self.drive_speed, angular_z=0.0)

    def stop(self):
        '''停止 stop'''
        self.turn_action_active = True  # 设置动作标志，暂停车道线控制
        self.__set_current_speed(linear_x=0.0, angular_z=0.0)
        time.sleep(3) 
        self.turn_action_active = False  # 清除动作标志，恢复车道线控制
        self.__set_current_speed(linear_x=self.drive_speed, angular_z=0.0)
        self.get_logger().info('Stop action completed') 

    def red_stop(self):
        '''停止 stop'''
        if self.enable_route_nav:
            self.cancel_nav_pub.publish(Bool(data=True))
        else:
            self.get_logger().info('red_stop')
            self.turn_action_active = True  # 设置动作标志，暂停车道线控制
            self.__set_current_speed(linear_x=0.0, angular_z=0.0)
            time.sleep(3) 

    def greenlight(self):
        '''绿灯greenlight'''
        self.get_logger().info('greenlight')
        if self.enable_route_nav and self.recentest_pose is not None:
            self.road_net_nav_pub.publish(self.recentest_pose)

        else:
            self.turn_action_active = False
            self.__set_current_speed(linear_x=self.drive_speed, angular_z=0.0)
            
    def school(self):
        '''学校'''
        self.get_logger().info('school')
        self.car_horn()
        self.slow_down()
        
        time.sleep(3)


    def car_horn(self):
        '''喇叭'''
        self.get_logger().info('car horn')
        self.play_audio(self.honk_audio_path)

    def slow_down(self):
        '''减速 slow down'''
        self.get_logger().info('slow down')
        if self.enable_route_nav != True:
            self.drive_speed = 0.1
            time.sleep(3.0)
            self.drive_speed = 0.15
        else:
            self.current_speed.linear.x=0.05
            self.current_speed.angular.z=0.0
            self.cmd_vel_pub.publish(self.current_speed)#D挡,正常行驶

    def parking_A(self):
        ''''停车场A、B'''
        self.get_logger().info('parking A')
        time.sleep(5.0)
        self.turn_action_active = True
        self.__set_current_speed(linear_x=-self.drive_speed, angular_z=0.8)
        time.sleep(3.6)
        self.__set_current_speed(linear_x=-self.drive_speed, angular_z=-0.8)
        time.sleep(2.7)
        self.__set_current_speed(linear_x=self.drive_speed, angular_z=0.0)
        time.sleep(2.2)
        self.__set_current_speed(linear_x=0.0, angular_z=0.0)

    def parking_B(self):
        ''''停车场A、B'''
        self.get_logger().info('parking A')
        time.sleep(3.5)
        self.turn_action_active = True
        self.__set_current_speed(linear_x=0.0, angular_z=0.0 )
        time.sleep(1.0)
        self.__set_current_speed(linear_y=-0.3)
        time.sleep(1.7)
        self.__set_current_speed(linear_x=0.0, angular_z=0.0 )

    def out_parking(self):

        '''车辆出库'''
        self.__set_current_speed(linear_y=0.3)
        time.sleep(1.2)
        self.turn_action_active = False

    def __set_current_speed(self,linear_x:float=0.0,linear_y:float=0.0,angular_z:float=0.0)->None:
        '''设定当前车辆速度'''
        self.current_speed.linear.x=linear_x
        self.current_speed.linear.y=linear_y
        self.current_speed.angular.z=angular_z
        if self.START_AutoDrive:
            self.cmd_vel_pub.publish(self.current_speed)#D挡,正常行驶

    def _get_distance(self,ymax):
        '''获取yolo检测框到图像下边沿的距离'''
        return self.image_size[1]- ymax

    def __enable_sign(self,number):
        '''使能指定标志生效'''
        self.sign_enable_list[number]=True

    def __disable_sign(self,number):
        '''指定标志失效'''
        self.sign_enable_list[number]=False
        
    def alarm(self,mode):
        '''灯光和声音报警 / Alarm action '''
        self.get_logger().info(f'alarm,{mode}')

        if mode==1:
            self.play_audio(self.alarm_audio_path)
        else:
            try:
                if pygame.mixer.get_init() and pygame.mixer.music.get_busy():
                    pygame.mixer.music.stop()
                    pygame.mixer.quit()
            except pygame.error:
                pass

    def play_audio(self,file_path: str) -> None:
        pygame.mixer.init()
        pygame.mixer.music.load(file_path)
        pygame.mixer.music.play()

def main(args=None):
    rclpy.init(args=args)
    node = AutoDrive()
    executor = MultiThreadedExecutor(num_threads=5)
    executor.add_node(node)
    executor.spin()
    node.destroy_node()
    executor.shutdown()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
