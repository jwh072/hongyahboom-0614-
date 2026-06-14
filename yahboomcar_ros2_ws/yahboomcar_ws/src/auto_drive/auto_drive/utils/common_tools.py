import pygame
import time
import os
def play_audio(file_path: str) -> None:
    pygame.mixer.init()
    pygame.mixer.music.load(file_path)
    pygame.mixer.music.play()


def get_rgb_topic()->str:
    '''获取M3车机RGB图像话题'''
    CAMERA_TYPE = os.environ['CAMERA_TYPE']#获取相机类型Get camera type
    if CAMERA_TYPE == 'nuwa':
        rgb_topic='/ascamera_hp60c/camera_publisher/rgb0/image'
    elif CAMERA_TYPE == 'usb':
        rgb_topic='/usb_cam/image_raw'

    return rgb_topic


class PID_CONTROLLER:
    """
    PID控制器类
    """
    def __init__(self, kp:float, ki:float, kd:float,max_integral:float=1000.0):
        #初始化PID参数
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.max_integral = max_integral
        self.previous_error = 0.0
        self.integral = 0.0
        self.last_time = time.time()
    def pid_control(self, error):
        """
        PID计算输出
        """
        current_time = time.time()
        delta_time = current_time - self.last_time
        
        if delta_time <= 0:
            delta_time = 1e-6  # 避免除零
        
        # 比例项
        proportional = self.kp * error
        
        # 积分项
        self.integral += error * delta_time
        self.integral = min(self.integral, self.max_integral)#积分限幅
        integral_term = self.ki * self.integral
        
        # 微分项
        derivative = (error - self.previous_error) / delta_time
        derivative_term = self.kd * derivative
        
        # PID输出
        out = proportional + integral_term + derivative_term
        
        # 更新状态
        self.previous_error = error
        self.last_time = current_time
        return out
    
    def reset(self):
        """
        重置PID控制器
        """
        self.previous_error = 0.0
        self.integral = 0.0

    def set_param(self, kp=None, ki=None, kd=None,integral_limit=None):
        """
        设置PID参数
        """
        if kp is not None:
            self.kp = kp
        if ki is not None:
            self.ki = ki
        if kd is not None:
            self.kd = kd
        if integral_limit is not None:
            self.max_integral = integral_limit
