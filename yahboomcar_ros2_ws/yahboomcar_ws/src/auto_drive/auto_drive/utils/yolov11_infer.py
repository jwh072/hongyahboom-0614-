import cv2
import queue
from abc import ABC, abstractmethod
from ultralytics import YOLO
import yaml
import numpy as np
import math

class YOLO_MODEL(ABC):
    '''模型基类Model base class'''
    def __init__(self):
        self.yolo_model=None
    @abstractmethod
    def get_infer_result(self,source):
        """返回模型识别结果Return the model recognition result"""
        pass
    @abstractmethod
    def init_yolo_engine(self):
        """加载模型Load model"""
        pass


class Sign_Detect(YOLO_MODEL):
    """道路标志检测Road sign inspection"""
    def __init__(self,config_file_path):
        with open(config_file_path, "r") as file:
            full_config = yaml.safe_load(file)
            self.config_param = full_config.get("sign_detection", {})

    def init_yolo_engine(self):
        self.image_queue = queue.Queue(maxsize=10)
        #获取推理参数Obtain the reasoning parameters
        self.conf=self.config_param.get("conf",0.25)
        self.iou=self.config_param.get("iou",0.75)
        self.rect=self.config_param.get("rect",True)
        self.half=self.config_param.get("half",True)
        self.batch=self.config_param.get("batch",1)
        self.max_det=self.config_param.get("max_det")
        self.augment=self.config_param.get("augment",False)
        self.verbose=self.config_param.get("verbose",True)
        self.classes=self.config_param.get("classes",None)
        self.device=self.config_param.get("device", "cuda:0")

        try:
            self.yolo_model = YOLO(self.config_param.get("model_path"),task="detect")
        except:
            return False
        return True

    def put_image(self,image):
        '''添加图像到处理队列Add images to the processing queue'''
        try:
            self.image_queue.put_nowait(image) 
        except queue.Full:
            return
        
    def clear_queue(self):
        '''清空队列Clear the queue'''
        while not self.image_queue.empty():
            self.image_queue.get()

    def get_infer_result(self,source,stream:bool=True):
        '''获取单帧图像的推理结果Obtain the reasoning result of a single frame image'''
        result = self.yolo_model(source,
                                 stream=stream,
                                 conf=self.conf,
                                 iou=self.iou,
                                 rect=self.rect,
                                 half=self.half,
                                 device=self.device,
                                 batch=self.batch,
                                 max_det=self.max_det,
                                 augment=self.augment,
                                 verbose=self.verbose,
                                 classes=self.classes
                                 )
        return result


class Lane_Detect(YOLO_MODEL):
    """车道线检测模型Lane line detection model"""
    def __init__(self,config_file_path:str,
                 midline_file_path:str):
        with open(config_file_path, "r") as file:
            full_config = yaml.safe_load(file)
            self.config_param = full_config.get("line_detection", {})
        with open(midline_file_path, "r") as file:
            self.point_config = yaml.safe_load(file)

    def init_yolo_engine(self):
        self.image_queue = queue.Queue(maxsize=10)
        #获取推理参数Obtain the reasoning parameters
        self.conf=self.config_param.get("conf",0.5)
        self.iou=self.config_param.get("iou",0.65)
        self.rect=self.config_param.get("rect",True)
        self.half=self.config_param.get("half",True)
        self.batch=self.config_param.get("batch",1)
        self.max_det=self.config_param.get("max_det")
        self.augment=self.config_param.get("augment",False)
        self.verbose=self.config_param.get("verbose",True)
        self.classes=self.config_param.get("classes",[0])
        self.device=self.config_param.get("device", "cuda:0")

        #车身中轴线The central axis of the vehicle body
        self.start_point = (
            self.point_config["midline_points"]["start_point"]["x"],
            self.point_config["midline_points"]["start_point"]["y"]
        )
        self.end_point  = (
            self.point_config["midline_points"]["end_point"]["x"],
            self.point_config["midline_points"]["end_point"]["y"]
        )
        self.midline_length =self.point_config["midline_length"]
        self.__standardized_midline_points()

        #左车道线Left lane line
        self.left_lane_start_point= (
            self.point_config["leftline_points"]["start_point"]["x"],
            self.point_config["leftline_points"]["start_point"]["y"]
        )

        self.left_lane_end_point=(
            self.point_config["leftline_points"]["end_point"]["x"],
            self.point_config["leftline_points"]["end_point"]["y"]
        )

        #右车道线Right lane line
        self.right_lane_start_point=(
            self.point_config["rightline_points"]["start_point"]["x"],
            self.point_config["rightline_points"]["start_point"]["y"]
        )
        self.right_lane_end_point=(
            self.point_config["rightline_points"]["end_point"]["x"],
            self.point_config["rightline_points"]["end_point"]["y"]
        )

        # ---  计算两条线方程 (y = kx + b) ---Calculate the equation of two lines
        k1, b1 = self._line_params(self.left_lane_start_point, self.left_lane_end_point)
        k2, b2 = self._line_params(self.right_lane_start_point, self.right_lane_end_point)
        self.assert_x_center = int((b2 - b1) / (k1 - k2))
        self.assert_y_center = int(k1 * self.assert_x_center + b1)

        # 求标定的左右车道线的中心点Find the center points of the left and right lane lines for calibration
        left_center_x = int((self.left_lane_start_point[0] + self.left_lane_end_point[0]) / 2)
        left_center_y = int((self.left_lane_start_point[1] + self.left_lane_end_point[1]) / 2)
        self.left_lane_center_point = [left_center_x, left_center_y]

        right_center_x = int((self.right_lane_start_point[0] + self.right_lane_end_point[0]) / 2)
        right_center_y = int((self.right_lane_start_point[1] + self.right_lane_end_point[1]) / 2)
        self.right_lane_center_point = [right_center_x, right_center_y]


        self.prev_center=None
        self.smooth_factor=0.5
        #左右车道线斜率The slope of the left and right lane lines
        self.k_right=0.0
        self.k_left=0.0

        try:
            self.yolo_model = YOLO(self.config_param.get("model_path"),task="detect")
        except:
            return False
        return True

    def __standardized_midline_points(self):
        '''按指定长度标准化中轴线Standardize the central axis according to the specified length'''

        # 计算方向向量Calculate the direction vector
        direction_x = self.end_point [0] - self.start_point[0]
        direction_y = self.end_point [1] - self.start_point[1]
        # 计算向量长度Calculate the length of the vector
        length = np.sqrt(direction_x**2 + direction_y**2)
        # 标准化方向向量并乘以固定长度Standardize the direction vector and multiply it by a fixed length
        if self.midline_length > 0:
            direction_x = direction_x / length * self.midline_length 
            direction_y = direction_y / length * self.midline_length 

        self.end_point = (
            int(self.start_point[0] + direction_x),
            int(self.start_point[1] + direction_y)
        )
        print(f"standardized_midline_points start_point:{self.start_point} end_point:{self.end_point},midline_length:{self.midline_length}")



    def update_midline_length(self,new_length):
        '''更新中轴线长度Update the length of the central axis'''
        self.midline_length=new_length
        self.__standardized_midline_points()

    def put_image(self,image):
        '''添加图像到处理队列Add images to the processing queue'''
        self.image_queue.put(image)

    def clear_queue(self):
        '''清空队列Clear the queue'''
        while not self.image_queue.empty():
            self.image_queue.get()

    def get_infer_result(self,source,stream:bool=True):
        '''获取单帧图像的推理结果Obtain the reasoning result of a single frame image'''
        result = self.yolo_model(source,stream=stream,conf=self.conf,iou=self.iou,rect=self.rect,half=self.half,
                                 device=self.device,batch=self.batch,max_det=self.max_det,augment=self.augment,
                                 verbose=self.verbose,classes=self.classes)
        return result

    def draw_midline(self,image):
        '''绘制车身视角中轴线Draw the central axis of the vehicle body's perspective'''
        cv2.line(image, self.start_point, self.end_point, (255, 0, 0), 3)                         # 车身中轴线The central axis of the vehicle body
        cv2.line(image, self.left_lane_start_point, self.left_lane_end_point, (100, 0, 0), 3)     # 左车道线Left lane line
        cv2.line(image, self.right_lane_start_point, self.right_lane_end_point, (100, 0, 0), 3)   # 右车道线Right lane line
        cv2.circle(image, (self.assert_x_center, self.assert_y_center), 6, (0, 0, 255), -1)       #左右车道参考线交点The intersection point of the reference lines for the left and right lanes


    def __draw_dotted_line(self, image, start_point, end_point, color=(255, 0, 0), thickness=3, dot_spacing=20):
        """绘制由点组成的虚线段Draw dotted line segments composed of points"""

        # 计算两点间距离和方向Calculate the distance and direction between two points
        dx = end_point[0] - start_point[0]
        dy = end_point[1] - start_point[1]
        distance = np.sqrt(dx**2 + dy**2)

        num_dots = int(distance / dot_spacing)
        points = []
        for i in range(num_dots + 1):
            t = i / num_dots if num_dots > 0 else 0
            x = int(start_point[0] + t * dx)
            y = int(start_point[1] + t * dy)
            points.append((x, y))
        for point in points:
            cv2.circle(image, point, thickness, color, -1)
        return image
    def draw_left_line(self,image,left_box):
        '''绘制左车道线并更新左车道线斜率Draw the left lane line and update the slope of the left lane line'''
        x1l, y1l, x2l, y2l = map(int, left_box)
        # 左车道线: 左下角 -> 右上角Left lane line: lower left corner -> upper right corner
        left_p1 = (x1l, y2l)
        left_p2 = (x2l, y1l)
        self.k_left, b1 = self._line_params(left_p1, left_p2)
        self.__draw_dotted_line(image, left_p1, left_p2, color=(255, 0, 0), thickness=3)
        return self.k_left
    def draw_right_line(self,image,right_box):
        '''绘制右车道线并更新右车道线斜率Draw the right lane line and update the slope of the right lane line'''
        x1r, y1r, x2r, y2r = map(int, right_box)
        # 右车道线: 左上角 -> 右下角Right lane line: upper left corner -> lower right corner
        right_p1 = (x1r, y1r)
        right_p2 = (x2r, y2r)
        self.k_right, b2 = self._line_params(right_p1, right_p2)
        self.__draw_dotted_line(image, right_p1, right_p2, color=(0, 255, 0), thickness=3)
        return self.k_right

    def draw_center_point(self,image,left_box,right_box,debug=True):
        '''绘制车道中心点,和车体视角中轴线起点连线Draw the center point of the lane and connect it with the starting point of the central axis of the vehicle's perspective'''
        x1l, y1l, x2l, y2l = map(int, left_box)
        x1r, y1r, x2r, y2r = map(int, right_box)
        left_p1 = (x1l, y2l)
        left_p2 = (x2l, y1l)
        right_p1 = (x1r, y1r)
        right_p2 = (x2r, y2r)

        k1, b1 = self._line_params(left_p1, left_p2)
        k2, b2 = self._line_params(right_p1, right_p2)

        # 求交点Calculate the intersection point 
        if abs(k1 - k2) < 1e-6:
            x_center, y_center = image.shape[1] // 2, image.shape[0] // 2
        else:
            x_center = int((b2 - b1) / (k1 - k2))
            y_center = int(k1 * x_center + b1)
            x_center_smooth, y_center_smooth=self.center_point_filter(x_center,y_center)
            if debug: cv2.line(image, (x_center_smooth,y_center_smooth), self.start_point, (100, 0, 0), 3)     #道路估计中心点和车身视角中轴线起点连线The line connecting the center point of the road estimation and the starting point of the central axis of the vehicle's viewing Angle

        if debug:
            cv2.circle(image, (x_center_smooth, y_center_smooth), 6, (0, 0, 255), -1)
            cv2.putText(image, f"center ({x_center_smooth},{y_center_smooth})",
                        (x_center_smooth + 10, y_center_smooth - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        return image,x_center_smooth, y_center_smooth

    def center_point_filter(self, x_center, y_center):
        """中心点平滑滤波Center point smoothing filtering"""
        if self.prev_center is None:
            self.prev_center = [x_center, y_center]
            return x_center, y_center

        # 计算与上一帧的偏差Calculate the deviation from the previous frame
        dx = abs(x_center - self.prev_center[0])
        dy = abs(y_center - self.prev_center[1])
        dist = (dx ** 2 + dy ** 2) ** 0.5  # 欧氏距离

        threshold = 70.0  # 如果跳动大于 50 像素则视为异常，忽略本帧If the jump is greater than 50 pixels, it is regarded as abnormal and the current frame is ignored

        if dist > threshold:# 异常值 -> 忽略当前帧，使用上一帧中心点Outlier -> Ignore the current frame and use the center point of the previous frame
            x_center_smooth, y_center_smooth = self.prev_center
        else:
            # self.prev_center[0] = self.prev_center[0] * self.smooth_factor + x_center * (1 - self.smooth_factor)
            # self.prev_center[1] = self.prev_center[1] * self.smooth_factor + y_center * (1 - self.smooth_factor)
            self.prev_center[0] = x_center
            self.prev_center[1] = y_center
            x_center_smooth, y_center_smooth = self.prev_center

        return int(x_center_smooth), int(y_center_smooth)

    def cal_error_angular(self,x_center, y_center):
        """
        计算车身中轴线与车道预估中心点到车身中轴线起点连线之间的夹角
        Args:
            x_center: 车道预估中心点x坐标
            y_center: 车道预估中心点y坐标

        Returns:
            angle: 偏差角度（单位：度）

        Calculates the angle between the vehicle's centerline and the line connecting the estimated lane center and the vehicle's centerline starting point.
        Args:
        x_center: The x-coordinate of the estimated lane center.
        y_center: The y-coordinate of the estimated lane center.

        Returns:
        angle: The deviation angle (in degrees)
        """
        # 车身中轴线向量 (从起点指向终点)The vector of the vehicle's central axis (from the starting point to the end point)
        vehicle_vector_x = self.end_point[0] - self.start_point[0]
        vehicle_vector_y = self.end_point[1] - self.start_point[1]
        
        # 车道中心点到车身中轴线起点的向量The vector from the center point of the lane to the starting point of the vehicle's central axis
        center_vector_x = x_center - self.start_point[0]
        center_vector_y = y_center - self.start_point[1]
        
        # 计算两个向量的点积Calculate the dot product of two vectors
        dot_product = vehicle_vector_x * center_vector_x + vehicle_vector_y * center_vector_y
        
        # 计算两个向量的模长Calculate the magnitude of two vectors
        vehicle_vector_magnitude = np.sqrt(vehicle_vector_x**2 + vehicle_vector_y**2)
        center_vector_magnitude = np.sqrt(center_vector_x**2 + center_vector_y**2)
        
        if vehicle_vector_magnitude == 0 or center_vector_magnitude == 0:
            return 0.0
        cos_angle = dot_product / (vehicle_vector_magnitude * center_vector_magnitude)
        
        # 限制cos值在[-1, 1]范围内The cosine value is restricted to the range [-1, 1].
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle_rad = np.arccos(cos_angle)
        angle_deg = np.degrees(angle_rad)
        
        # 判断方向：使用向量叉积判断旋转方向Determining direction: Use the cross product of vectors to determine the direction of rotation.
        # 叉积为正表示从车身中轴线向量到中心点向量需要逆时针旋转A positive cross product indicates that the vector from the vehicle's centerline to the center point needs to be rotated counterclockwise.
        cross_product = vehicle_vector_x * center_vector_y - vehicle_vector_y * center_vector_x
        
        # 根据叉积符号调整角度符号Adjust the angle sign according to the cross product sign.
        if cross_product < 0:
            angle_deg = -angle_deg
            angle_rad= -angle_rad
        return angle_deg,angle_rad
    
    def IF_lane_intersection(self, left_box):
        """
        判断左车道线是否和车身中轴线相交并返回交点Determine whether the left lane line intersects the vehicle's central axis and return to the intersection point
        """
        x1l, y1l, x2l, y2l = map(int, left_box)

        left_p1 = (x1l, y2l)
        left_p2 = (x2l, y1l)
        x1, y1 = self.start_point
        x2, y2 = self.end_point
        x3, y3 = left_p1
        x4, y4 = left_p2

        denom = (x1 - x2)*(y3 - y4) - (y1 - y2)*(x3 - x4)
        if denom == 0:
            return None  

        t = ((x1 - x3)*(y3 - y4) - (y1 - y3)*(x3 - x4)) / denom
        u = ((x1 - x3)*(y1 - y2) - (y1 - y3)*(x1 - x2)) / denom

        if 0 <= t <= 1 and 0 <= u <= 1:
            inter_x = x1 + t * (x2 - x1)
            inter_y = y1 + t * (y2 - y1)
            return (inter_x, inter_y)
        else:
            return None

    def cal_point_to_lane_line_distance(self, left_box, right_box):
        '''
        计算车身在车道中左右偏差Calculate the left and right deviations of the vehicle body in the lane
        '''
        x1l, y1l, x2l, y2l = map(int, left_box)
        x1r, y1r, x2r, y2r = map(int, right_box)
        
        left_p1 = (x1l, y2l)
        left_p2 = (x2l, y1l)
        
        right_p1 = (x1r, y1r)
        right_p2 = (x2r, y2r)
        
        left_point = np.array(self.left_lane_center_point)
        right_point = np.array(self.right_lane_center_point)
        
        left_distance = self._point_to_infinite_line_distance_with_direction(left_point, left_p1, left_p2)
        right_distance = self._point_to_infinite_line_distance_with_direction(right_point, right_p1, right_p2)
        avg_offset = (left_distance - right_distance) / 2
        return avg_offset
    
    @staticmethod
    def _line_params(p1, p2):
        '''获取线斜率和截距Obtain the slope and intercept of the line'''
        x1, y1 = p1
        x2, y2 = p2
        k = (y2 - y1) / (x2 - x1 + 1e-6)
        b = y1 - k * x1
        return k, b

    @staticmethod
    def _point_to_infinite_line_distance_with_direction(point, line_p1, line_p2):
        '''
        计算点到无限直线的距离（带方向）Calculate the distance from a point to an infinite straight line (with direction)
        '''
        point = np.array(point, dtype=float)
        line_p1 = np.array(line_p1, dtype=float)
        line_p2 = np.array(line_p2, dtype=float)
        
        # 直线的方向向量The direction vector of a straight line
        line_vec = line_p2 - line_p1
        
        # 从直线上一点到目标点的向量The vector from a point on a straight line to the target point
        point_vec = point - line_p1
        
        # 计算直线的单位方向向量Calculate the unit direction vector of the straight line
        line_length = np.linalg.norm(line_vec)
        if line_length == 0:
            return np.linalg.norm(point - line_p1)
        
        unit_line_vec = line_vec / line_length
        
        # 使用叉积计算点到直线的距离: |a × b| = |a| * |b| * sin(θ)Calculate the distance from a point to a straight line using the cross product
        cross_product = np.cross(point_vec, unit_line_vec)
        distance = abs(cross_product)
        
        # 如果叉积为正，点在直线左侧；为负，则在右侧If the cross product is positive, the point is on the left side of the straight line. If it is negative, it is on the right side
        if cross_product < 0:
            distance = -distance  
        
        return distance



    def classify_lane_direction(self, frame, box, debug=False):
        """
        霍夫检测判断车道线方向Hough detection determines the direction of lane lines
        """

        xmin, ymin, xmax, ymax = map(int, box)

        roi = frame[ymin:ymax, xmin:xmax]
        if roi.size == 0:
            return None

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180,
            threshold=30,
            minLineLength=20,
            maxLineGap=10
        )

        if lines is None:
            return None

        #Filter out horizontal and vertical lines
        filtered = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx = x2 - x1
            dy = y2 - y1

            if dx == 0:
                continue

            slope = dy / dx

            if abs(slope) < 0.03:   # 太水平Too level
                continue
            if abs(slope) > 10:    # 太垂直Too vertical
                continue

            filtered.append(line)

        if len(filtered) == 0:
            return None

        longest = max(
            filtered,
            key=lambda l: math.hypot(l[0][2]-l[0][0], l[0][3]-l[0][1])
        )

        x1, y1, x2, y2 = longest[0]

        if debug:
            px1, py1 = xmin + x1, ymin + y1
            px2, py2 = xmin + x2, ymin + y2
            cv2.line(frame, (px1, py1), (px2, py2), (0,255,0), 2)

        dx = x2 - x1
        dy = y2 - y1
        slope = dy / dx
        if slope < 0:
            return "left"
        else:
            return "right"
