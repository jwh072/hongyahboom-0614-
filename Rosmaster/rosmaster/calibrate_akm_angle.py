#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import tkinter as tk
from tkinter import ttk, messagebox
from Rosmaster_Lib import Rosmaster

class A1_Steering_Calibrator_GUI:
    def __init__(self, master, com_port="/dev/myserial", car_type=9, servo_id=1):
        self.master = master
        self.ros = Rosmaster(car_type=car_type, com=com_port, debug=False)
        self.ros.set_car_type(9)
        self.ros.create_receive_threading()
        self.servo_id = servo_id
        time.sleep(0.5)
        
        # 设置主窗口
        self.master.title("A1小车前轮角度校准程序 / A1 Car Steering Calibration")
        self.master.geometry("700x450")
        
        # 当前角度
        self.current_angle = 90
        self.default_angle = self.get_current_default_angle()
        
        # 创建界面
        self.create_widgets()
        
        # 初始化时设置舵机到默认角度
        self.set_servo_to_angle(self.default_angle)
        self.angle_slider.set(self.default_angle)
        self.angle_entry_var.set(str(self.default_angle))
        
        # 关闭窗口时清理资源
        self.master.protocol("WM_DELETE_WINDOW", self.on_closing)
    
    def get_current_default_angle(self):
        try:
            angle = self.ros.get_akm_default_angle()
            return angle
        except Exception as e:
            print(f"获取当前默认角度失败: {e}")
            return 90
    
    def read_default_angle(self):
        """读取并显示当前默认角度"""
        try:
            angle = self.ros.get_akm_default_angle()
            self.update_status(f"读取默认角度: {angle}° / Default angle read: {angle}°")
            return angle
        except Exception as e:
            self.update_status(f"读取默认角度失败: {e} / Failed to read default angle: {e}", error=True)
            return None
    
    def set_servo_to_angle(self, angle):
        try:
            if angle > 180: angle = 180
            if angle < 0: angle = 0
            
            self.ros.set_pwm_servo(self.servo_id, angle)
            self.current_angle = angle
            self.update_status(f"舵机已移动到 {angle}° / Servo moved to {angle}°")
        except Exception as e:
            self.update_status(f"设置舵机角度失败: {e} / Failed to set angle: {e}", error=True)
    
    def on_slider_change(self, event=None):
        """滑块变化时的回调函数"""
        angle = int(self.angle_slider.get())
        self.angle_entry_var.set(str(angle))
        self.set_servo_to_angle(angle)
    
    def on_entry_change(self, event=None):
        """输入框变化时的回调函数"""
        try:
            angle_str = self.angle_entry_var.get()
            if angle_str:  # 确保输入框不为空
                angle = int(angle_str)
                if 0 <= angle <= 180:
                    self.angle_slider.set(angle)
                    self.set_servo_to_angle(angle)
                else:
                    messagebox.showwarning("警告", "角度必须在0-180之间 / Angle must be between 0-180")
        except ValueError:
            messagebox.showwarning("警告", "请输入有效数字 / Please enter a valid number")
    
    def save_settings(self, permanent=False):
        angle = int(self.angle_slider.get())
        try:
            self.ros.set_akm_default_angle(angle, forever=permanent)
            msg = "设置已永久保存" if permanent else "设置已临时保存"
            self.update_status(f"{msg} ({angle}°) / Settings {'permanently' if permanent else 'temporarily'} saved ({angle}°)")
            messagebox.showinfo("成功", f"{msg} ({angle}°)")
        except Exception as e:
            self.update_status(f"保存失败: {e} / Save failed: {e}", error=True)
            messagebox.showerror("错误", f"保存失败: {e}")
    
    def update_status(self, message, error=False):
        self.status_text.config(state=tk.NORMAL)
        self.status_text.insert(tk.END, message + "\n")
        self.status_text.config(state=tk.DISABLED)
        self.status_text.see(tk.END)
        
        if error:
            self.status_text.tag_add("error", "end-2l linestart", "end-2l lineend")
            self.status_text.tag_config("error", foreground="red")
    
    def create_widgets(self):
        # 主框架
        main_frame = ttk.Frame(self.master, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 舵机ID显示
        id_label = ttk.Label(
            main_frame,
            text=f"舵机ID: {self.servo_id} / Servo ID: {self.servo_id}"
        )
        id_label.pack()
        
        # 角度调节区域
        angle_frame = ttk.LabelFrame(main_frame, text="角度调节 / Angle Adjustment", padding="10")
        angle_frame.pack(fill=tk.X, pady=5)
        
        # 角度输入框
        entry_frame = ttk.Frame(angle_frame)
        entry_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(entry_frame, text="角度 (0-180):").pack(side=tk.LEFT)
        
        self.angle_entry_var = tk.StringVar()
        angle_entry = ttk.Entry(
            entry_frame,
            textvariable=self.angle_entry_var,
            width=10,
            justify='center'
        )
        angle_entry.pack(side=tk.LEFT, padx=5)
        angle_entry.bind('<Return>', self.on_entry_change)  # 绑定回车键
        angle_entry.bind('<FocusOut>', self.on_entry_change)  # 绑定失去焦点事件
        
        ttk.Label(entry_frame, text="°").pack(side=tk.LEFT)
        
        # 角度滑块
        self.angle_slider = ttk.Scale(
            angle_frame,
            from_=0,
            to=180,
            orient=tk.HORIZONTAL,
            command=self.on_slider_change
        )
        self.angle_slider.pack(fill=tk.X, pady=5)
        
        # 当前角度显示
        self.angle_value = tk.StringVar(value="90°")
        angle_display = ttk.Label(
            angle_frame, 
            textvariable=self.angle_value, 
            font=('Helvetica', 14)
        )
        angle_display.pack()
        
        # 按钮框架
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        # 新增：读取默认角度按钮
        read_default_btn = ttk.Button(
            button_frame,
            text="读取默认角度 / Read Default Angle",
            command=self.read_default_angle
        )
        read_default_btn.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        # 保存按钮
        save_temp_btn = ttk.Button(
            button_frame,
            text="临时保存 / Save Temporarily",
            command=lambda: self.save_settings(False)
        )
        save_temp_btn.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        save_perm_btn = ttk.Button(
            button_frame,
            text="永久保存 / Save Permanently",
            command=lambda: self.save_settings(True)
        )
        save_perm_btn.pack(side=tk.LEFT, padx=5, fill=tk.X, expand=True)
        
        # 状态显示
        status_frame = ttk.LabelFrame(main_frame, text="状态 / Status", padding="10")
        status_frame.pack(fill=tk.BOTH, expand=True)
        
        self.status_text = tk.Text(
            status_frame,
            height=6,
            wrap=tk.WORD,
            state=tk.DISABLED
        )
        self.status_text.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(status_frame, orient=tk.VERTICAL, command=self.status_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.status_text.config(yscrollcommand=scrollbar.set)
        
        # 初始化状态
        self.update_status(f"当前默认角度: {self.default_angle}° / Current default angle: {self.default_angle}°")
        self.update_status("程序已启动 / Program started")
    
    def on_closing(self):
        try:
            del self.ros
        except:
            pass
        self.master.destroy()

if __name__ == "__main__":
    root = tk.Tk()
    app = A1_Steering_Calibrator_GUI(root)
    root.mainloop()