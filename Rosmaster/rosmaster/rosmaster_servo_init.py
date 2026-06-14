#!/usr/bin/env python3
# coding=utf-8

from Rosmaster_Lib import Rosmaster
import os
bot = Rosmaster()
bot.set_pwm_servo(2, int(os.environ.get("INIT_SERVO_S1")))
bot.set_pwm_servo(3, int(os.environ.get("INIT_SERVO_S2")))
del bot
