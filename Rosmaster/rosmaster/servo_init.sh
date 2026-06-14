#! /bin/bash

###############################################################################
# 1.add Additional startup programs
# start_rosmaster_app
# bash /home/jetson/Rosmaster/rosmaster/start_app.sh
# start app program
# 
# 2.add Additional startup programs
# Resolution
# xrandr --fb 1024x600
# set Resolution when no screen
###############################################################################


sleep 3
source /home/jetson/Rosmaster/rosmaster/servo_init.bash
gnome-terminal -- bash -c "python3 /home/jetson/Rosmaster/rosmaster/rosmaster_servo_init.py"
/usr/bin/pactl set-default-sink alsa_output.usb-C-Media_Electronics_Inc._USB_Audio_Device-00.analog-stereo
/usr/bin/pactl set-default-source alsa_input.usb-C-Media_Electronics_Inc._USB_Audio_Device-00.mono-fallback
wait
exit 0
