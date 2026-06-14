## 转换pt模型为指定格式:
cd ./tools
python3 conver_model.py --format engine --MODEL_PATH /home/jetson/yahboomM3_ws/xxxx.pt

--format 需要导出的模型格式
--MODEL_PATH 原始pt模型路径



## 运行程序
ros2 launch auto_drive auto_drive.launch.py

## 测试车道线检测模型
python3 test_model.py  --MODEL_PATH /home/jetson/yahboomM3_ws/yolo_train/lane_model_v5.engine --device cuda:0 --source ./example_1.jpg

## 测试路标牌识别模型
python3 test_model.py  --MODEL_PATH /home/jetson/yahboomM3_ws/yolo_train/sign_model.engine --device cuda:0 --source ./example_2.jpg