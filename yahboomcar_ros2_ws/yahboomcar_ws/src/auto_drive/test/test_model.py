from ultralytics import YOLO
import argparse
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--MODEL_PATH',default='/home/jetson/yahboomM3_ws/yolo_train/lane_model_v5.engine' ,help='模型文件路径', type=str)
    parser.add_argument('--half',default=True ,help='fp16精度FP16 precision', type=str)
    parser.add_argument('--device',default="cuda:0" ,help='推理设备Reasoning device', type=str)
    parser.add_argument('--source',default="./example_1.jpg" ,help='测试图片Test images', type=str)
    return parser.parse_args()

if __name__ == "__main__":
    args = get_args()
    yolo_model = YOLO(args.MODEL_PATH,task="detect")
    results = yolo_model(args.source,device=args.device,half=args.half) 
    for result in results:
        boxes = result.boxes  
        result.show()  