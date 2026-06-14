from ultralytics import YOLO
import argparse
import argparse
def get_args():
    '''
    --format : Export the model weight file format
    --MODEL_PATH : The path of the original model weight file
    --data :Calibration dataset
    --device : Equipment number
    --int8 : Whether to use int8 quantization
    '''
    parser = argparse.ArgumentParser()
    parser.add_argument('--format', default='engine', help='导出模型权重文件格式', type=str)
    parser.add_argument('--MODEL_PATH',default='./lane_V6.pt' ,help='原始模型权重文件路径', type=str)
    parser.add_argument('--data', default='/home/jetson/yahboomM3_ws/yolo_train/dataset6/data.yaml', help='校准数据集', type=str)
    parser.add_argument('--device', default='0', help='设备编号', type=str)
    parser.add_argument('--int8', default=True, help='是否使用int8量化', type=bool)
    return parser.parse_args()

if __name__ == "__main__":
    args = get_args()

    # Load a pretrained model
    model = YOLO(args.MODEL_PATH)
    # Export the model
    if not args.int8:
        model.export(format=args.format,device=0)
    elif args.int8:
        model.export(format=args.format,device=0,int8=True,data=args.data)


