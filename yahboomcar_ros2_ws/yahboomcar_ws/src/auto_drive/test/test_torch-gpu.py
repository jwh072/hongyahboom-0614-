import torch # type: ignore #使用jetson 系统级torch,不使用uv环境
from colorama import Fore

if torch.cuda.is_available():
    print(Fore.GREEN+"GPU and torch is available !"+Fore.RESET)
    print(Fore.GREEN+"Number of available Gpus:"+Fore.RESET, torch.cuda.device_count())
    print(Fore.GREEN+"Current GPU number:"+Fore.RESET, torch.cuda.current_device())
    print(Fore.GREEN+"GPU name:"+Fore.RESET, torch.cuda.get_device_name(torch.cuda.current_device()))
else:
    print(Fore.RED+"No GPU available"+Fore.RESET)