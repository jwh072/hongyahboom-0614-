
from multi_brains.utils.tts import PiperTTS
import os
output_path = os.path.join(os.path.expanduser('~'),"yahboomM3_ws","user_ws","cache", "test_output.wav") 

tts = PiperTTS(language="zh")  # 初始化中文语音合成器
tts.init_tts_engine()
tts.synthesize("你好,世界", output_path)
