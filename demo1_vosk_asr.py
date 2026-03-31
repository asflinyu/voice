#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demo 1: Vosk 语音识别
功能：使用vosk进行实时语音识别，适合声纹快速验证
优化：支持随机选择dataset文件夹中的音频文件进行识别
依赖：librosa + soundfile（无需ffmpeg）
"""

import os
import sys
import wave
import json
import random
from pathlib import Path

# 添加vosk-api到路径
sys.path.insert(0, str(Path(__file__).parent / "voice_study" / "vosk-api" / "python"))

try:
    from vosk import Model, KaldiRecognizer
except ImportError:
    print("请安装vosk: uv pip install vosk==0.3.45")
    sys.exit(1)


def get_random_audio_from_dataset(dataset_path="D:\\wawa\\clonevoice\\dataset"):
    """从dataset文件夹中随机选择一个音频文件"""
    dataset = Path(dataset_path)
    
    if not dataset.exists():
        print(f"数据集目录不存在: {dataset_path}")
        return None
    
    # 支持的音频格式
    audio_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg', '.aac', '.wma']
    
    # 递归查找所有音频文件
    audio_files = []
    for ext in audio_extensions:
        audio_files.extend(list(dataset.rglob(f"*{ext}")))
    
    if not audio_files:
        print(f"在 {dataset_path} 中未找到音频文件")
        return None
    
    # 随机选择一个文件
    selected_file = random.choice(audio_files)
    print(f"随机选择的文件: {selected_file.name}")
    print(f"完整路径: {selected_file}")
    print(f"找到 {len(audio_files)} 个音频文件")
    
    return str(selected_file)


def convert_to_wav(input_file, output_wav=None):
    """将音频文件转换为WAV格式（单声道16位PCM）使用librosa，无需ffmpeg"""
    input_path = Path(input_file)
    
    # 如果已经是WAV格式，直接返回
    if input_path.suffix.lower() == '.wav':
        return input_file
    
    # 生成输出文件名（放在临时目录）
    if output_wav is None:
        import tempfile
        temp_dir = tempfile.gettempdir()
        output_wav = Path(temp_dir) / f"{input_path.stem}_converted.wav"
    
    print(f"转换音频格式: {input_path.suffix} -> .wav")
    
    try:
        import librosa
        import soundfile as sf
        
        # 加载音频文件（自动处理各种格式）
        print(f"正在加载: {input_file}")
        audio, sr = librosa.load(input_file, sr=16000, mono=True)
        
        # 保存为WAV格式（16位PCM）
        sf.write(output_wav, audio, 16000, subtype='PCM_16')
        
        print(f"转换完成: {output_wav}")
        print(f"音频时长: {len(audio)/16000:.2f} 秒")
        return str(output_wav)
        
    except ImportError as e:
        print(f"缺少依赖: {e}")
        print("请安装: uv pip install librosa soundfile")
        return None
    except Exception as e:
        print(f"转换失败: {e}")
        print(f"文件路径: {input_file}")
        print(f"文件存在: {Path(input_file).exists()}")
        return None


def demo_wav_recognition(wav_file, use_gpu=False):
    """识别WAV文件"""
    if not Path(wav_file).exists():
        print(f"文件不存在: {wav_file}")
        return
    
    # 检查模型是否存在
    model_path = Path(__file__).parent / "model" / "vosk-model-small-cn-0.22"
    if not model_path.exists():
        print(f"模型不存在，请下载: https://alphacephei.com/vosk/models")
        print(f"并解压到: {model_path}")
        return
    
    # 加载模型
    print(f"\n加载模型: {model_path}")
    model = Model(str(model_path))
    
    # 打开音频文件
    wf = wave.open(wav_file, "rb")
    
    # 检查音频格式
    if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getcomptype() != "NONE":
        print("音频格式错误，需要单声道16位PCM WAV")
        wf.close()
        return
    
    # 创建识别器
    rec = KaldiRecognizer(model, wf.getframerate())
    rec.SetWords(True)
    
    print(f"\n正在识别: {wav_file}")
    print("-" * 60)
    
    # 获取音频时长
    duration = wf.getnframes() / wf.getframerate()
    print(f"音频时长: {duration:.2f} 秒")
    
    results = []
    frame_count = 0
    
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        frame_count += 1
        
        if rec.AcceptWaveform(data):
            result = json.loads(rec.Result())
            if result.get("text"):
                results.append(result["text"])
                print(f"[片段 {frame_count}] {result['text']}")
    
    # 最终结果
    final_result = json.loads(rec.FinalResult())
    if final_result.get("text"):
        results.append(final_result["text"])
        print(f"[最终] {final_result['text']}")
    
    print("-" * 60)
    full_text = ' '.join(results)
    print(f"\n完整识别结果:\n{full_text}")
    print(f"\n识别完成！共 {len(results)} 个片段")
    
    wf.close()
    return full_text


def demo_microphone():
    """使用麦克风实时识别"""
    try:
        import pyaudio
    except ImportError:
        print("请安装pyaudio: uv pip install pyaudio==0.2.13")
        return
    
    model_path = Path(__file__).parent / "model" / "vosk-model-small-cn-0.22"
    if not model_path.exists():
        print(f"模型不存在，请下载中文模型")
        return
    
    model = Model(str(model_path))
    rec = KaldiRecognizer(model, 16000)
    
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16,
                    channels=1,
                    rate=16000,
                    input=True,
                    frames_per_buffer=8000)
    stream.start_stream()
    
    print("请说话（按Ctrl+C停止）...")
    print("-" * 50)
    
    try:
        while True:
            data = stream.read(4000, exception_on_overflow=False)
            if rec.AcceptWaveform(data):
                result = json.loads(rec.Result())
                if result.get("text"):
                    print(f"识别: {result['text']}")
    except KeyboardInterrupt:
        print("\n停止识别")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Vosk语音识别Demo')
    parser.add_argument('--file', '-f', type=str, help='WAV文件路径')
    parser.add_argument('--mic', '-m', action='store_true', help='使用麦克风')
    parser.add_argument('--random', '-r', action='store_true', 
                        help='随机选择dataset文件夹中的音频文件进行识别')
    parser.add_argument('--dataset', '-d', type=str, 
                        default='D:\\wawa\\clonevoice\\dataset',
                        help='数据集目录路径 (默认: D:\\wawa\\clonevoice\\dataset)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Vosk 语音识别 Demo")
    print("支持: WAV, MP3, M4A, FLAC, OGG, AAC, WMA")
    print("=" * 60)
    args.random=True
    if args.random:
        # 随机选择文件
        print("\n[随机模式] 正在从数据集中选择音频文件...")
        audio_file = get_random_audio_from_dataset(args.dataset)
        if audio_file:
            # 转换格式
            wav_file = convert_to_wav(audio_file)
            if wav_file:
                demo_wav_recognition(wav_file)
        
    elif args.file:
        # 转换格式并识别
        wav_file = convert_to_wav(args.file)
        if wav_file:
            demo_wav_recognition(wav_file)
            
    elif args.mic:
        demo_microphone()
        
    else:
        print("\n用法:")
        print(f"  python {sys.argv[0]} --random              # 随机识别dataset中的文件")
        print(f"  python {sys.argv[0]} --file audio.wav      # 识别指定文件")
        print(f"  python {sys.argv[0]} --mic                 # 麦克风实时识别")
        print(f"\n请先下载模型:")
        print("  https://alphacephei.com/vosk/models")
        print("  下载 vosk-model-small-cn-0.22 并解压到 ./model/")


if __name__ == "__main__":
    main()
