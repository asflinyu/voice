#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demo 1: Vosk 语音识别
功能：使用vosk进行实时语音识别，适合声纹快速验证
"""

import os
import sys
import wave
import json
from pathlib import Path

# 添加vosk-api到路径
sys.path.insert(0, str(Path(__file__).parent / "voice_study" / "vosk-api" / "python"))

try:
    from vosk import Model, KaldiRecognizer
except ImportError:
    print("请安装vosk: uv pip install vosk==0.3.45")
    sys.exit(1)


def demo_wav_recognition(wav_file):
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
    print(f"加载模型: {model_path}")
    model = Model(str(model_path))
    
    # 打开音频文件
    wf = wave.open(wav_file, "rb")
    
    # 检查音频格式
    if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getcomptype() != "NONE":
        print("音频格式错误，需要单声道16位PCM WAV")
        return
    
    # 创建识别器
    rec = KaldiRecognizer(model, wf.getframerate())
    rec.SetWords(True)
    
    print(f"正在识别: {wav_file}")
    print("-" * 50)
    
    results = []
    while True:
        data = wf.readframes(4000)
        if len(data) == 0:
            break
        if rec.AcceptWaveform(data):
            result = json.loads(rec.Result())
            if result.get("text"):
                results.append(result["text"])
                print(f"识别结果: {result['text']}")
    
    # 最终结果
    final_result = json.loads(rec.FinalResult())
    if final_result.get("text"):
        results.append(final_result["text"])
        print(f"最终结果: {final_result['text']}")
    
    print("-" * 50)
    print(f"完整识别: {' '.join(results)}")
    
    wf.close()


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
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Vosk 语音识别 Demo")
    print("=" * 60)
    
    if args.file:
        demo_wav_recognition(args.file)
    elif args.mic:
        demo_microphone()
    else:
        print("\n用法:")
        print(f"  python {sys.argv[0]} --file audio.wav    # 识别WAV文件")
        print(f"  python {sys.argv[0]} --mic              # 麦克风实时识别")
        print("\n请先下载模型:")
        print("  https://alphacephei.com/vosk/models")
        print("  下载 vosk-model-small-cn-0.22 并解压到 ./model/")


if __name__ == "__main__":
    main()
