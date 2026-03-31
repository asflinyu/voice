#!/usr/bin/env python
"""
Coqui TTS VITS 推理脚本 - 使用 TTS API
根据 ChatGPT 建议优化：
1. FFT/hop_length/filter_length 必须匹配训练参数
2. 确认推理输出是 waveform
3. tokenizer 和 embedding 与训练完全一致
4. 推理参数调整
"""
import os
import sys
import json
import numpy as np
import wave

# 路径配置 - 使用正确的模型目录
MODEL_DIR = "/root/autodl-tmp/zlynew/womenvoice/agpt54/vits_codebuddy_output/vits_codebuddy_voice-March-12-2026_09+42PM-1c93a8e"
MODEL_PATH = os.path.join(MODEL_DIR, "best_model_24.pth")
CONFIG_PATH = os.path.join(MODEL_DIR, "config.json")
OUTPUT_DIR = os.path.join(MODEL_DIR, "inference_output_v4")

print(f"📂 模型目录: {MODEL_DIR}")
print(f"📦 模型文件: {MODEL_PATH}")

# 加载配置
with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
    config_json = json.load(f)

# 音频参数 (必须与训练完全一致)
AUDIO_CONFIG = config_json["audio"]
SAMPLE_RATE = AUDIO_CONFIG["sample_rate"]  # 48000
FFT_SIZE = AUDIO_CONFIG["fft_size"]  # 2048
HOP_LENGTH = AUDIO_CONFIG["hop_length"]  # 512
N_MELS = AUDIO_CONFIG["num_mels"]  # 80

print(f"📊 音频参数: SR={SAMPLE_RATE}, FFT={FFT_SIZE}, HOP={HOP_LENGTH}, N_MELS={N_MELS}")

def load_tts_model(model_path, config_path):
    """使用 TTS API 加载模型"""
    from TTS.api import TTS
    
    print("📦 加载 TTS 模型...")
    tts = TTS(
        model_path=model_path,
        config_path=config_path,
        progress_bar=False,
        gpu=False
    )
    print("✅ 模型加载成功")
    return tts

def generate_audio(tts, text, output_path, sample_rate=48000):
    """生成音频"""
    print(f"   生成文本: {text}")
    
    try:
        # 推理生成
        wav = tts.tts(text)
        
        # 裁剪到合理长度 (最多10秒)
        max_samples = sample_rate * 10
        if len(wav) > max_samples:
            wav = wav[:max_samples]
        
        # 归一化
        wav = np.array(wav)
        max_val = np.abs(wav).max()
        if max_val > 0:
            wav = wav / max_val
        
        # 保存为 WAV
        with wave.open(output_path, 'wb') as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(sample_rate)
            wav_int = (wav * 32767).astype(np.int16)
            f.writeframes(wav_int.tobytes())
        
        return True
    except Exception as e:
        print(f"   ❌ 错误: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("\n" + "="*60)
    print("🎤 Coqui TTS VITS 推理脚本")
    print("="*60)
    
    # 加载模型
    print("\n📦 加载模型...")
    tts = load_tts_model(MODEL_PATH, CONFIG_PATH)
    
    # 测试文本
    test_texts = [
        "啊",
        "嗯",
        "舒服",
        "你好",
    ]
    
    print("\n🎤 开始推理...")
    for i, text in enumerate(test_texts):
        output_path = os.path.join(OUTPUT_DIR, f"output_{i:02d}_{text}.wav")
        
        success = generate_audio(tts, text, output_path, SAMPLE_RATE)
        if success:
            print(f"   ✅ 已保存: {output_path}")
        else:
            print(f"   ❌ 生成失败")
    
    print(f"\n🎉 推理完成! 输出目录: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
