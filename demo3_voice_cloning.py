#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demo 3: 语音克隆（基于TTS/Voice Clone）
功能：使用参考音频克隆说话人声音，生成目标文本的语音
"""

import os
import sys
import argparse
from pathlib import Path

# 设置路径
VOICE_PRO_PATH = Path(__file__).parent / "voice_study" / "voice-pro"
TTS_WEBUI_PATH = Path(__file__).parent / "voice_study" / "TTS-WebUI"
sys.path.insert(0, str(VOICE_PRO_PATH))
sys.path.insert(0, str(TTS_WEBUI_PATH))


def clone_voice_coqui(reference_wav, text, output_wav):
    """使用Coqui TTS进行语音克隆"""
    try:
        from TTS.api import TTS
        import torch
    except ImportError:
        print("请先安装Coqui TTS:")
        print("  uv pip install TTS==0.22.0")
        return False
    
    print("=" * 60)
    print("语音克隆 Demo (Coqui TTS - XTTS v2)")
    print("=" * 60)
    
    # 检查参考音频
    if not Path(reference_wav).exists():
        print(f"参考音频不存在: {reference_wav}")
        return False
    
    print(f"参考音频: {reference_wav}")
    print(f"目标文本: {text}")
    print(f"输出文件: {output_wav}")
    print("-" * 60)
    
    try:
        # 加载XTTS v2模型
        print("加载XTTS v2模型...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"使用设备: {device}")
        
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2").to(device)
        
        # 生成语音
        print("生成语音中...")
        tts.tts_to_file(
            text=text,
            speaker_wav=reference_wav,
            language="zh",
            file_path=output_wav
        )
        
        print("-" * 60)
        print(f"✓ 语音克隆完成: {output_wav}")
        print("=" * 60)
        return True
        
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        return False


def simple_voice_conversion(input_wav, output_wav, target_sample_rate=22050):
    """简单的音频格式转换（重采样）"""
    try:
        import torchaudio
        import torch
    except ImportError:
        print("请先安装torchaudio:")
        print("  uv pip install torchaudio==2.1.0")
        return False
    
    print(f"\n转换音频: {input_wav}")
    
    # 加载音频
    waveform, sample_rate = torchaudio.load(input_wav)
    
    # 重采样
    if sample_rate != target_sample_rate:
        print(f"重采样: {sample_rate}Hz -> {target_sample_rate}Hz")
        resampler = torchaudio.transforms.Resample(sample_rate, target_sample_rate)
        waveform = resampler(waveform)
    
    # 转换为单声道
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    
    # 保存
    torchaudio.save(output_wav, waveform, target_sample_rate)
    print(f"✓ 转换完成: {output_wav}")
    
    return True


def batch_clone_voices(reference_dir, text_list_file, output_dir):
    """批量克隆语音"""
    reference_dir = Path(reference_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 读取文本列表
    with open(text_list_file, 'r', encoding='utf-8') as f:
        texts = [line.strip() for line in f if line.strip()]
    
    # 获取所有参考音频
    ref_audios = list(reference_dir.glob("*.wav"))
    
    if not ref_audios:
        print(f"在 {reference_dir} 中没有找到WAV文件")
        return
    
    print(f"找到 {len(ref_audios)} 个参考音频")
    print(f"需要生成 {len(texts)} 条语音")
    print("-" * 60)
    
    for i, text in enumerate(texts, 1):
        # 使用第一个参考音频
        ref_audio = ref_audios[0]
        output_wav = output_dir / f"cloned_{i:03d}.wav"
        
        print(f"\n[{i}/{len(texts)}] 生成: {text[:50]}...")
        clone_voice_coqui(str(ref_audio), text, str(output_wav))


def extract_audio_segment(input_wav, output_wav, start_sec, duration_sec):
    """提取音频片段作为参考音频"""
    try:
        import torchaudio
        import torch
    except ImportError:
        print("请先安装torchaudio")
        return False
    
    print(f"\n提取音频片段:")
    print(f"  输入: {input_wav}")
    print(f"  开始: {start_sec}s, 时长: {duration_sec}s")
    
    # 加载音频
    waveform, sample_rate = torchaudio.load(input_wav)
    
    # 计算采样点
    start_sample = int(start_sec * sample_rate)
    duration_sample = int(duration_sec * sample_rate)
    end_sample = min(start_sample + duration_sample, waveform.shape[1])
    
    # 提取片段
    segment = waveform[:, start_sample:end_sample]
    
    # 保存
    torchaudio.save(output_wav, segment, sample_rate)
    print(f"✓ 提取完成: {output_wav}")
    
    return True


def main():
    parser = argparse.ArgumentParser(description='语音克隆Demo')
    parser.add_argument('--reference', '-r', type=str, 
                        help='参考音频文件')
    parser.add_argument('--text', '-t', type=str,
                        default="你好，这是语音克隆测试。",
                        help='要合成的文本')
    parser.add_argument('--output', '-o', type=str,
                        default="cloned_output.wav",
                        help='输出音频文件')
    parser.add_argument('--extract', '-e', nargs=3, 
                        metavar=('INPUT', 'START', 'DURATION'),
                        help='提取音频片段 (输入文件 开始时间 时长)')
    parser.add_argument('--convert', '-c', nargs=2,
                        metavar=('INPUT', 'OUTPUT'),
                        help='转换音频格式')
    parser.add_argument('--batch', '-b', nargs=2,
                        metavar=('REF_DIR', 'TEXT_FILE'),
                        help='批量克隆 (参考音频目录 文本列表文件)')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("语音克隆 Demo")
    print("=" * 60)
    
    if args.extract:
        extract_audio_segment(
            args.extract[0],
            "reference_segment.wav",
            float(args.extract[1]),
            float(args.extract[2])
        )
    elif args.convert:
        simple_voice_conversion(args.convert[0], args.convert[1])
    elif args.batch:
        output_dir = Path(args.batch[0]) / "output"
        batch_clone_voices(args.batch[0], args.batch[1], output_dir)
    elif args.reference:
        clone_voice_coqui(args.reference, args.text, args.output)
    else:
        print("\n用法:")
        print(f"  python {sys.argv[0]} --reference ref.wav --text \"你好\" --output out.wav")
        print(f"  python {sys.argv[0]} --extract input.wav 10 30")
        print(f"  python {sys.argv[0]} --convert input.wav output.wav")
        print("\n依赖:")
        print("  uv pip install TTS==0.22.0 torch torchaudio")


if __name__ == "__main__":
    main()
