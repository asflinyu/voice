#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语音克隆工具
功能：
1. 从音频文件中提取1分钟参考音频
2. 使用参考音频和文本生成新的克隆音频

使用方法：
python clone_voice.py --input "6 魅魔的阴谋--小烟.mp3" --text "江总王总你好厉害啊，快来啊，" --output "output_cloned.wav"
"""

import os
import sys
import argparse
import subprocess
import tempfile
import shutil
from pathlib import Path
import numpy as np
import wave
import json

# 尝试导入音频处理库
try:
    from pydub import AudioSegment
    PYDUB_AVAILABLE = True
except ImportError:
    PYDUB_AVAILABLE = False
    print("警告: 未安装 pydub，将尝试使用其他方法")

try:
    import soundfile as sf
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False


def extract_audio_segment(input_path, output_path, start_sec=0, duration_sec=60):
    """
    从音频文件中提取指定时长的片段
    
    Args:
        input_path: 输入音频文件路径
        output_path: 输出音频文件路径
        start_sec: 开始时间（秒）
        duration_sec: 提取时长（秒）
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")
    
    print(f"正在从 {input_path.name} 中提取 {duration_sec} 秒音频...")
    
    # 方法1: 使用 pydub
    if PYDUB_AVAILABLE:
        try:
            audio = AudioSegment.from_file(str(input_path))
            # 转换为单声道，16kHz采样率（适合语音克隆）
            audio = audio.set_channels(1).set_frame_rate(16000)
            # 提取片段
            start_ms = start_sec * 1000
            end_ms = start_ms + (duration_sec * 1000)
            segment = audio[start_ms:end_ms]
            # 导出
            segment.export(str(output_path), format="wav")
            print(f"✅ 已提取 {len(segment)/1000:.1f} 秒音频到: {output_path}")
            return str(output_path)
        except Exception as e:
            print(f"pydub 提取失败: {e}")
    
    # 方法2: 使用 ffmpeg 直接提取
    try:
        cmd = [
            "ffmpeg", "-y", "-i", str(input_path),
            "-ss", str(start_sec),
            "-t", str(duration_sec),
            "-ar", "16000", "-ac", "1",
            "-c:a", "pcm_s16le",
            str(output_path)
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ 使用 ffmpeg 提取音频成功: {output_path}")
            return str(output_path)
        else:
            print(f"ffmpeg 错误: {result.stderr}")
    except Exception as e:
        print(f"ffmpeg 提取失败: {e}")
    
    raise RuntimeError("无法提取音频片段，请安装 pydub 或 ffmpeg")


def clone_voice_simple(reference_wav, text, output_wav):
    """
    使用参考音频和文本生成新的音频（简化版本）
    注意：这需要 TTS 模型支持，如果没有预训练模型，会生成提示信息
    """
    print(f"\n🎤 准备生成克隆音频...")
    print(f"   参考音频: {reference_wav}")
    print(f"   目标文本: {text}")
    print(f"   输出文件: {output_wav}")
    
    # 检查是否安装了 TTS 库
    try:
        from TTS.api import TTS
        TTS_AVAILABLE = True
    except ImportError:
        TTS_AVAILABLE = False
    
    if TTS_AVAILABLE:
        try:
            # 尝试使用 Coqui TTS 的 voice conversion 或克隆功能
            print("检测到 TTS 库，尝试生成音频...")
            
            # 方法1: 使用预训练的多说话人模型
            tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
            tts.tts_to_file(
                text=text,
                speaker_wav=reference_wav,
                language="zh",
                file_path=output_wav
            )
            print(f"✅ 克隆音频已生成: {output_wav}")
            return True
        except Exception as e:
            print(f"TTS 生成失败: {e}")
    
    # 备用方案：生成一个包含参考音频的提示文件
    print("\n⚠️ 注意：未能找到可用的语音克隆模型")
    print("建议安装 Coqui TTS (XTTS v2) 来进行语音克隆:")
    print("  pip install TTS")
    print("\n或者使用其他语音克隆工具如:")
    print("  - GPT-SoVITS")
    print("  - OpenVoice")
    print("  - RVC (Real-time Voice Cloning)")
    
    # 创建一个说明文件
    info_file = str(output_wav).replace('.wav', '_info.txt')
    with open(info_file, 'w', encoding='utf-8') as f:
        f.write(f"语音克隆任务信息\n")
        f.write(f"{'='*50}\n\n")
        f.write(f"参考音频: {reference_wav}\n")
        f.write(f"目标文本: {text}\n")
        f.write(f"输出文件: {output_wav}\n\n")
        f.write(f"请使用支持语音克隆的 TTS 工具生成音频，例如:\n")
        f.write(f"  - Coqui TTS (XTTS v2)\n")
        f.write(f"  - GPT-SoVITS\n")
        f.write(f"  - OpenVoice\n")
    
    print(f"\nℹ️ 任务信息已保存到: {info_file}")
    return False


def main():
    parser = argparse.ArgumentParser(description='语音克隆工具')
    parser.add_argument('--input', '-i', type=str, 
                        default="6 魅魔的阴谋--小烟.mp3",
                        help='输入音频文件路径')
    parser.add_argument('--text', '-t', type=str,
                        default="江总王总你好厉害啊，快来啊，",
                        help='要合成的文本')
    parser.add_argument('--output', '-o', type=str,
                        default="output_cloned.wav",
                        help='输出音频文件路径')
    parser.add_argument('--reference-output', '-r', type=str,
                        default="reference_60s.wav",
                        help='提取的参考音频保存路径 (aaa)')
    parser.add_argument('--start', '-s', type=int, default=0,
                        help='提取音频的起始时间（秒），默认0')
    parser.add_argument('--duration', '-d', type=int, default=60,
                        help='提取音频的时长（秒），默认60')
    
    args = parser.parse_args()
    
    # 设置路径
    base_dir = Path(__file__).parent
    input_path = base_dir / args.input if not Path(args.input).is_absolute() else Path(args.input)
    reference_output = base_dir / args.reference_output if not Path(args.reference_output).is_absolute() else Path(args.reference_output)
    output_wav = base_dir / args.output if not Path(args.output).is_absolute() else Path(args.output)
    
    print("="*60)
    print("🎙️ 语音克隆工具")
    print("="*60)
    
    # 步骤1: 提取参考音频 (aaa)
    print("\n📌 步骤 1: 提取参考音频")
    print("-"*60)
    try:
        extract_audio_segment(
            input_path=input_path,
            output_path=reference_output,
            start_sec=args.start,
            duration_sec=args.duration
        )
    except Exception as e:
        print(f"❌ 提取音频失败: {e}")
        sys.exit(1)
    
    # 步骤2: 克隆语音
    print("\n📌 步骤 2: 语音克隆")
    print("-"*60)
    try:
        success = clone_voice_simple(
            reference_wav=str(reference_output),
            text=args.text,
            output_wav=str(output_wav)
        )
        
        if success:
            print("\n✅ 语音克隆完成!")
            print(f"   参考音频: {reference_output}")
            print(f"   克隆音频: {output_wav}")
        else:
            print("\n⚠️ 需要安装额外的依赖来完成语音克隆")
            
    except Exception as e:
        print(f"❌ 克隆失败: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()
