#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
语音克隆工具 - 基于 VITS

功能：
1. 从音频文件中提取1分钟参考音频 (aaa)
2. 使用训练好的 VITS 模型和文本生成新的音频

使用方法：
python voice_cloner.py \
    --input "6 魅魔的阴谋--小烟.mp3" \
    --text "江总王总你好厉害啊，快来啊，" \
    --reference-output "aaa.wav" \
    --output "xxx_output.wav"
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

os.environ["TRAINER_TELEMETRY"] = "0"


def check_ffmpeg():
    """检查是否安装了 ffmpeg"""
    try:
        result = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
        return result.returncode == 0
    except:
        return False


def extract_audio_ffmpeg(input_path, output_path, start_sec=0, duration_sec=60):
    """使用 ffmpeg 从音频文件中提取指定时长的片段"""
    input_path = Path(input_path)
    output_path = Path(output_path)
    
    if not input_path.exists():
        raise FileNotFoundError(f"输入文件不存在: {input_path}")
    
    print(f"[音频] 正在从 {input_path.name} 中提取 {duration_sec} 秒音频...")
    
    cmd = [
        "ffmpeg", "-y", "-i", str(input_path),
        "-ss", str(start_sec),
        "-t", str(duration_sec),
        "-ar", "22050",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(output_path)
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg 错误: {result.stderr}")
    
    if output_path.exists():
        size_kb = output_path.stat().st_size / 1024
        print(f"[成功] 已提取参考音频: {output_path} ({size_kb:.1f} KB)")
        return str(output_path)
    else:
        raise RuntimeError("输出文件未生成")


def extract_audio_pydub(input_path, output_path, start_sec=0, duration_sec=60):
    """使用 pydub 提取音频"""
    try:
        from pydub import AudioSegment
        
        audio = AudioSegment.from_file(str(input_path))
        audio = audio.set_channels(1).set_frame_rate(22050)
        start_ms = start_sec * 1000
        end_ms = start_ms + (duration_sec * 1000)
        segment = audio[start_ms:end_ms]
        segment.export(str(output_path), format="wav")
        print(f"[成功] 已提取 {len(segment)/1000:.1f} 秒参考音频: {output_path}")
        return str(output_path)
    except ImportError:
        raise ImportError("请安装 pydub: pip install pydub")
    except Exception as e:
        raise RuntimeError(f"pydub 提取失败: {e}")


def generate_with_coqui_tts(text, output_path, speaker_wav=None):
    """使用 Coqui TTS 生成音频"""
    try:
        from TTS.api import TTS
        
        print("[加载] 使用 Coqui TTS 生成...")
        
        # 使用 XTTS v2 模型（支持中文和声音克隆）
        tts = TTS("tts_models/multilingual/multi-dataset/xtts_v2")
        
        tts.tts_to_file(
            text=text,
            speaker_wav=speaker_wav,
            language="zh",
            file_path=output_path
        )
        
        size_kb = Path(output_path).stat().st_size / 1024
        print(f"[成功] 音频已生成: {output_path} ({size_kb:.1f} KB)")
        return True
        
    except ImportError:
        print("未安装 Coqui TTS，尝试安装: pip install TTS")
        return False
    except Exception as e:
        print(f"Coqui TTS 错误: {e}")
        return False


def create_instruction_file(output_path, text, speaker_wav):
    """创建说明文件"""
    info_path = str(output_path).replace('.wav', '_使用说明.txt')
    
    with open(info_path, 'w', encoding='utf-8') as f:
        f.write("="*60 + "\n")
        f.write("语音克隆任务说明\n")
        f.write("="*60 + "\n\n")
        f.write("[任务信息]\n")
        f.write(f"   目标文本: {text}\n")
        f.write(f"   参考音频: {speaker_wav}\n")
        f.write(f"   输出文件: {output_path}\n\n")
        f.write("[注意]\n")
        f.write("   由于缺少必要的模型或依赖，无法直接生成音频。\n")
        f.write("   请参考以下方案:\n\n")
        f.write("方案1: 安装 Coqui TTS (推荐)\n")
        f.write("   pip install TTS\n")
        f.write(f"   python voice_cloner.py --input \"6 魅魔的阴谋--小烟.mp3\" --text \"{text}\"\n\n")
        f.write("方案2: 使用 GPT-SoVITS\n")
        f.write("   参考: https://github.com/RVC-Boss/GPT-SoVITS\n\n")
        f.write("="*60 + "\n")
    
    print(f"[信息] 说明文件已保存: {info_path}")


def main():
    parser = argparse.ArgumentParser(
        description='语音克隆工具 - 提取参考音频并生成克隆语音',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基本用法（默认提取60秒）
  python voice_cloner.py -i "6 魅魔的阴谋--小烟.mp3" -t "江总王总你好厉害啊，快来啊，"
  
  # 指定输出文件名
  python voice_cloner.py -i "6 魅魔的阴谋--小烟.mp3" -t "你的文本" -o "output.wav"
  
  # 从第30秒开始提取1分钟
  python voice_cloner.py -i "input.mp3" -t "文本" -s 30 -d 60
        """
    )
    parser.add_argument('--input', '-i', type=str,
                        default="6 魅魔的阴谋--小烟.mp3",
                        help='输入音频文件路径')
    parser.add_argument('--text', '-t', type=str,
                        default="江总王总你好厉害啊，快来啊，",
                        help='要合成的文本')
    parser.add_argument('--output', '-o', type=str,
                        default="xxx_output.wav",
                        help='输出音频文件路径')
    parser.add_argument('--reference-output', '-r', type=str,
                        default="aaa.wav",
                        help='提取的参考音频保存路径 (aaa)')
    parser.add_argument('--start', '-s', type=int, default=0,
                        help='提取音频的起始时间（秒），默认0')
    parser.add_argument('--duration', '-d', type=int, default=60,
                        help='提取音频的时长（秒），默认60')
    parser.add_argument('--use-pydub', action='store_true',
                        help='使用 pydub 代替 ffmpeg 提取音频')
    
    args = parser.parse_args()
    
    # 设置路径
    base_dir = Path(__file__).parent
    input_path = base_dir / args.input if not Path(args.input).is_absolute() else Path(args.input)
    reference_output = base_dir / args.reference_output if not Path(args.reference_output).is_absolute() else Path(args.reference_output)
    output_wav = base_dir / args.output if not Path(args.output).is_absolute() else Path(args.output)
    
    print("="*60)
    print("语音克隆工具")
    print("="*60)
    
    # 检查输入文件
    if not input_path.exists():
        print(f"[错误] 输入文件不存在: {input_path}")
        print(f"       请确认文件路径是否正确")
        sys.exit(1)
    
    # 步骤1: 提取参考音频 (aaa)
    print("\n[步骤 1] 提取参考音频 (aaa)")
    print("-"*60)
    try:
        if args.use_pydub:
            extract_audio_pydub(
                input_path=input_path,
                output_path=reference_output,
                start_sec=args.start,
                duration_sec=args.duration
            )
        else:
            if not check_ffmpeg():
                print("[警告] 未检测到 ffmpeg，尝试使用 pydub...")
                extract_audio_pydub(
                    input_path=input_path,
                    output_path=reference_output,
                    start_sec=args.start,
                    duration_sec=args.duration
                )
            else:
                extract_audio_ffmpeg(
                    input_path=input_path,
                    output_path=reference_output,
                    start_sec=args.start,
                    duration_sec=args.duration
                )
    except Exception as e:
        print(f"[错误] 提取音频失败: {e}")
        sys.exit(1)
    
    # 步骤2: 生成克隆音频 (xxx)
    print("\n[步骤 2] 生成克隆音频 (xxx)")
    print("-"*60)
    try:
        print(f"[生成] 正在生成音频...")
        print(f"       文本: {args.text}")
        
        success = generate_with_coqui_tts(
            text=args.text,
            output_path=output_wav,
            speaker_wav=str(reference_output)
        )
        
        if success:
            print("\n" + "="*60)
            print("[完成] 语音克隆完成!")
            print("="*60)
            print(f"生成的文件:")
            print(f"   参考音频 (aaa): {reference_output.absolute()}")
            print(f"   克隆音频 (xxx): {output_wav.absolute()}")
        else:
            print("\n" + "="*60)
            print("[提示] 需要安装额外的依赖")
            print("="*60)
            create_instruction_file(output_wav, args.text, reference_output)
            
    except Exception as e:
        print(f"[错误] 生成失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("="*60)


if __name__ == "__main__":
    main()
