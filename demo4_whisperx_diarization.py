#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demo 4: 多人说话语音识别 - WhisperX版本
功能：使用 WhisperX 进行说话人分离和语音识别
WhisperX 专门用于对齐时间戳和说话人分离
"""

import os
import sys

# Set ffmpeg path before importing whisperx
ffmpeg_path = r"D:\Users\Administrator\miniconda3\envs\xiaozhi\Library\bin"
if ffmpeg_path not in os.environ.get('PATH', ''):
    os.environ['PATH'] = ffmpeg_path + os.pathsep + os.environ.get('PATH', '')
os.environ['FFMPEG_BINARY'] = os.path.join(ffmpeg_path, "ffmpeg.exe")

import json
import warnings
from pathlib import Path
from datetime import timedelta

warnings.filterwarnings('ignore')


def format_time(seconds):
    """将秒数转换为时分秒格式"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def install_whisperx():
    """安装WhisperX（uv 阿里镜像）"""
    print("[安装] 使用 uv 阿里镜像安装 WhisperX...")
    os.system("uv pip install whisperx --index-url https://mirrors.aliyun.com/pypi/simple/ -q")
    print("[完成] WhisperX安装完成")


def convert_to_wav(audio_file):
    """转换为WAV格式或使用已转换的文件"""
    import tempfile
    import os
    
    input_path = Path(audio_file)
    if input_path.suffix.lower() == '.wav':
        return str(audio_file)
    
    # 检查是否已有转换好的文件
    temp_dir = Path(tempfile.gettempdir())
    converted_wav = temp_dir / f"{input_path.stem}_converted.wav"
    
    if converted_wav.exists():
        print(f"[使用] 找到已转换的文件: {converted_wav.name}")
        return str(converted_wav)
    
    # 设置ffmpeg路径（conda环境中的ffmpeg）
    ffmpeg_path = r"D:\Users\Administrator\miniconda3\envs\xiaozhi\Library\bin"
    if ffmpeg_path not in os.environ.get('PATH', ''):
        os.environ['PATH'] = ffmpeg_path + os.pathsep + os.environ.get('PATH', '')
    
    # 使用pydub转换
    try:
        from pydub import AudioSegment
        AudioSegment.converter = os.path.join(ffmpeg_path, "ffmpeg.exe")
        AudioSegment.ffprobe = os.path.join(ffmpeg_path, "ffprobe.exe")
        
        output_wav = temp_dir / f"{input_path.stem}_16k.wav"
        
        print(f"[转换] {input_path.suffix} -> WAV...")
        audio = AudioSegment.from_file(str(audio_file))
        audio = audio.set_channels(1).set_frame_rate(16000)
        audio.export(output_wav, format="wav")
        duration = len(audio) / 1000
        print(f"[完成] 时长: {duration:.2f}秒")
        
        return str(output_wav)
    except Exception as e:
        print(f"[错误] 转换失败: {e}")
        return None


def transcribe_with_whisperx(audio_file, hf_token=None):
    """
    使用WhisperX进行说话人分离和语音识别
    
    步骤：
    1. 使用Whisper进行语音识别
    2. 使用强制对齐（forced alignment）精确时间戳
    3. 使用PyAnnote进行说话人分离
    """
    try:
        import whisperx
        import torch
    except ImportError:
        install_whisperx()
        import whisperx
        import torch
    
    print("=" * 70)
    print("WhisperX 多人说话语音识别")
    print("=" * 70)
    
    if not Path(audio_file).exists():
        print(f"[错误] 文件不存在: {audio_file}")
        return None
    
    print(f"\n[文件] {audio_file}")
    print(f"[大小] {Path(audio_file).stat().st_size / 1024 / 1024:.2f} MB")
    
    # 转换格式
    wav_file = convert_to_wav(audio_file)
    if not wav_file:
        return None
    
    # 设备选择
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[设备] 使用 {device.upper()}")
    
    # 设置CUDA内存分配选项以避免碎片化
    if device == "cuda":
        import torch
        if not torch.cuda.is_initialized():
            torch.cuda.init()
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    # 选择合适的模型大小以适应显存
    # large-v2 需要约 10GB 显存，medium 约 5GB，base 约 1GB
    if device == "cuda":
        # 检查可用显存
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if gpu_memory < 10:
            model_size = "medium"  # 约 5GB 显存
            print(f"[提示] GPU显存 {gpu_memory:.1f}GB，使用 medium 模型")
        else:
            model_size = "large-v2"
    else:
        model_size = "base"  # CPU模式使用base模型
    
    # 第1步：加载Whisper模型并转录
    print("\n[步骤1/3] 加载Whisper模型...")
    model = whisperx.load_model(model_size, device, compute_type="float16" if device == "cuda" else "int8")
    
    print("[转录] 正在进行语音识别...")
    result = model.transcribe(wav_file, batch_size=16 if device == "cuda" else 4)
    
    print(f"[完成] 识别到 {len(result['segments'])} 个片段")
    
    # 第2步：强制对齐（获得精确的词级时间戳）
    print("\n[步骤2/3] 加载对齐模型...")
    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    
    print("[对齐] 正在进行时间戳对齐...")
    result = whisperx.align(result["segments"], model_a, metadata, wav_file, device, return_char_alignments=False)
    
    # 第3步：说话人分离
    print("\n[步骤3/3] 加载说话人分离模型...")
    
    # 如果没有HF token，使用本地模型或跳过
    if hf_token:
        os.environ["HUGGINGFACE_HUB_TOKEN"] = hf_token
        diarize_model = whisperx.DiarizationPipeline(device=device)
    else:
        # 尝试使用本地模型
        try:
            from pyannote.audio import Pipeline
            diarize_model = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=None)
            diarize_model.to(torch.device(device))
        except Exception as e:
            print(f"[警告] 无法加载说话人分离模型: {e}")
            print("[提示] 需要HuggingFace token")
            print("  1. 访问 https://huggingface.co/pyannote/speaker-diarization")
            print("  2. 接受用户协议")
            print("  3. 获取token: https://huggingface.co/settings/tokens")
            print("\n[回退] 只返回语音识别结果（无说话人分离）...")
            return format_result_without_diarization(result)
    
    print("[分离] 正在进行说话人分离...")
    diarize_segments = diarize_model(wav_file)
    
    # 合并结果
    print("[合并] 合并识别结果和说话人信息...")
    result = whisperx.assign_word_speakers(diarize_segments, result)
    
    # 格式化输出
    return format_result(result)


def format_result(result):
    """格式化输出结果"""
    segments = result.get("segments", [])
    
    print("\n" + "=" * 70)
    print("识别结果（带说话人分离）:")
    print("=" * 70)
    
    formatted_segments = []
    
    for seg in segments:
        start = seg.get('start', 0)
        end = seg.get('end', 0)
        text = seg.get('text', '').strip()
        speaker = seg.get('speaker', 'UNKNOWN')
        
        if text:
            time_str = f"[{format_time(start)} -> {format_time(end)}]"
            speaker_str = f"[{speaker}]"
            print(f"{time_str} {speaker_str} {text}")
            
            formatted_segments.append({
                'start': start,
                'end': end,
                'speaker': speaker,
                'text': text
            })
    
    print("=" * 70)
    print(f"[统计] 共 {len(formatted_segments)} 段对话")
    
    # 统计说话人
    speakers = set(seg['speaker'] for seg in formatted_segments)
    print(f"[统计] 检测到 {len(speakers)} 个说话人: {', '.join(sorted(speakers))}")
    
    return formatted_segments


def format_result_without_diarization(result):
    """无说话人分离的格式化输出"""
    segments = result.get("segments", [])
    
    print("\n" + "=" * 70)
    print("识别结果（无说话人分离）:")
    print("=" * 70)
    
    formatted_segments = []
    
    for seg in segments:
        start = seg.get('start', 0)
        end = seg.get('end', 0)
        text = seg.get('text', '').strip()
        
        if text:
            time_str = f"[{format_time(start)} -> {format_time(end)}]"
            print(f"{time_str} {text}")
            
            formatted_segments.append({
                'start': start,
                'end': end,
                'speaker': 'UNKNOWN',
                'text': text
            })
    
    print("=" * 70)
    print(f"[统计] 共 {len(formatted_segments)} 段")
    print("[提示] 未进行说话人分离，需要HuggingFace token")
    
    return formatted_segments


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='WhisperX 多人说话语音识别')
    parser.add_argument('--file', '-f', type=str, help='音频文件路径')
    parser.add_argument('--token', '-t', type=str, default=None, 
                        help='HuggingFace token (用于说话人分离)')
    
    args = parser.parse_args()
    
    if args.file:
        results = transcribe_with_whisperx(args.file, args.token)
        
        # 保存结果
        if results:
            output_file = Path(args.file).with_suffix('.whisperx.json')
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"\n[保存] 结果已保存: {output_file}")
    else:
        # 测试文件（跳过interview.m4a，只处理较短的文件）
        test_files = [
            r"D:\wawa\clonevoice\dataset\downloads\shangzong.m4a",
            r"D:\wawa\clonevoice\dataset\downloads\multi.m4a"
        ]
        
        print("[提示] 使用默认文件进行测试（跳过较长的interview.m4a）\n")
        for audio_file in test_files:
            if Path(audio_file).exists():
                print(f"\n{'='*70}")
                print(f"处理: {Path(audio_file).name}")
                print('='*70)
                results = transcribe_with_whisperx(audio_file, args.token)
                if results:
                    output_file = Path(audio_file).with_suffix('.whisperx.json')
                    with open(output_file, 'w', encoding='utf-8') as f:
                        json.dump(results, f, ensure_ascii=False, indent=2)
                    print(f"[保存] {output_file}")
            else:
                print(f"[跳过] 不存在: {audio_file}")


if __name__ == "__main__":
    main()
