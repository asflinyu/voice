#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demo 4: 多人说话语音识别（说话人分离版）
功能：使用 Whisper + PyAnnote 进行说话人分离和语音识别
支持：自动区分不同说话人、时间戳、说话人标签
"""

import os
import sys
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


def convert_audio_to_wav(audio_file):
    """将任意格式音频转换为WAV"""
    input_path = Path(audio_file)
    
    if input_path.suffix.lower() == '.wav':
        return str(audio_file)
    
    import tempfile
    import torchaudio
    import torch
    
    output_wav = Path(tempfile.gettempdir()) / f"{input_path.stem}_converted.wav"
    
    print(f"[转换] {input_path.suffix} -> WAV...")
    
    try:
        waveform, sample_rate = torchaudio.load(str(audio_file))
        
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
        
        torchaudio.save(output_wav, waveform, 16000)
        duration = waveform.shape[1] / 16000
        print(f"[完成] 转换完成: {duration:.2f}秒")
        
        return str(output_wav)
    except Exception as e:
        print(f"[错误] 转换失败: {e}")
        return None


def diarize_and_transcribe(audio_file, use_whisper=True):
    """
    使用说话人分离 + 语音识别
    先进行说话人分离，再对每个片段进行语音识别
    """
    print("=" * 70)
    print("多人说话语音识别（说话人分离版）")
    print("=" * 70)
    
    if not Path(audio_file).exists():
        print(f"[错误] 文件不存在: {audio_file}")
        return None
    
    print(f"\n[文件] {audio_file}")
    print(f"[大小] {Path(audio_file).stat().st_size / 1024 / 1024:.2f} MB")
    
    # 转换音频格式
    wav_file = convert_audio_to_wav(audio_file)
    if not wav_file:
        return None
    
    results = []
    
    # 方法1: 使用 Whisper + PyAnnote（推荐，效果最好）
    if use_whisper:
        try:
            results = whisper_diarization(wav_file)
        except Exception as e:
            print(f"[警告] Whisper方法失败: {e}")
            print("[回退] 使用FunASR方法...")
            results = funasr_diarization(wav_file)
    else:
        results = funasr_diarization(wav_file)
    
    # 保存结果
    if results:
        output_file = Path(audio_file).with_suffix('.diarization.json')
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n[保存] 结果已保存: {output_file}")
    
    return results


def whisper_diarization(wav_file):
    """使用 Whisper + PyAnnote 进行说话人分离"""
    print("\n[加载] 加载Whisper模型...")
    
    try:
        import whisper
        from pyannote.audio import Pipeline
    except ImportError:
        print("[安装] 使用 uv 阿里镜像安装依赖...")
        os.system("uv pip install openai-whisper pyannote.audio --index-url https://mirrors.aliyun.com/pypi/simple/ -q")
        import whisper
        from pyannote.audio import Pipeline
    
    # 加载Whisper模型
    model = whisper.load_model("large-v3", device="cuda" if is_cuda_available() else "cpu")
    print("[完成] Whisper模型加载成功")
    
    # 加载说话人分离模型
    print("[加载] 加载说话人分离模型...")
    try:
        diarization_pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            token=None
        )
        print("[完成] 说话人分离模型加载成功")
    except Exception as e:
        print(f"[错误] 无法加载PyAnnote模型: {e}")
        print("[提示] 需要HuggingFace token，请访问 https://huggingface.co/pyannote/speaker-diarization")
        return None
    
    # 执行说话人分离
    print("\n[分离] 正在进行说话人分离...")
    diarization = diarization_pipeline(wav_file)
    
    # 执行语音识别
    print("[识别] 正在进行语音识别...")
    result = model.transcribe(wav_file, word_timestamps=True)
    
    # 合并结果
    print("[合并] 合并说话人信息和识别结果...")
    segments = merge_diarization_and_transcription(diarization, result["segments"])
    
    # 打印结果
    print("\n" + "=" * 70)
    print("识别结果:")
    print("=" * 70)
    
    for seg in segments:
        start = seg['start']
        end = seg['end']
        speaker = seg['speaker']
        text = seg['text']
        
        time_str = f"[{format_time(start)} -> {format_time(end)}]"
        speaker_str = f"[说话人{speaker}]"
        print(f"{time_str} {speaker_str} {text}")
    
    print("=" * 70)
    print(f"[统计] 共识别 {len(segments)} 段对话")
    
    return segments


def merge_diarization_and_transcription(diarization, transcript_segments):
    """合并说话人分离和语音识别结果"""
    segments = []
    
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        # 找到这个时间范围内的所有转录文本
        turn_texts = []
        for seg in transcript_segments:
            # 计算重叠
            overlap_start = max(turn.start, seg['start'])
            overlap_end = min(turn.end, seg['end'])
            
            if overlap_start < overlap_end:  # 有重叠
                turn_texts.append(seg['text'])
        
        if turn_texts:
            segments.append({
                'start': turn.start,
                'end': turn.end,
                'speaker': speaker,
                'text': ' '.join(turn_texts)
            })
    
    return segments


def funasr_diarization(wav_file):
    """使用 FunASR 进行说话人分离（备用方法）"""
    print("\n[加载] 加载FunASR模型...")
    
    try:
        from funasr import AutoModel
    except ImportError:
        print("[错误] FunASR未安装")
        return None
    
    # 使用支持说话人分离的模型组合
    model = AutoModel(
        model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
        vad_model="iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
        punc_model="iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
        spk_model="iic/speech_campplus_sv_zh-cn_16k-common",
        device="cuda" if is_cuda_available() else "cpu"
    )
    print("[完成] 模型加载成功")
    
    # 执行识别（带说话人信息）
    print("\n[识别] 正在识别...")
    res = model.generate(
        input=wav_file,
        batch_size_s=300,
        return_spk=True,
        return_raw_text=True
    )
    
    # 解析结果
    segments = []
    print("\n" + "=" * 70)
    print("识别结果:")
    print("=" * 70)
    
    for item in res:
        if isinstance(item, dict):
            text = item.get('text', '')
            timestamp = item.get('timestamp', [])
            spk = item.get('spk', None)
            
            if text:
                if timestamp and len(timestamp) > 0:
                    start_time = timestamp[0][0] / 1000.0
                    end_time = timestamp[-1][1] / 1000.0
                else:
                    start_time = 0
                    end_time = 0
                
                # 如果有说话人嵌入，进行聚类
                if spk is not None:
                    speaker_id = assign_speaker_id(spk)
                else:
                    speaker_id = "未知"
                
                segments.append({
                    'start': start_time,
                    'end': end_time,
                    'speaker': speaker_id,
                    'text': text
                })
                
                time_str = f"[{format_time(start_time)} -> {format_time(end_time)}]"
                speaker_str = f"[说话人{speaker_id}]"
                print(f"{time_str} {speaker_str} {text}")
    
    print("=" * 70)
    print(f"[统计] 共识别 {len(segments)} 段")
    
    return segments


def assign_speaker_id(spk_embedding):
    """为说话人嵌入分配ID（简单版本）"""
    # 这里可以使用聚类算法，简化处理返回embedding的前8位作为ID
    if isinstance(spk_embedding, list) and len(spk_embedding) > 0:
        return f"SPK-{hash(str(spk_embedding)) % 1000:03d}"
    return "未知"


def is_cuda_available():
    """检查CUDA是否可用"""
    try:
        import torch
        return torch.cuda.is_available()
    except:
        return False


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='多人说话语音识别（说话人分离）')
    parser.add_argument('--file', '-f', type=str, help='音频文件路径')
    parser.add_argument('--method', '-m', type=str, default='whisper', 
                        choices=['whisper', 'funasr'], help='使用方法')
    
    args = parser.parse_args()
    
    if args.file:
        use_whisper = (args.method == 'whisper')
        diarize_and_transcribe(args.file, use_whisper=use_whisper)
    else:
        # 默认文件
        default_files = [
            r"D:\wawa\clonevoice\dataset\downloads\interview.m4a",
            r"D:\wawa\clonevoice\dataset\downloads\shangzong.m4a"
        ]
        
        print("[提示] 使用默认文件进行测试\n")
        for audio_file in default_files:
            if Path(audio_file).exists():
                print(f"\n处理: {audio_file}")
                diarize_and_transcribe(audio_file, use_whisper=True)
            else:
                print(f"[跳过] 文件不存在: {audio_file}")


if __name__ == "__main__":
    main()
