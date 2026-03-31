#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demo 4: 多人说话语音识别
功能：使用 FunASR 识别音频中的多人说话内容
支持：自动区分不同说话人、时间戳、说话人标签
"""

import os
import sys
import json
from pathlib import Path
from datetime import timedelta

# 添加路径
sys.path.insert(0, str(Path(__file__).parent))

def get_funasr():
    """懒加载 FunASR（解决 Windows PowerShell 编码问题）"""
    from funasr import AutoModel as _AutoModel
    from funasr.utils.postprocess_utils import rich_transcription_postprocess as _rich
    return _AutoModel, _rich

try:
    from funasr import AutoModel
    from funasr.utils.postprocess_utils import rich_transcription_postprocess
except ImportError:
    print("请先安装 FunASR: uv pip install funasr")
    sys.exit(1)


def format_time(seconds):
    """将秒数转换为时分秒格式"""
    td = timedelta(seconds=int(seconds))
    hours, remainder = divmod(td.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def convert_audio_to_wav(audio_file):
    """将任意格式音频转换为WAV (使用 torchaudio)"""
    input_path = Path(audio_file)
    
    if input_path.suffix.lower() == '.wav':
        return str(audio_file)
    
    import tempfile
    import torchaudio
    import torch
    
    output_wav = Path(tempfile.gettempdir()) / f"{input_path.stem}_converted.wav"
    
    print(f"[转换] {input_path.suffix} -> WAV...")
    
    try:
        # 使用 torchaudio 加载（支持 ffmpeg）
        waveform, sample_rate = torchaudio.load(str(audio_file))
        
        # 转换为单声道
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        
        # 重采样到 16kHz
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            waveform = resampler(waveform)
        
        # 保存为 WAV
        torchaudio.save(output_wav, waveform, 16000)
        duration = waveform.shape[1] / 16000
        print(f"[完成] 转换完成: {duration:.2f}秒")
        
        return str(output_wav)
    except Exception as e:
        print(f"[错误] torchaudio 转换失败: {e}")
        print("[回退] 尝试使用 pydub...")
        
        try:
            from pydub import AudioSegment
            audio = AudioSegment.from_file(str(audio_file))
            audio = audio.set_channels(1).set_frame_rate(16000)
            audio.export(output_wav, format="wav")
            print(f"[完成] pydub 转换完成: {len(audio)/1000:.2f}秒")
            return str(output_wav)
        except Exception as e2:
            print(f"[错误] pydub 也失败: {e2}")
            return None


def multi_speaker_recognition(audio_file, model_dir=None):
    """
    多人说话语音识别
    返回带时间戳和说话人标签的识别结果
    """
    print("=" * 70)
    print("FunASR 多人语音识别")
    print("=" * 70)
    
    # 检查文件
    if not Path(audio_file).exists():
        print(f"[错误] 文件不存在: {audio_file}")
        return None
    
    print(f"\n[文件] {audio_file}")
    print(f"[大小] {Path(audio_file).stat().st_size / 1024 / 1024:.2f} MB")
    
    # 转换音频格式
    wav_file = convert_audio_to_wav(audio_file)
    
    # 加载模型（使用本地模型或在线模型）
    print("\n[加载] 正在加载模型...")
    
    # 使用 FunASR 的说话人分离 + 语音识别模型
    # Cam++ 说话人嵌入模型
    try:
        model = AutoModel(
            model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            vad_model="iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
            punc_model="iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
            spk_model="iic/speech_campplus_sv_zh-cn_16k-common",
            device="cuda" if is_cuda_available() else "cpu"
        )
        print("[完成] 模型加载成功 (GPU)" if is_cuda_available() else "[完成] 模型加载成功 (CPU)")
    except Exception as e:
        print(f"[警告] 加载完整模型失败: {e}")
        print("[回退] 使用基础语音识别模型...")
        model = AutoModel(
            model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            device="cuda" if is_cuda_available() else "cpu"
        )
    
    # 执行识别
    print("\n[识别] 正在识别音频...")
    print("-" * 70)
    
    try:
        # 带说话人分离的识别
        res = model.generate(
            input=wav_file,
            batch_size_s=300,
            return_spk=True,
            return_raw_text=True,
            is_final=True
        )
        
        print("\n[结果] 识别完成!")
        print("=" * 70)
        
        # 解析结果
        results = []
        for item in res:
            if isinstance(item, dict):
                text = item.get('text', '')
                timestamp = item.get('timestamp', [])
                spk = item.get('spk', '未知')
                
                if text:
                    # 计算时间范围
                    if timestamp and len(timestamp) > 0:
                        start_time = timestamp[0][0] / 1000.0  # ms to s
                        end_time = timestamp[-1][1] / 1000.0
                    else:
                        start_time = 0
                        end_time = 0
                    
                    result_item = {
                        'start': start_time,
                        'end': end_time,
                        'speaker': spk,
                        'text': text
                    }
                    results.append(result_item)
                    
                    # 打印结果
                    time_str = f"[{format_time(start_time)} -> {format_time(end_time)}]"
                    speaker_str = f"[说话人{spk}]" if spk != '未知' else "[说话人?]"
                    print(f"{time_str} {speaker_str} {text}")
        
        print("=" * 70)
        print(f"[统计] 共识别 {len(results)} 段对话")
        
        # 保存结果到文件
        output_file = Path(audio_file).with_suffix('.asr_result.json')
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"[保存] 结果已保存: {output_file}")
        
        return results
        
    except Exception as e:
        print(f"[错误] 识别失败: {e}")
        # 尝试基础识别
        return basic_recognition(model, wav_file)


def basic_recognition(model, wav_file):
    """基础语音识别（无说话人分离）"""
    print("\n[回退] 使用基础识别模式...")
    
    try:
        res = model.generate(input=wav_file)
        
        results = []
        for item in res:
            if isinstance(item, dict):
                text = item.get('text', '')
                if text:
                    results.append({
                        'start': 0,
                        'end': 0,
                        'speaker': '未知',
                        'text': text
                    })
                    print(f"[识别] {text}")
        
        return results
    except Exception as e:
        print(f"[错误] 基础识别也失败: {e}")
        return None


def is_cuda_available():
    """检查CUDA是否可用"""
    try:
        import torch
        return torch.cuda.is_available()
    except:
        return False


def batch_process(audio_files):
    """批量处理多个音频文件"""
    print("\n" + "=" * 70)
    print(f"批量处理 {len(audio_files)} 个文件")
    print("=" * 70)
    
    for i, audio_file in enumerate(audio_files, 1):
        print(f"\n[{i}/{len(audio_files)}] 处理: {audio_file}")
        multi_speaker_recognition(audio_file)
        print()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='FunASR 多人语音识别')
    parser.add_argument('--file', '-f', type=str, help='音频文件路径')
    parser.add_argument('--files', '-fs', nargs='+', help='多个音频文件')
    parser.add_argument('--dir', '-d', type=str, help='音频文件夹')
    parser.add_argument('--model', '-m', type=str, default=None, help='本地模型路径')
    
    args = parser.parse_args()
    
    if args.file:
        multi_speaker_recognition(args.file, args.model)
    elif args.files:
        batch_process(args.files)
    elif args.dir:
        # 处理文件夹中的所有音频
        audio_files = []
        for ext in ['.wav', '.mp3', '.m4a', '.flac', '.ogg', '.aac']:
            audio_files.extend(Path(args.dir).glob(f'*{ext}'))
        if audio_files:
            batch_process([str(f) for f in audio_files])
        else:
            print(f"[错误] 目录中没有音频文件: {args.dir}")
    else:
        # 默认处理 interview.m4a 和 shangzong.m4a
        default_files = [
            r"D:\wawa\clonevoice\dataset\downloads\interview.m4a",
            r"D:\wawa\clonevoice\dataset\downloads\multi.m4a",
            r"D:\wawa\clonevoice\dataset\downloads\shangzong.m4a"
        ]
        
        print("[提示] 使用默认文件进行测试")
        existing_files = [f for f in default_files if Path(f).exists()]
        
        if existing_files:
            batch_process(existing_files)
        else:
            print("[错误] 默认文件不存在")
            print(f"  请检查: {default_files}")
            print("\n用法:")
            print(f"  python {sys.argv[0]} --file audio.wav")
            print(f"  python {sys.argv[0]} --files a.wav b.mp3")
            print(f"  python {sys.argv[0]} --dir ./audio_folder")


if __name__ == "__main__":
    main()
