#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量处理音频文件（FunASR）"""
import sys
import os
from pathlib import Path

# 设置控制台编码
if sys.platform == 'win32':
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# 检查 FunASR
try:
    from funasr import AutoModel
except ImportError:
    print("请先安装 FunASR: uv pip install funasr")
    sys.exit(1)

import torch
import torchaudio
from funasr import AutoModel as _AutoModel

def format_time(seconds):
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    from datetime import timedelta
    td = timedelta(seconds=int(seconds))
    hours, remainder = divmod(td.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

def convert_audio_to_wav(audio_file):
    input_path = Path(audio_file)
    if input_path.suffix.lower() == '.wav':
        return str(audio_file)
    import tempfile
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

def is_cuda_available():
    try:
        return torch.cuda.is_available()
    except:
        return False

def process_file(audio_file):
    """处理单个音频文件"""
    print("=" * 70)
    print(f"FunASR 批量处理")
    print("=" * 70)

    if not Path(audio_file).exists():
        print(f"[错误] 文件不存在: {audio_file}")
        return None

    print(f"\n[文件] {audio_file}")
    print(f"[大小] {Path(audio_file).stat().st_size / 1024 / 1024:.2f} MB")

    wav_file = convert_audio_to_wav(audio_file)
    if not wav_file:
        return None

    print("\n[加载] 正在加载模型...")
    try:
        model = _AutoModel(
            model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            vad_model="iic/speech_fsmn_vad_zh-cn-16k-common-pytorch",
            punc_model="iic/punc_ct-transformer_zh-cn-common-vocab272727-pytorch",
            spk_model="iic/speech_campplus_sv_zh-cn_16k-common",
            device="cuda" if is_cuda_available() else "cpu"
        )
        print("[完成] 模型加载成功 (GPU)" if is_cuda_available() else "[完成] 模型加载成功 (CPU)")
    except Exception as e:
        print(f"[警告] 加载完整模型失败: {e}, 回退到基础模型...")
        model = _AutoModel(
            model="iic/speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch",
            device="cuda" if is_cuda_available() else "cpu"
        )

    print("\n[识别] 正在识别音频...")
    print("-" * 70)

    try:
        res = model.generate(
            input=wav_file,
            batch_size_s=300,
            return_spk=True,
            return_raw_text=True,
            is_final=True
        )

        print("\n[结果] 识别完成!")
        print("=" * 70)

        results = []
        for item in res:
            if isinstance(item, dict):
                text = item.get('text', '')
                timestamp = item.get('timestamp', [])
                spk = item.get('spk', '未知')

                if text:
                    if timestamp and len(timestamp) > 0:
                        start_time = timestamp[0][0] / 1000.0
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

                    time_str = f"[{format_time(start_time)} -> {format_time(end_time)}]"
                    speaker_str = f"[说话人{spk}]" if spk != '未知' else "[说话人?]"
                    print(f"{time_str} {speaker_str} {text}")

        print("=" * 70)
        print(f"[统计] 共识别 {len(results)} 段对话")

        output_file = Path(audio_file).with_suffix('.asr_result.json')
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"[保存] 结果已保存: {output_file}")

        return results

    except Exception as e:
        print(f"[错误] 识别失败: {e}")
        import traceback
        traceback.print_exc()
        return None

# 入口
import json
downloads = Path(r'd:\wawa\clonevoice\dataset\downloads')

audio_files = [
    f for f in downloads.iterdir()
    if f.suffix.lower() in ['.m4a', '.wav', '.mp3', '.flac', '.ogg', '.aac']
    and f.stat().st_size > 20_000_000  # > 20 MB
    and not f.with_suffix('.asr_result.json').exists()
]
audio_files.sort(key=lambda f: f.stat().st_size)

print(f"找到 {len(audio_files)} 个待处理文件 (> 20MB 且无结果)")
print(f"GPU: {'是' if is_cuda_available() else '否'}")
print("-" * 70)

for i, f in enumerate(audio_files, 1):
    mb = f.stat().st_size // 1024 // 1024
    name_short = f.name[:60]
    print(f"\n[{i}/{len(audio_files)}] {mb} MB  {name_short}")
    print("=" * 70)
    result = process_file(str(f))
    if result:
        print(f"[完成] {len(result)} 段对话")
    else:
        print(f"[失败]")
    print()
