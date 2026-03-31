"""
VITS CodeBuddy Trainer - 集成音频数据清洗功能
包含：数据清洗、Excel报告导出、VITS训练
"""
import traceback
import os
import re

import sys
import time
import json
import random
import tempfile
import traceback
import math
from typing import Any
import numpy as np
import shutil
import argparse
import subprocess
import pandas as pd
from pathlib import Path
from datetime import datetime
from collections import defaultdict
# 禁用 Coqui 训练统计上报，避免连 coqui.gateway.scarf.sh 时的代理/网络错误
os.environ["TRAINER_TELEMETRY"] = "0"
# 避免 trainer 探测 git 时刷屏 "fatal: not a git repository"
os.environ["GIT_TERMINAL_PROMPT"] = "0"

# 依赖: uv pip install openpyxl pandas torch torchaudio
try:
    from TTS.utils.audio import AudioProcessor as TTSAudioProcessor
    from TTS.utils.audio.numpy_transforms import stft as tts_stft, istft as tts_istft, trim_silence as tts_trim_silence
except ImportError:
    TTSAudioProcessor = None
    tts_stft = tts_istft = tts_trim_silence = None
# 脚本所在目录，用于默认数据路径（从任意工作目录运行都能找到 segments）
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = str(SCRIPT_DIR / "segments")
DEFAULT_META_FILE = "meta_train_vits.txt"
# 单次处理上限：清洗/加载时最多处理多少条（防止单次跑全量过大）。用户设置 3000 条。
LOOPMAX = 2000
# 全局采样率：48K，SOXR 重采样，16 位 PCM 单声道
SAMPLE_RATE = 48000

# ---------- 48k 流程：输出到 a48_trainer/segments（sox 重采样，无 F0/ASR）----------
TARGET_SR_48K = 48000
# 从 labels 构建 segments 时的可选预处理（减轻电流声/喘气声进训练集）。默认关闭，按需开启。
BUILD_SEGMENTS_HIGHPASS_HZ = 0   # 0=关闭；设为 80~100 可减弱低频喘气/底噪
BUILD_SEGMENTS_DENOISE = False   # 是否对切条做轻度 FFT 降噪（需 scipy）
# 与 DATASET_LABELS 一致：dataset 在脚本所在目录的上级（如 womenvoice/dataset）
DATASET_DIR = SCRIPT_DIR.parent / "dataset"
# 48k 输出目录：a48_trainer/segments（内含 wav、metadata.csv、train.csv、val.csv 等）
WAVS_48K_DIR = SCRIPT_DIR / "segments"
PEAK_NORM_DB = -1.0   # 峰值归一化到 -1dB，避免爆音
# 48K 配套：hop_length=512 与 decoder 上采样倍率乘积一致（见 _run_vits_train_self_contained）
HOP_LENGTH = 600
# 数据集目标条数（仅用于提示）：实际条数由 segments/meta_train_vits.txt 行数决定，不是“设置”出来的。
# 若要 3500 条参与训练：请在 segments/meta_train_vits.txt 中放入 3500 行（格式 stem|speak01|文本），并在 segments/ 或 segments/wavs/ 下提供对应 .wav。
DATASET_SIZE_TARGET = LOOPMAX
ROOT = SCRIPT_DIR


AUDIO_DIR = "segments"
DATASET_LABELS = SCRIPT_DIR.parent / "dataset" / "labels"
DATASET_DOWNLOADS = SCRIPT_DIR.parent / "dataset" / "downloads"
TRAIN_SAMPLES_TARGET = int(LOOPMAX * 0.9)
VAL_SAMPLES_TARGET = int(LOOPMAX * 0.1)
VAL_SAMPLES = int(LOOPMAX * 0.1)  

# 断点续训：可设置环境变量 VITS_ 指定续训目录，否则自动取 vits_codebuddy_output 下最新 run
VITS_OUTPUT_DIR = SCRIPT_DIR / "vits_codebuddy_output"

def _is_tts_data_ready(path):
    """判断目录下是否已有 TTS 所需 train.csv、val.csv、meta_train_vits.txt，无需再准备数据。"""
    p = Path(path)
    return (
        (p / "train.csv").exists()
        and (p / "val.csv").exists()
        and (p / "meta_train_vits.txt").exists()
    )


def _get_latest_run_dir():
    """在 vits_codebuddy_output 下找含 config.json 且含 checkpoint 的 run 目录（修改时间最新），用于断点续训；无 checkpoint 则返回空。"""
    if not VITS_OUTPUT_DIR.is_dir():
        return ""
    best_dir, best_mtime = None, 0.0
    for d in VITS_OUTPUT_DIR.iterdir():
        if not d.is_dir():
            continue
        if not (d / "config.json").exists():
            continue
        ckpts = list(d.glob("best_model_*.pth")) + list(d.glob("checkpoint_*.pth"))
        if not ckpts:
            continue
        mtime = max(p.stat().st_mtime for p in ckpts)
        if mtime > best_mtime:
            best_mtime = mtime
            best_dir = d
    if best_dir is None:
        return ""
    return str(best_dir)


def _get_best_model_path(run_dir):
    """在 run 目录下返回最优模型路径：优先 best_model_*.pth（步数最大），其次 best_model.pth，否则第一个 checkpoint_*.pth。"""
    run = Path(run_dir)
    best_numeric = []
    for p in run.glob("best_model_*.pth"):
        if p.name == "best_model.pth":
            continue
        try:
            step = int(p.stem.replace("best_model_", ""))
            best_numeric.append((step, str(p)))
        except ValueError:
            pass
    if best_numeric:
        best_numeric.sort(key=lambda x: -x[0])
        return best_numeric[0][1]
    plain = run / "best_model.pth"
    if plain.exists():
        return str(plain)
    def _ckpt_step(p):
        m = re.search(r"\d+", p.stem)
        return int(m.group()) if m else 0
    ckpts = sorted(run.glob("checkpoint_*.pth"), key=_ckpt_step)
    if ckpts:
        return str(ckpts[-1])
    return None


_vits_epoch_timing = {"train_start": None, "last_epoch_end": None, "current_lr_0": None, "current_lr_1": None}


def _format_loss_decimals(text):
    """将行内浮点数格式化为保留 2 位小数（用于训练损失等指标显示）。"""
    import re
    def repl(m):
        try:
            return f"{float(m.group(0)):.2f}"
        except ValueError:
            return m.group(0)
    return re.sub(r"\d+\.\d+", repl, text)


class LossFormatStream:
    """包装流：对包含 loss/epoch 的行将浮点数格式化为 2 位小数后输出。"""
    def __init__(self, underlying):
        self._out = underlying
        self._buf = ""

    def write(self, data):
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            line_lower = line.lower()
            if "loss" in line_lower or "epoch" in line_lower or "step" in line_lower:
                line = _format_loss_decimals(line)
            self._out.write(line + "\n")

    def flush(self):
        if self._buf:
            line_lower = self._buf.lower()
            if "loss" in line_lower or "epoch" in line_lower or "step" in line_lower:
                self._buf = _format_loss_decimals(self._buf)
            self._out.write(self._buf)
            self._buf = ""
        self._out.flush()

    def close(self):
        self.flush()
        if hasattr(self._out, "close"):
            self._out.close()


class EpochTimingStream:
    """在每轮结束后注入：本轮训练用时、当前学习率、加载/step 时间、累计时间。"""
    def __init__(self, underlying):
        self._out = underlying
        self._buf = ""
        self._in_eval_block = False
        self._loader_time = None
        self._step_time = None
        self._epoch_dur = None
        self._total_dur = None

    def _strip_ansi(self, text):
        return re.sub(r"\x1b\[[0-9;]*m", "", text)

    def _write_timing_line(self):
        """输出一行：本轮用时、当前学习率、加载/step、累计时间。"""
        if self._epoch_dur is None and self._total_dur is None:
            return
        epoch_s = self._epoch_dur if self._epoch_dur is not None else 0.0
        total_s = self._total_dur if self._total_dur is not None else 0.0
        total_min = total_s / 60.0
        loader_s = f"{self._loader_time:.3f}" if self._loader_time is not None else "—"
        step_s = f"{self._step_time:.2f}" if self._step_time is not None else "—"
        lr0 = _vits_epoch_timing.get("current_lr_0")
        lr1 = _vits_epoch_timing.get("current_lr_1")
        if lr0 is not None and lr1 is not None:
            lr_str = f"gen={lr0:.2e}, disc={lr1:.2e}"
        elif lr0 is not None:
            lr_str = f"{lr0:.2e}"
        else:
            lr_str = "—"
        # 显式输出本轮训练时间长度（便于在日志中快速查看）
        self._out.write(f"  📌 本轮训练时间: {epoch_s:.1f} 秒\n")
        line = (
            f"  [Epoch 计时] 本轮训练: {epoch_s:.1f}s | 当前学习率: {lr_str} | "
            f"加载: {loader_s}s/step, step: {step_s}s | 累计: {total_min:.1f}min\n"
        )
        self._out.write(line)

    def write(self, data):
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            plain = self._strip_ansi(line)
            # 解析并保存当前学习率（TTS 每 step 会打印 current_lr_0 / current_lr_1）
            if "current_lr_0" in plain:
                m = re.search(r"current_lr_0[:\s]+([\d.eE+-]+)", plain)
                if m:
                    try:
                        _vits_epoch_timing["current_lr_0"] = float(m.group(1))
                    except ValueError:
                        pass
            if "current_lr_1" in plain:
                m = re.search(r"current_lr_1[:\s]+([\d.eE+-]+)", plain)
                if m:
                    try:
                        _vits_epoch_timing["current_lr_1"] = float(m.group(1))
                    except ValueError:
                        pass
            # 检测新的一轮开始 "EPOCH: N/M"，在上一轮结束后输出计时（run_eval=False 时无 EVAL PERFORMANCE，靠此处输出）
            if re.search(r">\s*EPOCH:\s*\d+/\d+", plain):
                now = time.time()
                start = _vits_epoch_timing.get("train_start")
                last = _vits_epoch_timing.get("last_epoch_end")
                if last is not None:
                    self._epoch_dur = now - last
                    if start is not None:
                        self._total_dur = now - start
                    self._write_timing_line()
                    self._epoch_dur = None
                    self._total_dur = None
                _vits_epoch_timing["last_epoch_end"] = now
            if "EVAL PERFORMANCE" in plain:
                self._in_eval_block = True
                self._loader_time = None
                self._step_time = None
                now = time.time()
                start = _vits_epoch_timing.get("train_start")
                last = _vits_epoch_timing.get("last_epoch_end")
                if start is not None:
                    self._total_dur = now - start
                    self._epoch_dur = (now - last) if last is not None else (now - start)
                _vits_epoch_timing["last_epoch_end"] = now
            if self._in_eval_block:
                if "avg_loader_time" in plain:
                    m = re.search(r"avg_loader_time[:\s]+([\d.]+)", plain)
                    if m:
                        try:
                            self._loader_time = float(m.group(1))
                        except ValueError:
                            pass
                if "avg_step_time" in plain:
                    m = re.search(r"avg_step_time[:\s]+([\d.]+)", plain)
                    if m:
                        try:
                            self._step_time = float(m.group(1))
                        except ValueError:
                            pass
            self._out.write(line + "\n")
            if self._in_eval_block and "avg_grad_norm_1" in plain:
                self._write_timing_line()
                self._in_eval_block = False
                self._epoch_dur = None
                self._total_dur = None

    def flush(self):
        if self._buf:
            self._out.write(self._buf)
            self._buf = ""
        self._out.flush()

    def close(self):
        self.flush()
        if hasattr(self._out, "close"):
            self._out.close()


class TeeLogger:
    """将 stdout 同时输出到控制台和日志文件，便于保存完整训练日志"""
    def __init__(self, console, log_path):
        self.console = console
        self.log_path = Path(log_path)
        self.file = open(self.log_path, "w", encoding="utf-8")

    def write(self, data):
        self.console.write(data)
        if self.file is not None:
            self.file.write(data)
            self.file.flush()

    def flush(self):
        self.console.flush()
        if self.file is not None:
            self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()
            self.file = None

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
except ImportError:
    torch = None
    nn = None
    class Dataset:
        """占位基类，torch 未安装时供 VITSDataset 继承"""
        pass
    DataLoader = None
    print("⚠️ PyTorch 未安装，训练功能不可用")

try:
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill, Alignment
except ImportError:
    print("⚠️ openpyxl 未安装，Excel导出功能不可用。运行: uv pip install openpyxl")


# ==================== 配置类 ====================
class CleanConfig:
    """
    音频清洗配置类。
    训练前会做：去静音、响度标准化、限幅/去削波、时长-文本合理过滤、采样率/声道统一、文本清洗。
    """
    # 时长限制：只保留 1.5-20s，不合并、不拆分
    MIN_DURATION = 1.5          # 低于此值直接丢弃
    MAX_DURATION = 20.0          # 高于此值直接丢弃（不拆分长音频）
    SPLIT_TARGET_MIN = 1.5     # 切分相关（当前未用，不拆分）
    SPLIT_TARGET_MAX = 6.0      # 切分相关（当前未用，不拆分）
    SPLIT_GAP_THRESHOLDS = (1.0, 0.8, 0.5)  # 切点优先在 gap>1s, >0.8s, >0.5s
    # 短音频：不合并，<1.5s 丢弃
    MERGE_SHORT_ENABLED = False # 不合并短音频；1.5s 以下丢弃
    MERGE_SHORT_MIN = 0.5       # 原可合并最短（现未用）
    MERGE_SHORT_MAX = 3.0       # 原可合并最长（现未用）
    MERGE_TARGET_MIN = 3.0      # 合并后下限（现未用）
    MERGE_TARGET_MAX = 5.0      # 合并后上限（现未用）
    MERGE_MAX_COUNT = 2         # 一次最多合并几个（现未用）
    MERGE_GAP_SECONDS = 0.3     # 合并时间隔（现未用）
    
    # 音频质量检测阈值；呻吟语音建议放宽 SNR/静音 以回收更多样本
    SILENCE_THRESHOLD = 500     # 静音检测用阈值
    CLIPPING_THRESHOLD = 32000  # 削波检测阈值（超此视为爆音，结合下方 alimiter 处理）
    NOISE_FLOOR = 500           # 底噪阈值
    MIN_SNR_DB = 0.5            # 最小信噪比(dB)，低于此过滤（呻吟语音放宽至 0.5）
    MAX_SILENCE_RATIO_PERCENT = 85.0  # 静音比例上限(%)，超过此过滤（放宽至 85%）
    
    # 处理参数
    TARGET_DB = -16             # 目标响度(dB)
    MAX_SILENCE_DURATION = 0.3  # 最大允许静音段(秒)
    MIN_VOICE_RATIO = 0.3       # 最小语音比例
    # 限幅/去削波：消除尖波，输出峰值不超过此比例（1.0=不超满幅），避免爆音影响训练
    ALIMITER_LIMIT = 0.99       # FFmpeg alimiter limit
    # 时长-文本合理：每字合理时长范围(秒)，用于过滤“时长与文本明显不匹配”的未对齐片段
    DURATION_PER_CHAR_MIN = 0.12 # 每字最少约 0.12 秒
    DURATION_PER_CHAR_MAX = 1.8 # 每字最多约 0.35 秒
    ALIGN_STRICT_RATIO = 0.4    # 实际时长若低于 预期最小*此值 或 高于 预期最大/此值 则判为未对齐

    # 文本过滤参数
    MIN_CHINESE_CHARS = 1       # 最少中文字符数
    MAX_SAMPLES = 0             # 最大样本数(0表示不限制)
    MIN_SAMPLES_TARGET = 10000  # 目标训练样本数（用于提示，不强制截断）
    # ASR 对齐：有 ASR 时间戳时，仅当前缀匹配 >= 此比例时保留（与训练逻辑一致）
    ASR_MIN_ALIGN_RATIO = 0.2   # 0.5 = 至少 50% 一致才保留
    # 凡有时间戳即参与训练：为 True 时，对有 ASR 时间戳的样本不再做匹配比例、时长-文本对齐等严格过滤（因时间戳已做截取）
    INCLUDE_ALL_WITH_TIMESTAMP = False

    # 路径配置
    CLEANED_SUBDIR = "cleaned_audio"
    DEDUCED_48K_SUBDIR = "deduce48k"   # 48K 归一化后的输出目录，训练时优先使用此目录
    BACKUP_SUBDIR = "backup_original"

    # 音频输出格式（与 TTS 训练一致）：48K 单声道 16 位 PCM
    SAMPLE_RATE = 48000
    CHANNELS = 1

    # 底噪/电流声去除
    HIGHPASS_HZ = 80             # 高通滤波截止频率(Hz)，去除 50/60Hz 工频及低频底噪，0 表示关闭
    ENABLE_DENOISE = True        # 是否启用 FFT 频域降噪（进一步削弱底噪）
    AFFTDN_NF = -25              # FFT 降噪噪声底(dB)，越小降噪越强（-25 为适中）
    # 清洗后统一处理：验证 48K 单声道、可选裁剪静音（数据质量）
    ENFORCE_48K_MONO_AFTER_CLEAN = True   # 清洗完成后强制重采样为 48K、转单声道
    TRIM_SILENCE_AFTER_CLEAN = True       # 清洗完成后裁剪首尾静音（top_db，0=不裁）
    TRIM_SILENCE_TOP_DB = 25              # 静音阈值(dB)，低于此视为静音可裁


def _run_normalize_cleaned_audio_dir(cleaned_dir, enforce=True, do_trim=True, do_denoise=True, out_dir=None):
    """对 cleaned_audio 目录下所有 wav 做 48K 单声道+可选裁剪静音+降噪。不碰 ASR/时间戳。
    out_dir: 若指定，则归一化后的 wav 写入此目录，并复制 cleaned_metadata.txt；不指定则原地覆盖。"""
    if not enforce and not do_trim and not do_denoise:
        return
    cleaned_dir = Path(cleaned_dir)
    wavs = list(cleaned_dir.glob("*.wav"))
    if not wavs:
        return
    target_sr = CleanConfig.SAMPLE_RATE
    top_db = getattr(CleanConfig, 'TRIM_SILENCE_TOP_DB', 25)
    try:
        import librosa
        import soundfile as sf
    except ImportError:
        print("   ⚠️ 48K 归一化需要 librosa/soundfile，已跳过")
        return
    dest_dir = Path(out_dir) if out_dir else cleaned_dir
    if dest_dir != cleaned_dir:
        dest_dir.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    for wav_path in wavs:
        try:
            y, sr = librosa.load(str(wav_path), sr=None, mono=False)
            if y.ndim > 1:
                y = librosa.to_mono(y)
            if sr != target_sr:
                y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
            if do_trim and top_db > 0:
                y, _ = librosa.effects.trim(y, top_db=top_db)
            if do_denoise and len(y) > 1024:
                try:
                    S = librosa.stft(y, n_fft=1024, hop_length=384, win_length=1024)
                    mag, phase = np.abs(S), np.angle(S)
                    noise_mag = np.median(mag, axis=1, keepdims=True)
                    denoised_mag = np.maximum(mag - 0.08 * noise_mag, 0)
                    y = librosa.istft(denoised_mag * np.exp(1j * phase), hop_length=384, win_length=1024)
                except Exception:
                    pass
            y = np.clip(y, -1.0, 1.0).astype(np.float32)
            out_path = dest_dir / wav_path.name
            sf.write(str(out_path), y, target_sr)
            n_ok += 1
        except Exception as e:
            print(f"   ⚠️ 归一化失败 {wav_path.name}: {e}")
    if n_ok and dest_dir != cleaned_dir:
        # 将 cleaned_metadata.txt 复制到 deduce48k，供后续拆分与训练使用
        meta_src = cleaned_dir / "cleaned_metadata.txt"
        if meta_src.exists():
            import shutil
            shutil.copy2(meta_src, dest_dir / "cleaned_metadata.txt")
    if n_ok:
        dest_hint = f" → {dest_dir}" if dest_dir != cleaned_dir else ""
        print(f"   ✅ 48K 单声道+{'裁剪静音+' if do_trim else ''}{'降噪' if do_denoise else ''}: 已处理 {n_ok} 个 wav{dest_hint}")


def clean_text_for_tts(text):
    """
    文本清洗：统一标点、空格与特殊符号，便于 TTS 模型学习。
    - 去除首尾空白
    - 全角空格转半角，连续空白合并为单个空格
    - 去除控制字符、零宽字符
    - 中文标点保留（，。？！等），仅规范化空白
    """
    if not text or not isinstance(text, str):
        return "" if text is None else str(text).strip()
    # 去除控制字符、零宽字符
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    text = re.sub(r"[\u200b-\u200d\ufeff]", "", text)
    # 全角空格 -> 半角
    text = text.replace("\u3000", " ")
    # 首尾去空白
    text = text.strip()
    # 连续空白（含 \t \n）合并为单个空格
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ==================== 音频检测类 ====================
class AudioChecker:
    """音频质量检测类"""
    
    @staticmethod
    def check_duration(audio_path):
        """检测音频时长"""
        try:
            import wave
            with wave.open(str(audio_path), 'rb') as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                duration = frames / float(rate)
                return duration
        except Exception as e:
            return 0
    
    @staticmethod
    def check_clipping(audio_path):
        """检测音频削波"""
        try:
            import wave
            import audioop
            with wave.open(str(audio_path), 'rb') as wf:
                frames = wf.readframes(wf.getnframes())
                if not frames:
                    return False
                max_val = max(abs(int.from_bytes(frames[i:i+2], 'little', signed=True)) 
                             for i in range(0, len(frames), 2) if i+2 <= len(frames))
                return max_val > CleanConfig.CLIPPING_THRESHOLD
        except:
            return False
    
    @staticmethod
    def check_silence(audio_path):
        """检测静音比例"""
        try:
            import wave
            with wave.open(str(audio_path), 'rb') as wf:
                frames = wf.readframes(wf.getnframes())
                if not frames:
                    return 1.0
                silent_frames = sum(1 for i in range(0, len(frames), 2) 
                                   if i+2 <= len(frames) and 
                                   abs(int.from_bytes(frames[i:i+2], 'little', signed=True)) < CleanConfig.SILENCE_THRESHOLD)
                return silent_frames / (len(frames)/2)
        except:
            return 0.5
    
    @staticmethod
    def estimate_snr(audio_path):
        """估算信噪比"""
        try:
            import wave
            import audioop
            with wave.open(str(audio_path), 'rb') as wf:
                frames = wf.readframes(wf.getnframes())
                if not frames:
                    return 0
                rms = audioop.rms(frames, 2)
                # 简化的SNR估算
                return 20 * (rms / 32767) if rms > 0 else 0
        except:
            return 0


def _strip_punctuation_for_tts(text):
    """去掉标点符号，发给 trainer 的文本不含标点（中英文标点均去除）。"""
    if not text or not isinstance(text, str):
        return (text or "").strip()
    import re
    # 中英文标点及常见符号（不去空格，仅去标点）
    punct = r'[。，、；：？！…—·""''（）《》【】.,;:?!\'\"\-\(\)\[\]]+'
    s = re.sub(punct, "", text)
    return s.strip() if s else ""


def _merge_short_items(items_with_duration, max_merge_count=2, gap_seconds=0.3):
    """
    合并 0.5-3 秒的短音频，一次最多合并 max_merge_count 个。
    
    Args:
        items_with_duration: [(item, duration), ...] 已筛选的短音频列表
        max_merge_count: 每次最多合并几个音频（默认2个）
        gap_seconds: 合并时音频间的静音间隔（秒）
    
    Returns:
        合并后的新item列表，未合并的item也会保留
    """
    if not items_with_duration:
        return []
    
    # 按原始顺序排序
    sorted_items = sorted(items_with_duration, key=lambda x: x[0].get('audio_file', ''))
    
    merged_results = []
    i = 0
    merge_id = 0
    
    while i < len(sorted_items):
        current_item, current_dur = sorted_items[i]
        
        # 检查能否与后面的item合并（最多合并max_merge_count-1个额外item）
        candidates = [(current_item, current_dur)]
        total_duration = current_dur
        j = i + 1
        
        # 尝试添加更多item（最多到max_merge_count个），合并后总时长必须在 MERGE_TARGET_MIN~MERGE_TARGET_MAX（3~5秒）
        merge_target_min = getattr(CleanConfig, 'MERGE_TARGET_MIN', 3.0)
        merge_target_max = getattr(CleanConfig, 'MERGE_TARGET_MAX', 5.0)
        while j < len(sorted_items) and len(candidates) < max_merge_count:
            next_item, next_dur = sorted_items[j]
            potential_total = total_duration + next_dur + gap_seconds
            if potential_total <= merge_target_max:
                candidates.append((next_item, next_dur))
                total_duration = potential_total
                j += 1
            else:
                break
        # 合并后总时长（含间隔）必须在 [merge_target_min, merge_target_max] 之间
        actual_merged_dur = total_duration
        if len(candidates) >= 2 and (actual_merged_dur < merge_target_min or actual_merged_dur > merge_target_max):
            # 不满足 3-5 秒，不合并，保留为单个
            candidates = [(current_item, current_dur)]
            total_duration = current_dur
            j = i + 1
        
        if len(candidates) >= 2:
            # 需要合并多个 item
            base_item = candidates[0][0]
            stem = Path(base_item['audio_file']).stem
            merged_item = {
                'audio_file': f"{stem}_merged{merge_id}.wav",
                'text': ' '.join([c[0].get('text', '') for c in candidates]),
                '_is_merged': True,
                '_merge_sources': [c[0]['audio_file'] for c in candidates],
                '_merge_durations': [c[1] for c in candidates],
                '_merge_gap': gap_seconds,
                '_output_stem': f"{stem}_merged{merge_id}",
            }
            merged_results.append(merged_item)
            merge_id += 1
            i = j  # 跳过已合并的items
        else:
            # 无法合并，保留原item
            merged_results.append(current_item)
            i += 1
    
    return merged_results


def _merge_audio_files(input_paths, output_path, gap_seconds=0.3, sample_rate=48000):
    """
    合并多个音频文件，在中间插入静音间隔。
    为减少依赖，使用 wave + numpy 实现。

    Args:
        input_paths: 输入音频文件路径列表
        output_path: 输出文件路径
        gap_seconds: 音频间的静音间隔
        sample_rate: 采样率
    """
    try:
        import wave
        import numpy as _np

        waves = []
        for path in input_paths:
            path = Path(path)
            if not path.exists():
                continue
            with wave.open(str(path), "rb") as wf:
                sr = wf.getframerate()
                n_channels = wf.getnchannels()
                n_frames = wf.getnframes()
                audio_bytes = wf.readframes(n_frames)
            if sr <= 0:
                sr = sample_rate
            if sr != sample_rate:
                # 采样率不一致时简单跳过该段，避免重采样复杂度
                print(f"  ⚠️ 采样率不一致，跳过合并源: {path}")
                continue
            wav = _np.frombuffer(audio_bytes, dtype=_np.int16)
            if n_channels > 1:
                wav = wav.reshape(-1, n_channels).mean(axis=1).astype(_np.int16)
            waves.append(wav)

        if not waves:
            return False

        gap_samples = int(gap_seconds * sample_rate)
        silence = _np.zeros(gap_samples, dtype=_np.int16)

        merged_parts = []
        for idx, audio in enumerate(waves):
            merged_parts.append(audio)
            if idx < len(waves) - 1:
                merged_parts.append(silence)

        merged = _np.concatenate(merged_parts)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(merged.tobytes())
        return True
    except Exception as e:
        print(f"  ⚠️ 音频合并失败: {e}")
        return False


def _split_long_audio_by_asr_timestamps(
    audio_path,
    alignment_path,
    output_dir,
    stem_base,
    target_min_sec=1.5,
    target_max_sec=6.0,
    sample_rate=48000,
):
    """
    根据 ASR 时间戳（ali paraformer-large 等输出的字级对齐）将长音频切分为多段，
    每段时长在 [target_min_sec, target_max_sec] 之间（默认 1.5-6 秒）。
    对齐文件格式：每行 "字符\\t开始秒\\t结束秒"。

    Returns:
        [(wav_name, text), ...] 或 None（对齐无效或读取失败时）
    """
    alignment_path = Path(alignment_path)
    if not alignment_path.exists():
        return None
    try:
        lines = alignment_path.read_text(encoding="utf-8").strip().splitlines()
    except Exception:
        return None
    # 解析 (char, start_sec, end_sec)
    entries = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t", 2)
        if len(parts) < 3:
            continue
        try:
            start_sec = float(parts[1])
            end_sec = float(parts[2])
        except ValueError:
            continue
        entries.append((parts[0], start_sec, end_sec))
    if not entries:
        return None
    # 按字边界分组：每段 1.5-6 秒
    segments = []  # [(start_sec, end_sec, text), ...]
    seg_start = entries[0][1]
    seg_end = entries[0][2]
    seg_chars = [entries[0][0]]
    for i in range(1, len(entries)):
        char, s, e = entries[i]
        new_end = e
        new_dur = new_end - seg_start
        if new_dur <= target_max_sec:
            seg_end = new_end
            seg_chars.append(char)
        else:
            if seg_end - seg_start >= target_min_sec:
                segments.append((seg_start, seg_end, "".join(seg_chars)))
            seg_start = s
            seg_end = e
            seg_chars = [char]
    if seg_end - seg_start >= target_min_sec:
        segments.append((seg_start, seg_end, "".join(seg_chars)))
    if not segments:
        return None
    # 读取音频并按段写入 wav
    audio_path = Path(audio_path)
    if not audio_path.exists():
        return None
    try:
        import wave
        import numpy as _np
    except Exception:
        return None
    with wave.open(str(audio_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        nframes = wf.getnframes()
        data = wf.readframes(nframes)
    if sr <= 0:
        sr = sample_rate
    wav = _np.frombuffer(data, dtype=_np.int16)
    if nch > 1:
        wav = wav.reshape(-1, nch).mean(axis=1).astype(_np.int16)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for idx, (start_sec, end_sec, text) in enumerate(segments):
        start_samp = int(start_sec * sr)
        end_samp = int(end_sec * sr)
        start_samp = max(0, min(start_samp, len(wav)))
        end_samp = max(start_samp + 1, min(end_samp, len(wav)))
        chunk = wav[start_samp:end_samp]
        out_stem = f"{stem_base}_part{idx}"
        out_path = output_dir / f"{out_stem}.wav"
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(chunk.tobytes())
        results.append((f"{out_stem}.wav", (text or "啊").strip()))
    return results


def _split_long_audio_by_duration(audio_path, text, duration, output_dir, stem_base, chunk_duration=None, sample_rate=48000):
    """
    仅按时长将长音频切分为多段（不依赖 ASR 时间戳），文本按时长比例均分到各段。
    用于无 ASR 对齐时的长音频处理；每段时长不超过 chunk_duration。

    Returns:
        [(output_stem.wav, text_chunk), ...]，即写入 cleaned_audio 后的 (文件名, 文本) 列表
    """
    chunk_duration = chunk_duration or CleanConfig.SPLIT_TARGET_MAX
    if duration <= chunk_duration:
        return []
    try:
        import wave
        import numpy as _np
    except Exception:
        return []
    audio_path = Path(audio_path)
    if not audio_path.exists():
        return []
    with wave.open(str(audio_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        n_frames = wf.getnframes()
        audio_bytes = wf.readframes(n_frames)
    if sr <= 0:
        sr = sample_rate
    sample_rate = sr
    wav = _np.frombuffer(audio_bytes, dtype=_np.int16)
    if n_channels > 1:
        wav = wav.reshape(-1, n_channels).mean(axis=1).astype(_np.int16)

    total_samples = len(wav)
    if total_samples == 0:
        return []
    n_chunks = max(2, int(math.ceil(duration / chunk_duration)))
    chunk_len_samp = max(1, total_samples // n_chunks)
    chars = list(text) if text else []
    n_char = len(chars)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for i in range(n_chunks):
        start_samp = i * chunk_len_samp
        end_samp = total_samples if i == n_chunks - 1 else (i + 1) * chunk_len_samp
        chunk_wav = wav[start_samp:end_samp]
        out_stem = f"{stem_base}_part{i}"
        out_path = output_dir / f"{out_stem}.wav"
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(chunk_wav.tobytes())
        # 文本按比例均分
        if n_char > 0:
            c0 = (i * n_char) // n_chunks
            c1 = n_char if i == n_chunks - 1 else ((i + 1) * n_char) // n_chunks
            text_chunk = "".join(chars[c0:c1]).strip() or "啊"
        else:
            text_chunk = "啊"
        results.append((f"{out_stem}.wav", text_chunk))
    return results


class DataCleaner:
    """数据清洗主类 - 按时长与文本质量筛选，无 ASR/时间戳，无降噪/语速/语调校正"""

    def __init__(self, input_dir, meta_file, asr_alignment_dir=None):
        # TTS.utils.audio.AudioProcessor 参数（用于 trim_silence / stft 等）
        tts_audio_config = {
            "sample_rate": 48000,
            "resample": True,
            "do_trim_silence": False,
            "trim_db": 60,
            "mel_fmin": 80.0,
            "mel_fmax": 12000.0,
            "fft_size": 1024,
            "hop_length": 600,
            "win_length": 1024,
            "num_mels": 80,
        }

        self.input_dir = Path(input_dir)
        self.meta_file = self.input_dir / meta_file
        self.output_dir = self.input_dir / CleanConfig.CLEANED_SUBDIR
        self.backup_dir = self.input_dir / CleanConfig.BACKUP_SUBDIR
        self.stats = defaultdict(int)
        self.detailed_records = []
        self.checker = AudioChecker()
        self.tts_ap = TTSAudioProcessor(**tts_audio_config) if TTSAudioProcessor else None
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _count_chinese_chars(self, text):
        chinese_pattern = re.compile(r'[\u4e00-\u9fff]')
        return len(chinese_pattern.findall(text))

    def _backup_original(self):
        if self.backup_dir.exists():
            return
        print(f"📦 备份原始数据到: {self.backup_dir}")
        self.backup_dir.mkdir(exist_ok=True)
        if self.meta_file.exists():
            shutil.copy2(self.meta_file, self.backup_dir / self.meta_file.name)

    def _load_metadata(self):
        metadata = []
        if not self.meta_file.exists():
            print(f"⚠️ 标注文件不存在: {self.meta_file}")
            return metadata
        with open(self.meta_file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = [p.strip() for p in line.split('|')]
                if len(parts) >= 2:
                    # 支持 path|text 或 path|speaker|text；文本做统一清洗后用于训练
                    audio_file = parts[0]
                    text = clean_text_for_tts(parts[-1])
                    if not audio_file.lower().endswith('.wav'):
                        audio_file = audio_file + '.wav'
                    metadata.append({'audio_file': audio_file, 'text': text})
        return metadata

    def _check_audio_quality_with_details(self, item):
        """按时长与文本质量筛选，不使用 ASR/时间戳。"""
        is_split = item.get('_is_split', False)
        if is_split:
            audio_path = self.input_dir / item['_source_audio']
            duration = item['_split_end'] - item['_split_start']
        else:
            audio_path = self.input_dir / item['audio_file']
            duration = 0.0
        text = item.get('text', '')
        record = {
            'filename': item['audio_file'], 'text': text, 'chinese_chars': self._count_chinese_chars(text),
            'duration': 0, 'status': 'unknown', 'fail_reason': '', 'clipping_detected': False,
            'silence_ratio': 0, 'snr_db': 0, 'processed': False, 'output_file': '',
        }
        if not audio_path.exists():
            record['status'] = 'failed'
            record['fail_reason'] = '文件不存在'
            self.stats['file_not_found'] += 1
            return None, record
        if not is_split:
            duration = self.checker.check_duration(audio_path)
        record['duration'] = round(duration, 2)
        record['ts_duration'] = record['duration']
        if duration < CleanConfig.MIN_DURATION:
            self.stats['too_short'] += 1
            record['status'] = 'filtered'
            record['fail_reason'] = f'时长过短({duration:.2f}s < {CleanConfig.MIN_DURATION}s)'
            return None, record
        if not is_split and duration > CleanConfig.MAX_DURATION:
            self.stats['too_long'] += 1
            record['status'] = 'filtered'
            record['fail_reason'] = f'时长过长({duration:.2f}s > {CleanConfig.MAX_DURATION}s)'
            return None, record
        if CleanConfig.MIN_CHINESE_CHARS > 0 and record['chinese_chars'] < CleanConfig.MIN_CHINESE_CHARS:
            self.stats['skipped_chinese'] += 1
            record['status'] = 'filtered'
            record['fail_reason'] = f'中文字符不足({record["chinese_chars"]} < {CleanConfig.MIN_CHINESE_CHARS})'
            return None, record
        chinese_count = record['chinese_chars']
        if chinese_count > 0:
            check_dur = duration
            expected_min = chinese_count * CleanConfig.DURATION_PER_CHAR_MIN
            expected_max = chinese_count * CleanConfig.DURATION_PER_CHAR_MAX
            r = CleanConfig.ALIGN_STRICT_RATIO
            if check_dur < expected_min * r or check_dur > expected_max / r:
                self.stats['misaligned'] = self.stats.get('misaligned', 0) + 1
                record['status'] = 'filtered'
                record['fail_reason'] = (
                    f'时长与文本长度不匹配: {check_dur:.2f}s, 约{chinese_count}字预期{expected_min:.2f}-{expected_max:.2f}s'
                )
                return None, record
        record['clipping_detected'] = self.checker.check_clipping(audio_path)
        if record['clipping_detected']:
            self.stats['clipping'] += 1
        record['silence_ratio'] = round(self.checker.check_silence(audio_path) * 100, 2)
        record['snr_db'] = round(self.checker.estimate_snr(audio_path), 2)
        record['status'] = 'passed'
        return item, record

    def _process_audio_with_record(self, item, record):
        is_split = item.get('_is_split', False)
        is_merged = item.get('_is_merged', False)
        
        if is_merged:
            # 处理合并音频：合并多个源音频文件
            source_files = item.get('_merge_sources', [])
            input_paths = [self.input_dir / f for f in source_files]
            output_path = self.output_dir / Path(item['audio_file']).name
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sr = self.tts_ap.sample_rate if self.tts_ap else 48000
            
            # 使用合并函数合并音频
            success = _merge_audio_files(
                input_paths, 
                output_path, 
                gap_seconds=item.get('_merge_gap', CleanConfig.MERGE_GAP_SECONDS),
                sample_rate=sr
            )
            if success:
                record['trim_method'] = f"merged_{len(source_files)}_audio"
                record['processed'] = True
                record['output_file'] = str(output_path.relative_to(self.input_dir))
                record['duration'] = round(self.checker.check_duration(output_path), 2)
                return {'audio_file': str(output_path.relative_to(self.input_dir)), 'text': item['text']}
            else:
                self.stats['processing_failed'] += 1
                record['status'] = 'failed'
                record['fail_reason'] = '合并音频失败'
                return None
        
        if is_split:
            input_path = self.input_dir / item['_source_audio']
        else:
            input_path = self.input_dir / item['audio_file']
        output_path = self.output_dir / Path(item['audio_file']).name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        success = False
        try:
            shutil.copy2(input_path, output_path)
            success = True
            record['trim_method'] = 'copy_original'
        except Exception as e:
            print(f"  ⚠️ 复制失败: {e}")

        if success and output_path.exists():
            record['processed'] = True
            record['output_file'] = str(output_path.relative_to(self.input_dir))
            record['duration'] = round(self.checker.check_duration(output_path), 2)
            return {'audio_file': str(output_path.relative_to(self.input_dir)), 'text': item['text']}

        self.stats['processing_failed'] += 1
        record['status'] = 'failed'
        record['fail_reason'] = '处理失败'
        return None

    def _limit_samples(self, items):
        if CleanConfig.MAX_SAMPLES <= 0 or len(items) <= CleanConfig.MAX_SAMPLES:
            return items
        import random
        random.seed(42)
        return random.sample(items, CleanConfig.MAX_SAMPLES)

    def _generate_cleaned_metadata(self, cleaned_items):
        output_meta = self.output_dir / "cleaned_metadata.txt"
        with open(output_meta, 'w', encoding='utf-8') as f:
            for item in cleaned_items:
                text = _strip_punctuation_for_tts(item.get('text', '') or '')
                f.write(f"{item['audio_file']}|{text}\n")
        return output_meta

    def _normalize_cleaned_audio_48k_mono_denoise_trim(self):
        """清洗完成后：48K 单声道+降噪+裁剪静音，结果写入 segments/deduce48k，训练时使用 deduce48k。"""
        if not getattr(CleanConfig, 'ENFORCE_48K_MONO_AFTER_CLEAN', True):
            return
        deduce48k = self.input_dir / getattr(CleanConfig, 'DEDUCED_48K_SUBDIR', 'deduce48k')
        _run_normalize_cleaned_audio_dir(
            self.output_dir,
            enforce=True,
            do_trim=getattr(CleanConfig, 'TRIM_SILENCE_AFTER_CLEAN', True) and getattr(CleanConfig, 'TRIM_SILENCE_TOP_DB', 25) > 0,
            do_denoise=getattr(CleanConfig, 'ENABLE_DENOISE', True),
            out_dir=deduce48k,
        )

    def _export_noalign_records(self):
        """将无 ASR 时间戳的样本导出到 segments/noalign/，不参与训练。"""
        NOALIGN_REASONS = ('无 ASR 时间戳文件', 'ASR 对齐为空（无拼音匹配，不输出音频）')
        no_ts_records = [r for r in self.detailed_records if r.get('fail_reason') in NOALIGN_REASONS]
        if not no_ts_records:
            return 0, self.input_dir / "noalign"
        noalign_dir = self.input_dir / "noalign"
        noalign_dir.mkdir(parents=True, exist_ok=True)
        meta_lines = []
        used_stems = set()
        for r in no_ts_records:
            src = Path(r.get('filename', ''))
            if not src.is_absolute():
                src = self.input_dir / src
            if not src.exists():
                continue
            stem = src.stem
            base = stem
            idx = 0
            while stem in used_stems:
                idx += 1
                stem = f"{base}_noalign_{idx}"
            used_stems.add(stem)
            dst = noalign_dir / f"{stem}.wav"
            try:
                shutil.copy2(src, dst)
            except Exception as e:
                print(f"  ⚠️ 复制到 noalign 失败 {src.name}: {e}")
                continue
            text = (r.get('text') or '').strip().replace('\n', ' ').replace('|', '｜')
            meta_lines.append(f"{stem}|speak01|{text}")
        if meta_lines:
            (noalign_dir / "meta_noalign.txt").write_text("\n".join(meta_lines), encoding="utf-8")
        return len(meta_lines), noalign_dir

    def _generate_excel_report(self):
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Font, PatternFill, Alignment
        except ImportError:
            # 使用国内镜像尝试安装（子进程内禁用代理，避免 ProxyError）
            mirror = "https://pypi.tuna.tsinghua.edu.cn/simple"
            print(f"⚠️ openpyxl 未安装，正在使用国内镜像安装: {mirror}")
            try:
                env = os.environ.copy()
                for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
                    env.pop(key, None)
                subprocess.run(
                    [sys.executable, "-m", "pip", "install", "openpyxl", "-i", mirror, "-q", "--trusted-host", "pypi.tuna.tsinghua.edu.cn"],
                    check=True,
                    timeout=120,
                    env=env,
                )
                from openpyxl import Workbook
                from openpyxl.styles import Font, PatternFill, Alignment
                print("✅ openpyxl 安装成功，继续生成 Excel 报告")
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ImportError) as e:
                print(f"⚠️ 安装失败或仍无法导入，跳过 Excel 报告: {e}")
                return None
        excel_path = self.input_dir / f"cleaning_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        wb = Workbook()
        ws_summary = wb.active
        ws_summary.title = "处理摘要"
        header_font = Font(bold=True, size=12, color="FFFFFF")
        header_fill = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
        title_font = Font(bold=True, size=14)
        ws_summary['A1'] = "🧹 音频数据清洗报告"
        ws_summary['A1'].font = Font(bold=True, size=16)
        ws_summary.merge_cells('A1:E1')
        ws_summary['A3'] = "生成时间:"
        ws_summary['B3'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        ws_summary['A4'] = "输入目录:"
        ws_summary['B4'] = str(self.input_dir)
        ws_summary['A5'] = "输出目录:"
        ws_summary['B5'] = str(self.output_dir)
        ws_summary['A7'] = "📊 统计摘要"
        ws_summary['A7'].font = title_font
        summary_headers = ['项目', '数量', '占比']
        for col, header in enumerate(summary_headers, 1):
            cell = ws_summary.cell(row=8, column=col, value=header)
            cell.font = header_font
            cell.fill = header_fill
        total = self.stats['total']
        kept = len([r for r in self.detailed_records if r['processed']])
        filtered = len([r for r in self.detailed_records if r['status'] == 'filtered'])
        failed = len([r for r in self.detailed_records if r['status'] == 'failed'])
        summary_data = [
            ['总样本数', total, '100%'],
            ['保留样本', kept, f'{kept/total*100:.1f}%' if total > 0 else '0%'],
            ['过滤样本', filtered, f'{filtered/total*100:.1f}%' if total > 0 else '0%'],
            ['处理失败', failed, f'{failed/total*100:.1f}%' if total > 0 else '0%'],
            ['', '', ''], ['【过滤原因详情】', '', ''],
            ['时长过短(<1.5s)', self.stats['too_short'], ''],
            ['时长过长(>7.0s)', self.stats['too_long'], ''],
            ['中文不足', self.stats['skipped_chinese'], ''],
            ['时长与文本未对齐', self.stats.get('misaligned', 0), ''],
            ['文件不存在', self.stats['file_not_found'], ''],
            ['处理失败', self.stats['processing_failed'], ''],
        ]
        for row_idx, row_data in enumerate(summary_data, start=9):
            for col_idx, value in enumerate(row_data, start=1):
                ws_summary.cell(row=row_idx, column=col_idx, value=value)
        ws_summary['A22'] = "⚙️ 配置参数"
        ws_summary['A22'].font = title_font
        config_data = [
            ['最小时长', f'{CleanConfig.MIN_DURATION}s'], ['最大时长', f'{CleanConfig.MAX_DURATION}s'],
            ['最少中文字符', CleanConfig.MIN_CHINESE_CHARS],
            ['最大样本数', CleanConfig.MAX_SAMPLES if CleanConfig.MAX_SAMPLES > 0 else '无限制'],
            ['目标响度', f'{CleanConfig.TARGET_DB}dB'], ['削波阈值', CleanConfig.CLIPPING_THRESHOLD],
            ['静音阈值', CleanConfig.SILENCE_THRESHOLD],
            ['限幅(消除尖波)', f'alimiter limit={getattr(CleanConfig, "ALIMITER_LIMIT", 0.99)}'],
            ['高通(去电流声/底噪)', f'{getattr(CleanConfig, "HIGHPASS_HZ", 80)}Hz'],
            ['FFT降噪(底噪)', '开启' if getattr(CleanConfig, 'ENABLE_DENOISE', True) else '关闭'],
            ['时长-文本对齐(每字)', f'{getattr(CleanConfig, "DURATION_PER_CHAR_MIN", 0.12)}~{getattr(CleanConfig, "DURATION_PER_CHAR_MAX", 0.35)}s'],
        ]
        for row_idx, (key, value) in enumerate(config_data, start=23):
            ws_summary.cell(row=row_idx, column=1, value=key)
            ws_summary.cell(row=row_idx, column=2, value=value)
        ws_summary.column_dimensions['A'].width = 25
        ws_summary.column_dimensions['B'].width = 15
        ws_summary.column_dimensions['C'].width = 10
        ws_detail = wb.create_sheet("详细记录")
        df = pd.DataFrame(self.detailed_records)
        column_mapping = {
            'filename': '文件名', 'text': '文本内容', 'chinese_chars': '中文字符数', 'duration': '时长(秒)',
            'status': '处理状态', 'fail_reason': '失败原因', 'clipping_detected': '削波检测',
            'silence_ratio': '静音比例(%)', 'snr_db': '信噪比(dB)', 'processed': '是否处理', 'output_file': '输出文件'
        }
        df = df[[col for col in column_mapping.keys() if col in df.columns]]
        df.rename(columns=column_mapping, inplace=True)
        for r_idx, row in enumerate(df.values, 2):
            for c_idx, value in enumerate(row, 1):
                ws_detail.cell(row=r_idx, column=c_idx, value=value)
        for c_idx, header in enumerate(df.columns, 1):
            cell = ws_detail.cell(row=1, column=c_idx, value=header)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal='center')
        for column in ws_detail.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    max_length = max(max_length, len(str(cell.value)))
                except Exception:
                    pass
            ws_detail.column_dimensions[column_letter].width = min(max_length + 2, 60)
        ws_kept = wb.create_sheet("保留样本")
        kept_records = [r for r in self.detailed_records if r['processed']]
        if kept_records:
            df_kept = pd.DataFrame(kept_records)
            df_kept = df_kept[['filename', 'text', 'chinese_chars', 'duration', 'output_file']]
            df_kept.rename(columns={'filename': '文件名', 'text': '文本内容', 'chinese_chars': '中文字符数', 'duration': '时长(秒)', 'output_file': '输出路径'}, inplace=True)
            for r_idx, row in enumerate(df_kept.values, 2):
                for c_idx, value in enumerate(row, 1):
                    ws_kept.cell(row=r_idx, column=c_idx, value=value)
            for c_idx, header in enumerate(df_kept.columns, 1):
                cell = ws_kept.cell(row=1, column=c_idx, value=header)
                cell.font = header_font
                cell.fill = header_fill
        for column in ws_kept.columns:
            max_length = 0
            column_letter = column[0].column_letter
            for cell in column:
                try:
                    max_length = max(max_length, len(str(cell.value)))
                except Exception:
                    pass
            ws_kept.column_dimensions[column_letter].width = min(max_length + 2, 60)
        # 失败/过滤记录：仅保存未通过或处理失败的记录
        failed_records = [r for r in self.detailed_records if r.get('status') in ('filtered', 'failed') or not r.get('processed', False)]
        ws_failed = wb.create_sheet("失败与过滤记录")
        if failed_records:
            df_failed = pd.DataFrame(failed_records)
            fail_columns = ['filename', 'text', 'chinese_chars', 'duration', 'status', 'fail_reason', 'clipping_detected', 'silence_ratio', 'snr_db']
            df_failed = df_failed[[c for c in fail_columns if c in df_failed.columns]]
            df_failed.rename(columns={
                'filename': '文件名', 'text': '文本内容', 'chinese_chars': '中文字符数', 'duration': '时长(秒)',
                'status': '处理状态', 'fail_reason': '失败/过滤原因', 'clipping_detected': '削波检测',
                'silence_ratio': '静音比例(%)', 'snr_db': '信噪比(dB)'
            }, inplace=True)
            for r_idx, row in enumerate(df_failed.values, 2):
                for c_idx, value in enumerate(row, 1):
                    ws_failed.cell(row=r_idx, column=c_idx, value=value)
            for c_idx, header in enumerate(df_failed.columns, 1):
                cell = ws_failed.cell(row=1, column=c_idx, value=header)
                cell.font = header_font
                cell.fill = header_fill
            for column in ws_failed.columns:
                max_length = 0
                column_letter = column[0].column_letter
                for cell in column:
                    try:
                        max_length = max(max_length, len(str(cell.value)))
                    except Exception:
                        pass
                ws_failed.column_dimensions[column_letter].width = min(max_length + 2, 60)
        else:
            ws_failed.cell(row=1, column=1, value="无失败或过滤记录")
        wb.save(excel_path)
        print(f"📊 Excel报告已生成: {excel_path}")
        return str(excel_path)

    def run(self, asr_resume_from=0):
        """执行数据清洗（无 ASR/时间戳）。"""
        print("=" * 70)
        print("🧹 开始数据清洗流程")
        print("=" * 70)
        self._backup_original()
        metadata = self._load_metadata()
        self.stats['total'] = len(metadata)
        print(f"📁 加载了 {len(metadata)} 条标注记录")
        if len(metadata) < DATASET_SIZE_TARGET:
            print(f"   💡 当前数据来自 segments/{self.meta_file.name} 的行数。若要训练 {DATASET_SIZE_TARGET} 条，请在该文件中放入至少 {DATASET_SIZE_TARGET} 行（stem|speak01|文本），并保证 segments/ 或 segments/wavs/ 下有对应 .wav")
        expanded_metadata = []
        intloop = 0
        for item in metadata:
            if intloop > LOOPMAX:
                break
            intloop += 1
            expanded_metadata.append(item)
        print(f"✂️ 长样本切分: 原 {len(metadata)} 条 → 展开后 {len(expanded_metadata)} 条")   
        metadata = expanded_metadata
        passed_items = []
        intloop=0
        for item in metadata:
            if intloop>LOOPMAX:
                break
            intloop+=1
            result, record = self._check_audio_quality_with_details(item)
            self.detailed_records.append(record)
            if result:
                passed_items.append((result, record))
            else:
                self.stats['failed'] += 1
        print(f"🔍 质量筛选: {len(passed_items)}/{len(metadata)} 通过初步筛选")
        passed_items = self._limit_samples(passed_items)
        
        # 短音频合并：将 0.5-3 秒的音频合并（一次最多 MERGE_MAX_COUNT 个）
        if CleanConfig.MERGE_SHORT_ENABLED:
            short_items = []
            normal_items = []
            for item, record in passed_items:
                dur = record.get('duration', 0)
                if CleanConfig.MERGE_SHORT_MIN <= dur <= CleanConfig.MERGE_SHORT_MAX:
                    short_items.append((item, dur))
                else:
                    normal_items.append((item, record))
            
            if len(short_items) >= 2:
                print(f"🔗 短音频合并: 发现 {len(short_items)} 条 0.5-3 秒音频，尝试合并（合并后 3-5 秒，最多{CleanConfig.MERGE_MAX_COUNT}个/组）...")
                merged_items = _merge_short_items(
                    short_items, 
                    max_merge_count=CleanConfig.MERGE_MAX_COUNT,
                    gap_seconds=CleanConfig.MERGE_GAP_SECONDS
                )
                # 重建passed_items：合并后的items + 普通items
                # 为合并后的item创建对应的record
                new_passed_items = list[Any](normal_items)  # 保留正常时长的items
                for merged_item in merged_items:
                    if merged_item.get('_is_merged'):
                        # 为合并的item创建新的record
                        merged_record = {
                            'filename': merged_item['audio_file'],
                            'text': merged_item['text'],
                            'duration': sum(merged_item['_merge_durations']) + (len(merged_item['_merge_durations']) - 1) * CleanConfig.MERGE_GAP_SECONDS,
                            'status': 'passed',
                            'chinese_chars': len(re.findall(r'[\u4e00-\u9fff]', merged_item['text'])),
                            'processed': False,
                            'ts_path': None,
                        }
                        new_passed_items.append((merged_item, merged_record))
                    else:
                        # 未合并的短音频，找到原始record
                        for item, record in passed_items:
                            if item['audio_file'] == merged_item['audio_file']:
                                new_passed_items.append((item, record))
                                break
                passed_items = new_passed_items
                n_merged = sum(1 for it, _ in passed_items if it.get('_is_merged'))
                print(f"✅ 合并完成: 生成 {n_merged} 条合并音频")
        
        cleaned_items = []
        intloop=0
        for item, record in passed_items:
            if intloop>LOOPMAX:
                break
            intloop+=1
            result = self._process_audio_with_record(item, record)
            if result:
                cleaned_items.append(result)
        cleaned_meta_path = self._generate_cleaned_metadata(cleaned_items)
        self._normalize_cleaned_audio_48k_mono_denoise_trim()
        excel_path = self._generate_excel_report()
        noalign_count, noalign_dir = self._export_noalign_records()
        print("=" * 70)
        print(f"✅ 清洗完成: {len(cleaned_items)}/{len(metadata)} 保留")
        if len(cleaned_items) < CleanConfig.MIN_SAMPLES_TARGET:
            print(f"⚠️ 样本数 {len(cleaned_items)} < 目标 {CleanConfig.MIN_SAMPLES_TARGET}，建议补充数据源")
        else:
            print(f"📊 样本数 {len(cleaned_items)} ≥ 目标 {CleanConfig.MIN_SAMPLES_TARGET}")
        print(f"📄 清洗后标注: {cleaned_meta_path}")
        if noalign_count > 0:
            print(f"📁 未对齐音频已导出: {noalign_dir}（meta_noalign.txt + 对应 wav）")
        print("=" * 70)
        return {
            'output_dir': str(self.output_dir),
            'cleaned_meta': str(cleaned_meta_path),
            'excel_report': excel_path,
            'total': len(metadata),
            'kept': len(cleaned_items),
            'noalign_count': noalign_count,
            'noalign_dir': str(noalign_dir) if noalign_count else None,
        }


# ==================== 从 labels 构建数据集（本文件自包含，不调用其他代码文件）====================
def _label_count_chinese_chars(text):
    if not text or not isinstance(text, str):
        return 0
    return len(re.findall(r"[\u4e00-\u9fff]", text))


def _find_mp3_for_basename(basename, downloads_dir):
    """根据标注文件名找 downloads 下同名音频。
    支持：① 无空格 stem 与「数字+空格+其余」变体（如 157xxx → 157 xxx）；
    ② （上）/（下）等由 stem 完整匹配区分，如 157寂寞人妻彻底沉沦（上）--小烟.txt 只匹配 157 寂寞人妻彻底沉沦（上）--小烟.mp3；
    ③ label 文件名末尾带 mp3 后缀的情况（如 29被胁迫的女老师--小烟mp3.txt → 29 被胁迫的女老师--小烟.mp3）；
    ④ 递归搜索子目录。"""
    downloads_dir = Path(downloads_dir)
    candidates = []
    
    # 处理 label 文件名末尾带 mp3 后缀的情况（如 29被胁迫的女老师--小烟mp3.txt）
    clean_basename = basename
    if basename.lower().endswith("mp3"):
        clean_basename = basename[:-3].rstrip()
    
    if clean_basename and clean_basename[0].isdigit():
        i = 0
        while i < len(clean_basename) and clean_basename[i].isdigit():
            i += 1
        if i < len(clean_basename):
            # 优先尝试「数字+空格+其余」，与 downloads 常见命名一致（如 157 寂寞人妻彻底沉沦（上）--小烟.mp3）
            candidates.append(clean_basename[:i] + " " + clean_basename[i:])
    candidates.append(clean_basename)
    candidates.append(basename)  # 也尝试原始 basename
    
    # 先在 downloads_dir 根目录查找
    for stem in candidates:
        for ext in (".mp3", ".wav", ".flac", ".m4a"):
            p = downloads_dir / (stem + ext)
            if p.exists():
                return p
    
    # 递归搜索子目录
    for stem in candidates:
        for ext in (".mp3", ".wav", ".flac", ".m4a"):
            for sub_dir in downloads_dir.iterdir():
                if sub_dir.is_dir():
                    p = sub_dir / (stem + ext)
                    if p.exists():
                        return p
    return None


def _parse_label_line(line):
    """解析一行标注：basename start_sec end_sec flag text。返回 (basename, start, end, flag, text) 或 None。"""
    line = line.strip()
    if not line:
        return None
    parts = line.split(None, 4)
    separator = "--小烟"
    if separator in line:
        end_index = line.find(separator) + len(separator)
        file_name = line[:end_index].strip()
        line = line.replace(file_name, file_name + " ")
        parts = line.split(None, 4)
    if len(parts) < 5:
        return None
    try:
        if len(parts) == 5:
            base = parts[0]
            start = float(parts[1].replace(",", ""))
            end = float(parts[2].replace(",", ""))
            speaker = parts[3]
            text = parts[4].strip()
        elif len(parts) == 4:
            base, start, end = parts[0], float(parts[1].replace(",", "")), float(parts[2].replace(",", ""))
            text = parts[3].strip()
            speaker = 0
        else:
            return None
    except (ValueError, IndexError):
        return None
    if not text or end <= start or end - start < 0.01:
        return None
    return (base, start, end, speaker, text)


def _check_data_quality():
    """检查原始标注数据质量，返回 (是否通过, 统计信息)。"""
    print("\n" + "=" * 60)
    print("📊 数据质量预检查")
    print("=" * 60)
    if not DATASET_LABELS.is_dir():
        print(f"❌ 标注目录不存在: {DATASET_LABELS}")
        return False, {}
    all_texts = []
    all_durations = []
    total_files = 0
    line_idx = 0
    for label_file in sorted(DATASET_LABELS.glob("*.txt")):
        total_files += 1
        with open(label_file, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line_idx += 1
                parsed = _parse_label_line(line)
                random_num = random.randint(0, 40)
                if random_num == 0:
                    print(f"第{total_files}个文件，第{line_idx}行: {parsed}")   
                if parsed:
                    base, start_sec, end_sec, speaker, text = parsed
                    all_texts.append(text)
                    all_durations.append(end_sec - start_sec)
    if not all_texts:
        print("❌ 没有找到任何有效标注数据")
        return False, {}
    lengths = [_label_count_chinese_chars(t) for t in all_texts]
    unique_texts = len(set(all_texts))
    total_texts = len(all_texts)
    diversity_ratio = unique_texts / total_texts
    from collections import Counter
    text_counts = Counter(all_texts)
    most_common = text_counts.most_common(5)
    print(f"\n📈 数据统计:")
    print(f"   标注文件数: {total_files}")
    print(f"   总样本数: {total_texts}")
    print(f"   唯一文本数: {unique_texts}")
    print(f"   多样性比例: {diversity_ratio:.1%}")
    print(f"\n📏 文本长度分布（中文字符）:")
    for i in range(1, 11):
        count = sum(1 for l in lengths if l == i)
        if count > 0:
            print(f"   {i}字: {count}条 ({count/len(lengths)*100:.1f}%)")
    long_count = sum(1 for l in lengths if l > 10)
    if long_count > 0:
        print(f"   >10字: {long_count}条")
    print(f"\n⏱️ 时长分布:")
    short_dur = sum(1 for d in all_durations if d < 1.5)
    mid_dur = sum(1 for d in all_durations if 1.5 <= d <= 7.0)
    long_dur = sum(1 for d in all_durations if d > 7.0)
    print(f"   <1.5s: {short_dur}条 ({short_dur/len(all_durations)*100:.1f}%)")
    print(f"   1.5-7s: {mid_dur}条 ({mid_dur/len(all_durations)*100:.1f}%)")
    print(f"   >7s: {long_dur}条 ({long_dur/len(all_durations)*100:.1f}%)")
    print(f"\n🔥 重复最多的文本 (Top 5):")
    for text, count in most_common:
        print(f"   \"{text}\" 出现 {count} 次")
    issues = []
    if diversity_ratio < 0.3:
        issues.append(f"多样性比例过低 ({diversity_ratio:.1%} < 30%)")
    if most_common and most_common[0][1] > total_texts * 0.1:
        issues.append(f"文本重复严重 (\"{most_common[0][0]}\" 出现 {most_common[0][1]} 次)")
    if sum(1 for l in lengths if l >= 1) < total_texts * 0.5:
        issues.append("有效文本(>=1字)占比过低")
    print("\n" + "=" * 60)
    if issues:
        print("⚠️ 数据质量问题:")
        for issue in issues:
            print(f"   - {issue}")
        print("=" * 60)
        return False, {"total": total_texts, "unique": unique_texts, "diversity": diversity_ratio, "issues": issues}
    print("✅ 数据质量检查通过")
    print("=" * 60)
    return True, {"total": total_texts, "unique": unique_texts, "diversity": diversity_ratio}


def _clean_moaning_text_for_labels(text):
    if not isinstance(text, str):
        text = str(text)
    text = text.replace("|", " ")
    text = re.sub(r'\s+', ' ', text).strip()
    return text if text else "啊"


def _soxr_available():
    """是否可用 SOXR 重采样（pip install soxr）。"""
    try:
        import soxr
        return True
    except ImportError:
        return False


def _light_clean_segment_for_build(wav_float: np.ndarray, sr: int, highpass_hz: float = 0, do_denoise: bool = False) -> np.ndarray:
    """对切条做可选高通 + 轻度降噪，减轻电流声/喘气声进训练集。返回 float32。"""
    out = wav_float.astype(np.float64)
    if highpass_hz > 0 and sr > 0:
        try:
            from scipy.signal import butter, filtfilt
            nyq = 0.5 * sr
            low = min(highpass_hz / nyq, 0.99)
            b, a = butter(4, low, btype="high")
            out = filtfilt(b, a, out)
        except Exception:
            pass
    if do_denoise and len(out) > 1024:
        try:
            import librosa
            S = librosa.stft(out, n_fft=1024, hop_length=384, win_length=1024)
            mag, phase = np.abs(S), np.angle(S)
            noise_mag = np.median(mag, axis=1, keepdims=True)
            denoised_mag = np.maximum(mag - 0.08 * noise_mag, 0)
            out = librosa.istft(denoised_mag * np.exp(1j * phase), hop_length=384, win_length=1024)
        except Exception:
            pass
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def _sox_cli_available():
    """是否已安装 sox 命令行（48k 流程重采样用 sox，不用 librosa）。"""
    try:
        subprocess.run(["sox", "--version"], capture_output=True, timeout=5)
        return True
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False


def _peak_normalize_db(wav: np.ndarray, target_db: float = -1.0) -> np.ndarray:
    """峰值归一化到 target_db（dB），避免爆音。"""
    if wav.size == 0:
        return wav
    peak = float(np.max(np.abs(wav)))
    if peak <= 1e-10:
        return wav
    target_linear = 10.0 ** (target_db / 20.0)
    return (wav / peak * target_linear).astype(np.float32)


def _resample_with_sox(input_path: str, output_path: str, target_sr: int = 48000) -> bool:
    """使用 sox 命令行重采样为 target_sr Hz、单声道、16bit。不用 librosa。"""
    try:
        subprocess.run(
            ["sox", str(input_path), "-r", str(target_sr), "-c", "1", "-b", "16", str(output_path)],
            check=True,
            capture_output=True,
            timeout=60,
        )
        return True
    except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired) as e:
        print(f"   ⚠️ sox 重采样失败 {input_path}: {e}")
        return False


def build_wavs_48k_from_labels(
    min_chinese: int = 1,
    min_duration: float = 1.0,
    max_duration: float = 12.0,
    max_samples: int = 0,
    force_rebuild: bool = False,
):
    """
    从 dataset/labels + dataset/downloads 生成 a48_trainer/segments：
    全部 WAV/单声道/16bit；44.1K 一律重采样到 48K，48K 音频直接另存为 48K wav；峰值归一化 -1dB。
    返回 (rows, segments_path)，segments 内含 wav、后续会写入 metadata.csv、train.csv、val.csv 等。
    """
    try:
        import soundfile as sf
    except ImportError:
        sf = None
    try:
        import librosa
    except ImportError:
        print("❌ 需要 librosa: pip install librosa")
        return [], WAVS_48K_DIR
    if not _sox_cli_available():
        print("❌ 48k 流程需 sox 命令行: apt-get install sox 或 conda install sox")
        return [], WAVS_48K_DIR
    labels_dir = DATASET_DIR / "labels"
    downloads_dir = DATASET_DIR / "downloads"
    if not labels_dir.is_dir() or not downloads_dir.is_dir():
        print(f"❌ 需要 {labels_dir} 与 {downloads_dir}")
        return [], WAVS_48K_DIR
    out_dir = WAVS_48K_DIR
    if force_rebuild and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # 已有 metadata 且未强制重建时直接复用，避免重复构建
    meta_csv = out_dir / "metadata.csv"
    if not force_rebuild and meta_csv.exists():
        rows = []
        for line in meta_csv.read_text(encoding="utf-8").strip().splitlines():
            parts = line.strip().split("|", 2)
            if len(parts) >= 3:
                stem, _, text = parts[0], parts[1], parts[2]
                wav_name = f"{stem}.wav"
                if (out_dir / wav_name).exists():
                    rows.append({"audio_path": wav_name, "text": text})
        if rows:
            print(f"✅ 复用已有 48k 数据: {len(rows)} 条 → {out_dir}")
            return rows, out_dir
    target_sr = TARGET_SR_48K
    rows = []
    temp_dir = Path(tempfile.mkdtemp(prefix="a48_sox_"))
    try:
        for label_file in sorted(labels_dir.glob("*.txt")):
            stem = label_file.stem
            mp3_path = _find_mp3_for_basename(stem, downloads_dir)
            if not mp3_path or not mp3_path.exists():
                continue
            try:
                full_audio, sr = librosa.load(str(mp3_path), sr=None, mono=True)
            except Exception as e:
                print(f"   ⚠️ 加载失败 {mp3_path.name}: {e}")
                continue
            if full_audio.size == 0:
                continue
            with open(label_file, "r", encoding="utf-8", errors="replace") as f:
                for line_idx, line in enumerate(f):
                    if max_samples > 0 and len(rows) >= max_samples:
                        break
                    parsed = _parse_label_line(line)
                    if not parsed:
                        continue
                    base, start_sec, end_sec, flag, text = parsed
                    if _label_count_chinese_chars(text) < min_chinese:
                        continue
                    dur = end_sec - start_sec
                    if dur < min_duration or dur > max_duration:
                        continue
                    start_samp = int(start_sec * sr)
                    end_samp = int(end_sec * sr)
                    if start_samp >= len(full_audio) or end_samp <= start_samp:
                        continue
                    segment = full_audio[start_samp:end_samp].astype(np.float32)
                    if segment.size < 0.2 * sr:
                        continue
                    text_clean = _clean_moaning_text_for_labels(text)
                    seg_name = f"segment_{len(rows):06d}"
                    out_wav = out_dir / f"{seg_name}.wav"
                    if sr == target_sr:
                        wav_48 = segment
                    else:
                        tmp_in = temp_dir / f"{seg_name}_in.wav"
                        tmp_out = temp_dir / f"{seg_name}_out.wav"
                        if sf is None:
                            import scipy.io.wavfile as scipy_wavfile
                            scipy_wavfile.write(str(tmp_in), sr, (np.clip(segment, -1, 1) * 32767).astype(np.int16))
                        else:
                            sf.write(str(tmp_in), segment, sr)
                        if not _resample_with_sox(str(tmp_in), str(tmp_out), target_sr):
                            continue
                        wav_48, _ = librosa.load(str(tmp_out), sr=target_sr, mono=True)
                        wav_48 = wav_48.astype(np.float32)
                    wav_48 = _peak_normalize_db(wav_48, PEAK_NORM_DB)
                    wav_int = (np.clip(wav_48, -1.0, 1.0) * 32767).astype(np.int16)
                    if sf:
                        sf.write(str(out_wav), wav_int, target_sr)
                    else:
                        import scipy.io.wavfile as scipy_wavfile
                        scipy_wavfile.write(str(out_wav), target_sr, wav_int)
                    rows.append({"audio_path": out_wav.name, "text": text_clean})
                    if len(rows) % 500 == 0 and len(rows) > 0:
                        print(f"   已生成 48k: {len(rows)} 条")
    finally:
        try:
            shutil.rmtree(temp_dir, ignore_errors=True)
        except Exception:
            pass
    print(f"✅ 48k 音频: {len(rows)} 条 → {out_dir}（a48_trainer/segments）")
    return rows, out_dir


def write_metadata_csv_and_split(rows, wavs_dir, val_ratio=0.05, seed=42):
    """生成 metadata.csv 并拆分为 train/val，返回 (metadata_path, train_csv, val_csv)。发给 trainer 的文本去掉标点。"""
    if not rows:
        raise ValueError("无样本")
    metadata_path = wavs_dir / "metadata.csv"
    lines = [f"{Path(r['audio_path']).stem}|speak01|{_strip_punctuation_for_tts(r.get('text', '').strip())}" for r in rows]
    metadata_path.write_text("\n".join(lines), encoding="utf-8")
    import random
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_val = max(1, int(len(rows) * val_ratio))
    n_train = len(rows) - n_val
    train_idx, val_idx = idx[:n_train], idx[n_train : n_train + n_val]
    for fp, ii in [(wavs_dir / "train.csv", train_idx), (wavs_dir / "val.csv", val_idx)]:
        with open(fp, "w", encoding="utf-8", newline="") as f:
            w = __import__("csv").writer(f)
            w.writerow(["audio_path", "text"])
            for i in ii:
                w.writerow([rows[i]["audio_path"], _strip_punctuation_for_tts(rows[i].get("text", "") or "")])
    meta_train = wavs_dir / "meta_train_vits.txt"
    meta_val = wavs_dir / "meta_val_vits.txt"
    meta_train.write_text("\n".join(f"{Path(rows[i]['audio_path']).stem}|speak01|{_strip_punctuation_for_tts(rows[i].get('text','') or '')}" for i in train_idx), encoding="utf-8")
    meta_val.write_text("\n".join(f"{Path(rows[i]['audio_path']).stem}|speak01|{_strip_punctuation_for_tts(rows[i].get('text','') or '')}" for i in val_idx), encoding="utf-8")
    print(f"✅ metadata.csv + train/val: {metadata_path}, meta_train_vits.txt, meta_val_vits.txt")
    return metadata_path, wavs_dir / "train.csv", wavs_dir / "val.csv"


def build_dataset_from_labels(min_chinese=1, min_duration=1.0, max_duration=12.0, sample_rate=48000, max_samples=0, skip_quality_check=False, force_rebuild=True):
    """
    从 dataset/labels + dataset/downloads 构建训练数据（默认完全从头重建）：
    - 只保留标注长度 >= min_chinese 个汉字的样本
    - 只保留时长在 [min_duration, max_duration] 秒的片段（1-12s 供 DataCleaner 合并短/切分长）
    - max_samples>0 时只保留前 max_samples 条（用于快速试训）
    - 从 mp3 切条为 wav 写入 segments，并生成 train.csv / val.csv
    - 只保留 48K 采样率的音频，非 48K 的直接丢弃（不再重采样）
    - 默认 force_rebuild=True：清空 segments 后从 labels+downloads 重新加载；force_rebuild=False 时使用断点续传
    """
    import random
    import shutil
    try:
        import librosa
    except ImportError:
        print("❌ 需要 librosa，请安装: uv pip install librosa")
        return False
    try:
        import soundfile as sf
    except ImportError:
        sf = None
    try:
        from scipy.io import wavfile as scipy_wavfile
        from scipy.signal import butter, filtfilt
    except ImportError:
        scipy_wavfile = None
        butter = filtfilt = None

    if not DATASET_LABELS.is_dir():
        print(f"❌ 标注目录不存在: {DATASET_LABELS}")
        return False
    if not DATASET_DOWNLOADS.is_dir():
        print(f"❌ 音频目录不存在: {DATASET_DOWNLOADS}")
        return False
    # a48 只保留 48K：非 48K 采样率的音频直接丢弃
    out_sr = TARGET_SR_48K
    print(f"  只保留 48K 采样率音频，非 48K 的直接丢弃；16 位 PCM 单声道")
    
    # 数据质量预检查
    if not skip_quality_check:
        passed, stats = _check_data_quality()
        if not passed:
            print("\n❌ 数据质量检查未通过，停止训练！")
            print("请检查标注数据，解决上述问题后再训练。")
            print("如果确认要跳过检查，设置 skip_quality_check=True")
            return False

    segments_dir = ROOT / AUDIO_DIR
    checkpoint_path = segments_dir / ".build_checkpoint.json"
    
    # 断点续传：不删除已有数据，从 checkpoint 恢复
    rows = []
    resume_from = None  # (label_file_name, line_index)
    
    if force_rebuild and segments_dir.exists():
        if segments_dir.is_symlink():
            segments_dir.unlink()
        else:
            try:
                shutil.rmtree(segments_dir)
            except Exception as e:
                print(f"⚠️ 强制重建时无法清空 {segments_dir}: {e}")
                return False
        print("🔄 强制重建：已清空 segments 目录")
    
    segments_dir.mkdir(parents=True, exist_ok=True)
    sox_temp_dir = Path(tempfile.mkdtemp(prefix="a48_build_sox_"))
    
    if not force_rebuild and checkpoint_path.exists():
        try:
            ckpt = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            rows = ckpt.get("rows", [])
            resume_from = (ckpt.get("last_label_file"), ckpt.get("last_line_index", 0))
            print(f"📂 断点续传：从 {resume_from[0]} 第 {resume_from[1]} 行继续，已有 {len(rows)} 条")
        except Exception as e:
            print(f"⚠️ 读取 checkpoint 失败，将重新构建: {e}")
            resume_from = None
            rows = []

    rows = rows or []
    skipped_short_text = 0
    skipped_duration = 0
    skipped_no_audio = 0
    skipped_not_48k = 0  # 新增：只保留48K采样率，非48K的丢弃
    skipped_error = 0
    skipped_duplicate = 0  # 因重复过多被跳过
    text_occurrence = {}   # 记录每个文本出现次数
    # 断点续传：恢复 text_occurrence 供重复过滤
    for r in rows:
        t = r.get("text", "")
        text_occurrence[t] = text_occurrence.get(t, 0) + 1
    
    # 实时过滤参数
    MAX_TEXT_OCCURRENCE = 50  # 单个文本最多保留50次，超过的丢弃
    MIN_TEXT_LENGTH = 1       # 最少1个汉字
    MAX_TEXT_LENGTH = 50      # 最多50个汉字
    CHECKPOINT_INTERVAL = 200  # 每处理多少条保存一次 checkpoint
    
    intloop = 0
    label_files_sorted = sorted(DATASET_LABELS.glob("*.txt"))
    for label_file in label_files_sorted:
        if intloop > LOOPMAX:
            break
        label_file_name = label_file.name
        
        # 断点续传：跳过已处理的文件
        skip_until_line = 0
        if resume_from:
            res_file, res_line = resume_from
            if res_file and label_file_name != res_file:
                continue
            if res_file and label_file_name == res_file:
                skip_until_line = res_line
                resume_from = None
        
        stem = label_file.stem
        mp3_path = _find_mp3_for_basename(stem, DATASET_DOWNLOADS)
        if not mp3_path or not mp3_path.exists():
            skipped_no_audio += 1
            continue
        try:
            res_type = "soxr_hq" if _soxr_available() else "kaiser_best"
            # 加载为原始采样率，便于 44.1K→48K 重采样、48K 直接另存
            full_audio, sr = librosa.load(str(mp3_path), sr=None, mono=True, res_type=res_type)
        except Exception as e:
            skipped_error += 1
            continue
        
        # 新增：只保留48K采样率的音频，非48K的丢弃
        if abs(sr - 48000) >= 100:
            skipped_not_48k += 1
            continue
        
        with open(label_file, "r", encoding="utf-8", errors="replace") as f:
            for line_idx, line in enumerate(f):
                if intloop > LOOPMAX:
                    break
                if line_idx < skip_until_line:
                    continue
                intloop += 1
                parsed = _parse_label_line(line)
                if not parsed:
                    continue
                base, start_sec, end_sec, flag, text = parsed
                if _label_count_chinese_chars(text) < min_chinese:
                    skipped_short_text += 1
                    continue
                dur = end_sec - start_sec
                if dur < min_duration or dur > max_duration:
                    skipped_duration += 1
                    continue
                start_samp = int(start_sec * sr)
                end_samp = int(end_sec * sr)
                if start_samp >= len(full_audio) or end_samp <= start_samp:
                    skipped_error += 1
                    continue
                print(mp3_path.name,"->",intloop,"=>",start_samp, end_samp,text,dur)
                segment_wav = full_audio[start_samp:end_samp]
                # 只保留 48K 采样率的音频，直接另存为 48K wav
                segment_out = segment_wav.astype(np.float32)
                seg_name = f"segment_{len(rows):06d}"
                wav_path = segments_dir / f"{seg_name}.wav"
                try:
                    wav_int = (np.clip(segment_out, -1, 1) * 32767).astype(np.int16)
                    if sf:
                        sf.write(str(wav_path), wav_int, 48000)
                    elif scipy_wavfile:
                        scipy_wavfile.write(str(wav_path), 48000, wav_int)
                    else:
                        skipped_error += 1
                        continue
                except Exception:
                    skipped_error += 1
                    continue
                text_clean = _clean_moaning_text_for_labels(text)
                text_len = _label_count_chinese_chars(text_clean)
                
                # 实时过滤1：文本长度检查
                if not text_clean or text_len < MIN_TEXT_LENGTH or text_len > MAX_TEXT_LENGTH:
                    wav_path.unlink(missing_ok=True)
                    skipped_short_text += 1
                    continue
                
                # 实时过滤2：重复文本限制（单个文本最多保留MAX_TEXT_OCCURRENCE次）
                text_occurrence[text_clean] = text_occurrence.get(text_clean, 0) + 1
                if text_occurrence[text_clean] > MAX_TEXT_OCCURRENCE:
                    wav_path.unlink(missing_ok=True)
                    skipped_duplicate += 1
                    continue
                
                rows.append({"audio_path": f"{AUDIO_DIR}/{seg_name}.wav", "text": text_clean})
                
                # 断点续传：定期保存 checkpoint
                if len(rows) % CHECKPOINT_INTERVAL == 0:
                    ckpt = {
                        "last_label_file": label_file_name,
                        "last_line_index": line_idx + 1,
                        "rows": rows,
                    }
                    checkpoint_path.write_text(json.dumps(ckpt, ensure_ascii=False, indent=0), encoding="utf-8")
                
                if max_samples > 0 and len(rows) >= max_samples:
                    break
        print(f"   已处理 {len(rows)} 条...")
        if max_samples > 0 and len(rows) >= max_samples:
            break
        if len(rows) % 500 == 0 and len(rows) > 0:
            print(f"   已处理 {len(rows)} 条...")

    try:
        shutil.rmtree(sox_temp_dir, ignore_errors=True)
    except Exception:
        pass
    if not rows:
        print(f"❌ 从 labels 未得到任何合格样本（汉字>={min_chinese}，时长 {min_duration}-{max_duration}s）")
        print(f"   跳过: 标注<{min_chinese}汉字={skipped_short_text}, 时长不符={skipped_duration}, 非48K采样率={skipped_not_48k}, 重复过多={skipped_duplicate}, 无音频/错误={skipped_no_audio}/{skipped_error}")
        return False

    random.seed(42)
    random.shuffle(rows)
    if max_samples > 0 and len(rows) > max_samples:
        rows = rows[:max_samples]
        print(f"   已截断为 {max_samples} 条。")
    # 如果数据够1100条，严格按1000训练+100验证分割；不够则按比例
    total_needed = TRAIN_SAMPLES_TARGET + VAL_SAMPLES_TARGET
    if len(rows) >= total_needed:
        n_train = TRAIN_SAMPLES_TARGET
        n_val = VAL_SAMPLES_TARGET
    else:
        # 数据不足时，验证集至少10条，最多100条，其余给训练集
        n_val = min(VAL_SAMPLES_TARGET, max(10, len(rows) // 11))
        n_train = len(rows) - n_val

    train_rows = rows[:n_train]
    val_rows = rows[n_train:n_train + n_val]

    train_df = pd.DataFrame(train_rows)
    val_df = pd.DataFrame(val_rows)
    train_csv = ROOT / "train.csv"
    val_csv = ROOT / "val.csv"
    train_df.to_csv(train_csv, index=False, encoding="utf-8-sig")
    val_df.to_csv(val_csv, index=False, encoding="utf-8-sig")

    # 计算最终数据多样性
    unique_texts_final = len(set(r['text'] for r in rows))
    diversity_final = unique_texts_final / len(rows) if rows else 0
    
    print(f"✅ 已从 labels+downloads 生成: train={n_train}, val={n_val}（验证集=VAL_SAMPLES={VAL_SAMPLES}，汉字>={min_chinese}，时长 {min_duration}-{max_duration}s）")
    print(f"   跳过: 标注<{min_chinese}汉字={skipped_short_text}, 时长不符={skipped_duration}, 非48K采样率={skipped_not_48k}, 重复过多={skipped_duplicate}, 无音频={skipped_no_audio}, 错误={skipped_error}")
    print(f"   数据多样性: {unique_texts_final}/{len(rows)} ({diversity_final:.1%}) 唯一文本")
    print(f"   音频已写入 {segments_dir}，CSV 已写入 {train_csv} / {val_csv}")
    
    # 完成时删除 checkpoint，下次从头构建
    if checkpoint_path.exists():
        try:
            checkpoint_path.unlink()
        except Exception:
            pass
    
    # 如果多样性仍然过低，给出警告
    if diversity_final < 0.3:
        print(f"\n⚠️ 警告: 数据多样性过低 ({diversity_final:.1%} < 30%)，建议检查原始标注数据")
    return True


# ==================== VITS数据集类 ====================
class VITSDataset(Dataset):
    """VITS数据集"""
    def __init__(self, data_path, meta_file):
        self.data_path = Path(data_path)
        self.meta_file = self.data_path / meta_file
        self.samples = []
        
        if self.meta_file.exists():
            with open(self.meta_file, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith('#'):
                        continue
                    parts = [p.strip() for p in line.split('|')]
                    if len(parts) >= 2:
                        audio = parts[0]
                        text = clean_text_for_tts(parts[-1])
                        if not audio.lower().endswith('.wav'):
                            audio = audio + '.wav'
                        self.samples.append({'audio': audio, 'text': text})
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        audio_path = self.data_path / sample['audio']
        
        # 这里添加音频加载和特征提取逻辑
        # 返回 audio_features, text_tokens
        return {
            'audio_path': str(audio_path),
            'text': sample['text']
        }


def _create_minimal_placeholder_data(segments_path: Path) -> None:
    """当无 meta 且无法从 labels 构建时，创建最小占位数据以便流程可继续。"""
    import wave
    segments_path = Path(segments_path).resolve()
    segments_path.mkdir(parents=True, exist_ok=True)
    meta_path = segments_path / "meta_train_vits.txt"
    wav_path = segments_path / "placeholder.wav"
    sr, duration = 48000, 2.0
    n_frames = int(sr * duration)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((b"\x00\x00" * n_frames))
    meta_path.write_text("placeholder|speak01|占位测试\n", encoding="utf-8")
    print("⚠️ 已创建最小占位数据（placeholder.wav + meta_train_vits.txt），请替换为真实数据后重新运行。")


# ==================== 仅按时长合并/切分（不跑 ASR、不跑清洗）====================
def _prepare_data_length_only(segments_path, cleaned_dir, val_ratio=0.05, seed=42, asr_alignment_dir=None):
    """
    根据 segments/meta_train_vits.txt 仅按时长处理（不做 ASR/音频对齐）：
    - 只保留 1.5s～20s 的音频，不合并、不拆分
    - <1.5s 丢弃；>20s 丢弃（不拆分长音频）
    - 合格片段直接复制到 cleaned_audio，输出 cleaned_metadata.txt 并拆分为 train/val 与 meta。
    asr_alignment_dir: 已忽略，不做音频对齐。
    """
    segments_path = Path(segments_path).resolve()
    cleaned_dir = Path(cleaned_dir)
    # 若 cleaned_audio 是符号链接（尤其自环），会导致 resolve() 报 Symlink loop，先移除
    if cleaned_dir.is_symlink():
        cleaned_dir.unlink()
    cleaned_dir = cleaned_dir.resolve()
    meta_path = segments_path / "meta_train_vits.txt"
    # 若 segments 下还没有 meta_train_vits.txt，优先根据 dataset/labels + dataset/downloads 构建一次
    if not meta_path.exists():
        try:
            trainer = VITSTrainer({
                "data_path": str(segments_path),
                "meta_file": "meta_train_vits.txt",
                "batch_size": 16,
            })
            ok = trainer._run_build_xdataset_from_labels(min_chinese=1, max_samples=0, force_rebuild=True)
        except Exception:
            ok = False
        if not meta_path.exists():
            root_segments_meta = ROOT / "segments" / "meta_train_vits.txt"
            if root_segments_meta.exists():
                meta_path.write_text(root_segments_meta.read_text(encoding="utf-8"), encoding="utf-8")
        if not ok and not meta_path.exists():
            _create_minimal_placeholder_data(segments_path)
            meta_path = segments_path / "meta_train_vits.txt"
    cleaned_dir.mkdir(parents=True, exist_ok=True)
    checker = AudioChecker()

    def _collect_items():
        items = []
        for line in meta_path.read_text(encoding="utf-8").strip().splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split("|", 2)
            if len(parts) < 3:
                continue
            stem, _, text = parts[0].strip(), parts[1].strip(), parts[2].strip()
            # 支持 wav 在 segments 根目录或 segments/wavs 子目录
            wav_path = segments_path / f"{stem}.wav"
            if not wav_path.exists():
                wav_path = segments_path / "wavs" / f"{stem}.wav"
            if not wav_path.exists():
                wav_path = segments_path / "wavs" / f"{Path(stem).name}.wav"
            if not wav_path.exists():
                continue
            dur = checker.check_duration(wav_path)
            if dur <= 0:
                continue
            items.append({
                "audio_file": str(wav_path),
                "text": text,
                "duration": dur,
                "stem": stem,
            })
        return items

    # 解析 meta：stem|speak01|text；仅按时长处理不强制要求 asr_alignment（labels 刚构建时尚无时间戳）
    items_with_dur = _collect_items()
    if not items_with_dur:
        # 无有效音频时创建最小占位数据，避免流程中断
        _create_minimal_placeholder_data(segments_path)
        meta_path = segments_path / "meta_train_vits.txt"
        items_with_dur = _collect_items()
    if not items_with_dur:
        raise ValueError(
            f"{meta_path} 下没有有效音频或时长为 0。"
            "请确认 segments 或 segments/wavs 下存在与 meta 中 stem 对应的 .wav 文件，且为可读的 PCM 格式。"
        )
    # 分类：<1.5s 丢弃；>20s 丢弃（不拆分）；只保留 1.5～20s 的普通片段，不合并
    long_items = []
    normal_items = []
    dropped_short = 0
    dropped_long = 0
    for it in items_with_dur:
        d = it["duration"]
        if d < CleanConfig.MIN_DURATION:
            dropped_short += 1
            continue
        if d > CleanConfig.MAX_DURATION:
            dropped_long += 1
            continue
        normal_items.append(it)
    if dropped_short:
        print(f"   丢弃 <{CleanConfig.MIN_DURATION}s 音频: {dropped_short} 条")
    if dropped_long:
        print(f"   丢弃 >{CleanConfig.MAX_DURATION}s 音频（不拆分）: {dropped_long} 条")
    merged_entries = []
    # 只处理 1.5～20s 的普通片段：直接复制，不合并、不拆分
    for it in normal_items:
        src = it["audio_file"]
        if Path(src).exists():
            out_name = Path(src).name
            shutil.copy2(src, cleaned_dir / out_name)
            merged_entries.append((out_name, it["text"]))
    # 写入 cleaned_metadata.txt（发给 trainer 的文本去掉标点）
    meta_out = cleaned_dir / "cleaned_metadata.txt"
    with open(meta_out, "w", encoding="utf-8") as f:
        for name, text in merged_entries:
            f.write(f"{name}|{_strip_punctuation_for_tts(text)}\n")
    n_total = len(merged_entries)
    # 拆分为 train/val 并写入 meta_train_vits.txt / meta_val_vits.txt、train.csv、val.csv
    _split_cleaned_meta_to_train_val(cleaned_dir, val_ratio=val_ratio, seed=seed)
    print(f"✅ 仅按时长处理完成: {n_total} 条 → {cleaned_dir}（仅保留 1.5～20s，不合并不拆分，已拆分 train/val）")
    return n_total


# ==================== 自包含 VITS 训练（不依赖 vits_moaning_trainer.py）====================
def _split_cleaned_meta_to_train_val(cleaned_dir, val_ratio=0.05, seed=42):
    """从 DataCleaner 输出的 cleaned_metadata.txt 拆分为 train/val，写入 cleaned_audio 下的 train.csv、val.csv、meta。"""
    cleaned_dir = Path(cleaned_dir).resolve()
    meta_path = cleaned_dir / "cleaned_metadata.txt"
    if not meta_path.exists():
        raise FileNotFoundError(f"未找到 {meta_path}")
    lines = []
    for line in meta_path.read_text(encoding="utf-8").strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("|", 1)
        if len(parts) < 2:
            continue
        audio_file, text = parts[0].strip(), _strip_punctuation_for_tts(parts[1].strip())
        stem = Path(audio_file).stem
        lines.append((stem, text))
    if not lines:
        # 清洗后 0 条时写入最小占位，避免流程中断
        import wave
        cleaned_dir.mkdir(parents=True, exist_ok=True)
        wav_path = cleaned_dir / "placeholder.wav"
        sr, n_frames = 48000, int(48000 * 2.0)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes((b"\x00\x00" * n_frames))
        meta_path.write_text("placeholder|占位测试\n", encoding="utf-8")
        lines = [("placeholder", "占位测试")]
        print("⚠️ cleaned_metadata 无有效行，已写入占位条目以便继续流程。")
    import random
    rng = random.Random(seed)
    rng.shuffle(lines)
    n_val = max(1, int(len(lines) * val_ratio))
    n_train = len(lines) - n_val
    # 保证训练集至少 1 条，否则 TTS load_tts_samples 会报 "No training samples found"
    if n_train <= 0 and lines:
        n_train = 1
        n_val = len(lines) - n_train
    train_lines = lines[:n_train]
    val_lines = lines[n_train:]
    meta_train_path = cleaned_dir / "meta_train_vits.txt"
    meta_val_path = cleaned_dir / "meta_val_vits.txt"
    meta_train_path.write_text(
        "\n".join(f"{s}|speak01|{t}" for s, t in train_lines),
        encoding="utf-8",
    )
    meta_val_path.write_text(
        "\n".join(f"{s}|speak01|{t}" for s, t in val_lines),
        encoding="utf-8",
    )
    train_csv = cleaned_dir / "train.csv"
    val_csv = cleaned_dir / "val.csv"
    import csv
    for fp, rows in [(train_csv, train_lines), (val_csv, val_lines)]:
        with open(fp, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["audio_path", "text"])
            for s, t in rows:
                w.writerow([f"{s}.wav", t])
    print(f"✅ 已从 cleaned_metadata 拆分: 训练 {n_train} 条, 验证 {n_val} 条 → train.csv, val.csv")
    return n_train, n_val


def _split_meta_to_train_val(segments_dir, meta_file="meta_train_vits.txt", val_ratio=0.05, seed=42):
    """从 segments 下的 meta_train_vits.txt 拆分为训练集/验证集，写入 meta_train_vits.txt、meta_val_vits.txt、train.csv、val.csv。
    格式：每行 stem|speak01|text，拆成约 (1-val_ratio) 训练、val_ratio 验证。"""
    segments_dir = Path(segments_dir).resolve()
    meta_path = segments_dir / meta_file
    if not meta_path.exists():
        raise FileNotFoundError(f"未找到 {meta_path}")
    lines = []
    for line in meta_path.read_text(encoding="utf-8").strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("|", 2)
        if len(parts) < 3:
            continue
        stem, gender, text = parts[0].strip(), parts[1].strip(), _strip_punctuation_for_tts(parts[2].strip())
        lines.append((stem, gender, text))
    if not lines:
        raise ValueError(f"{meta_path} 无有效行")
    import random
    rng = random.Random(seed)
    rng.shuffle(lines)
    n_val = max(1, int(len(lines) * val_ratio))
    n_train = len(lines) - n_val
    train_lines = lines[:n_train]
    val_lines = lines[n_train:]
    meta_train_path = segments_dir / "meta_train_vits.txt"
    meta_val_path = segments_dir / "meta_val_vits.txt"
    meta_train_path.write_text(
        "\n".join(f"{s}|{g}|{t}" for s, g, t in train_lines),
        encoding="utf-8",
    )
    meta_val_path.write_text(
        "\n".join(f"{s}|{g}|{t}" for s, g, t in val_lines),
        encoding="utf-8",
    )
    train_csv = segments_dir / "train.csv"
    val_csv = segments_dir / "val.csv"
    import csv
    for fp, rows in [(train_csv, train_lines), (val_csv, val_lines)]:
        with open(fp, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["audio_path", "text"])
            for s, g, t in rows:
                w.writerow([f"{s}.wav", t])
    print(f"✅ 已从 {meta_file} 拆分: 训练 {n_train} 条, 验证 {n_val} 条 → meta_train_vits.txt, meta_val_vits.txt, train.csv, val.csv")
    return n_train, n_val


def _prepare_ttsdata_for_train(
    root_path,
    audio_dir=".",
    min_duration_tts=1.5,
    max_duration_tts=7.0,
    min_cps_tts=1.5,
):
    """为 TTS 准备 meta 与 wavs 链接，返回 (meta_train, meta_val, num_samples, chars_from_data)。
    可选时长/语速过滤：min_duration_tts/max_duration_tts/min_cps_tts 为 None 时跳过对应过滤。"""
    root_path = Path(root_path).resolve()
    train_csv = root_path / "train.csv"
    val_csv = root_path / "val.csv"
    if not train_csv.exists() or not val_csv.exists():
        return None, None, 0, ""
    train_df = pd.read_csv(train_csv, dtype={"text": str, "audio_path": str})
    val_df = pd.read_csv(val_csv, dtype={"text": str, "audio_path": str})
    segments_dir = root_path / audio_dir
    if not segments_dir.exists():
        segments_dir.mkdir(parents=True, exist_ok=True)
    # 计算 duration，并按参数做时长/语速过滤（48k 可传宽松参数以保留更多数据）
    do_dur_filter = min_duration_tts is not None and max_duration_tts is not None
    do_cps_filter = min_cps_tts is not None and min_cps_tts > 0
    try:
        import librosa
        def get_dur(path):
            for p in (root_path / path, root_path / "wavs" / Path(path).name):
                if p.exists():
                    try:
                        return librosa.get_duration(path=str(p))
                    except Exception:
                        pass
            return 0.0
        train_df["duration"] = train_df["audio_path"].apply(get_dur)
        val_df["duration"] = val_df["audio_path"].apply(get_dur)
    except ImportError:
        pass
    if "duration" in train_df.columns and (do_dur_filter or do_cps_filter):
        if do_dur_filter:
            train_df = train_df[(train_df["duration"] >= min_duration_tts) & (train_df["duration"] <= max_duration_tts)]
        if do_cps_filter and "text" in train_df.columns:
            text_lens = train_df["text"].astype(str).str.replace(" ", "", regex=False).str.replace("，", "", regex=False).str.replace("。", "", regex=False).str.len()
            dur = train_df["duration"].replace(0, float("nan"))
            cps = (text_lens / dur).fillna(0)
            train_df = train_df[cps >= min_cps_tts]
        train_df = train_df.reset_index(drop=True)
    if "duration" in val_df.columns and (do_dur_filter or do_cps_filter):
        if do_dur_filter:
            val_df = val_df[(val_df["duration"] >= min_duration_tts) & (val_df["duration"] <= max_duration_tts)]
        if do_cps_filter and "text" in val_df.columns:
            text_lens = val_df["text"].astype(str).str.replace(" ", "", regex=False).str.replace("，", "", regex=False).str.replace("。", "", regex=False).str.len()
            dur = val_df["duration"].replace(0, float("nan"))
            cps = (text_lens / dur).fillna(0)
            val_df = val_df[cps >= min_cps_tts]
        val_df = val_df.reset_index(drop=True)
    # 若过滤后训练集为空但验证集有样本，移一条到训练集，避免 meta_train 为空导致 load_tts_samples 报错
    if len(train_df) == 0 and len(val_df) > 0:
        train_df = val_df.iloc[:1]
        val_df = val_df.iloc[1:]
        val_df = val_df.reset_index(drop=True)
    meta_train = segments_dir / "meta_train_vits.txt"
    meta_val = segments_dir / "meta_val_vits.txt"
    def to_meta(df, out_path):
        lines = []
        for _, row in df.iterrows():
            stem = Path(row["audio_path"]).stem
            text = _strip_punctuation_for_tts(str(row.get("text", "")).strip())
            lines.append(f"{stem}|speak01|{text}")
        out_path.write_text("\n".join(lines), encoding="utf-8")
        return len(lines)
    n_train = to_meta(train_df, meta_train)
    n_val = to_meta(val_df, meta_val)
    wavs_dir = root_path / "wavs"
    
    ASCII_PUNCT = set("!'(),-.:;? \t\n\r")
    all_text = "".join(train_df["text"].astype(str).tolist() + val_df["text"].astype(str).tolist())
    chars_from_data = "".join(sorted(set(c for c in all_text if c not in ASCII_PUNCT)))
    return str(meta_train), str(meta_val), n_train + n_val, chars_from_data





def _run_vits_train_self_contained(data_path, output_dir, epochs, asr_alignment_dir=None, restore_path=None, continue_from_run_dir=None):
    """自包含 VITS 训练：仅用本文件与 TTS 库。
    restore_path 非空时从该 .pth 续训；continue_from_run_dir 非空时从该 run 目录断点续训（Trainer 自动找最新 checkpoint）。"""
    from TTS.tts.configs.vits_config import VitsConfig
    from TTS.tts.configs.shared_configs import CharactersConfig
    from TTS.tts.models.vits import Vits, VitsDataset
    # 修复 eval 时 rescue 下标越界：TTS VitsDataset 在 token/audio 超长时用 rescue_item_idx 取下一项，可能超出 len(samples)
    _orig_getitem = VitsDataset.__getitem__
    def _patched_getitem(self, idx):
        n = len(self.samples)
        if n == 0:
            raise IndexError("no samples")
        idx = int(idx) % n
        return _orig_getitem(self, idx)
    VitsDataset.__getitem__ = _patched_getitem
    from TTS.tts.utils.text import tokenizer as _tts_tok_mod
    from TTS.utils.audio import AudioProcessor
    from TTS.tts.datasets import load_tts_samples
    from trainer import Trainer, TrainerArgs
    from trainer.logging import DummyLogger
    from TTS.config.shared_configs import BaseDatasetConfig
    from TTS.tts.utils.text.tokenizer import TTSTokenizer
    from TTS.tts.layers.losses import VitsGeneratorLoss

    # 修补 feature_loss：真实/生成特征时间维可能不一致，按各维最小长度对齐避免 RuntimeError
    @staticmethod
    def _feature_loss_trimmed(feats_real, feats_generated):
        loss = 0
        for dr, dg in zip(feats_real, feats_generated):
            for rl, gl in zip(dr, dg):
                rl = rl.float().detach()
                gl = gl.float()
                # 各维取最小长度对齐，避免 3200 vs 3204 等任意维不一致
                s1, s2 = rl.shape, gl.shape
                if s1 != s2:
                    new_shape = tuple(min(a, b) for a, b in zip(s1, s2))
                    rl = rl[tuple(slice(0, n) for n in new_shape)]
                    gl = gl[tuple(slice(0, n) for n in new_shape)]
                if rl.numel() > 0:
                    loss += torch.mean(torch.abs(rl - gl))
        return loss * 2
    VitsGeneratorLoss.feature_loss = _feature_loss_trimmed

    data_path = Path(data_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    # TTS ljspeech 期望 data_path/wavs/*.wav；始终将 data_path 下所有 wav 同步到 wavs，避免清洗后新生成的合并/切分文件未复制
    wavs_dir = data_path / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    to_copy = [f for f in data_path.glob("*.wav") if f.is_file()]
    copied = 0
    for wav in to_copy:
        dest = wavs_dir / wav.name
        if not dest.exists() or dest.stat().st_mtime < wav.stat().st_mtime:
            dest.write_bytes(wav.read_bytes())
            copied += 1
    if copied or to_copy:
        print(f"   ✅ wavs 已就绪: 共 {len(to_copy)} 个 wav，本次同步 {copied} 个")
    audio_dir = "."
    meta_train, meta_val, num_samples, chars_from_data = _prepare_ttsdata_for_train(data_path, audio_dir)
    if num_samples == 0 or not chars_from_data:
        print("❌ 无有效训练样本或词表为空，跳过训练")
        return
    print(f"📊 准备完成: train+val={num_samples}, 词表字符数={len(chars_from_data)}")
    config = VitsConfig()
    config.model = "vits"
    config.output_path = str(output_dir)
    config.run_name = "vits_codebuddy_voice"
    config.use_phonemes = False
    config.characters = CharactersConfig(
        pad="<PAD>",
        punctuations="!'(),-.:;? \t\n\r",
        characters=chars_from_data,
        phonemes="",
    )
    config.epochs = int(epochs)
    config.batch_size = 16  # 与下方 VitsGeneratorLoss.feature_loss 修补配合，可安全用 16
    config.eval_batch_size = min(16, config.batch_size)
    config.save_step = 500
    config.print_step = 25  # 每 10 step 打印一次，首轮即有输出（约 26 step/epoch，避免长时间无输出像卡住）
    # 关键：关闭训练过程中的验证/测试句合成，否则会一直卡在 "Synthesizing test sentences" 无法进入正式训练
    config.run_eval = False
    config.test_delay_epochs = 9999  # 若日后开启 run_eval，可延后首轮 test_run
    config.num_loader_workers = 4
    config.min_text_len = 1
    config.max_text_len = 50
    config.min_audio_len = int(48000 * 1.5)   # 1.5s @48kHz
    config.max_audio_len = int(48000 * 12)    # 12s @48kHz，与清洗后目标一致
    config.dur_loss_alpha = 10.0  # 强制重视时长
    # 略提高 mel 权重，配合 F0/energy 校准一起推动 loss_mel 进一步下降（分析见 train_log_*_analysis.md）
    config.mel_loss_alpha = getattr(config, "mel_loss_alpha", 50.0)
    config.datasets = [
        BaseDatasetConfig(
            formatter="ljspeech",
            dataset_name="codebuddy_voice",
            path=str(data_path),
            meta_file_train=f"{audio_dir}/meta_train_vits.txt",
            meta_file_val=f"{audio_dir}/meta_val_vits.txt",
        )
    ]
    config.test_sentences = [["啊"], ["嗯"], ["好的"]]
    # 48K 采样率数据：与 VITS2 48k 官方配置一致，hop_length=512、fft_size=2048
    config.audio.sample_rate = 48000
    config.audio.fft_size = 2048
    config.audio.win_length = 2048
    config.audio.hop_length = 512
    config.audio.num_mels = 80
    config.audio.mel_fmin = 40
    config.audio.mel_fmax = 12000
    # 小数据 VITS 优化：降低 loss_mel 波动、保留弱音段、统一频谱尺度
    if hasattr(config.audio, "min_level_db"):
        config.audio.min_level_db = -100  # 0 会裁掉弱音 mel，-100 保留完整频谱细节
    if hasattr(config.audio, "do_sound_norm"):
        config.audio.do_sound_norm = True  # 统一响度，减轻样本间音量差异导致的 mel 波动
    if hasattr(config.audio, "signal_norm"):
        config.audio.signal_norm = True    # mel 归一化到统一范围，稳定 loss
    if hasattr(config.audio, "symmetric_norm"):
        config.audio.symmetric_norm = True # 频谱正负分布平衡，符合 VITS 输入预期
    # do_trim_silence 保持 False：清洗阶段已用 ASR 时间戳裁首尾，避免对呻吟/气声二次过裁
    config.vits = {
        "inter_channels": 192,
        "hidden_channels": 192,
        "filter_channels": 768,
        "n_heads": 2,
        "n_layers": 6,
        "kernel_size": 3,
        "p_dropout": 0.1,
        "resblock": "1",
        "resblock_kernel_sizes": [3, 7, 11],
        "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        "upsample_rates": [8, 8, 4, 2],   # 乘积=512，与 hop_length=512 配套（48K）
        "upsample_initial_channel": 512,
        "upsample_kernel_sizes": [16, 16, 8, 4],
        "n_layers_q": 3,
        "use_spectral_norm": False,
    }
    # model_args 供 TTS Vits 使用：上采样倍率乘积必须等于 hop_length（48K 为 512），频谱通道数 2048->1025
    if hasattr(config, "model_args") and config.model_args is not None:
        config.model_args.out_channels = config.audio.fft_size // 2 + 1  # 2048 -> 1025
        config.model_args.upsample_rates_decoder = [8, 8, 4, 2]
        config.model_args.upsample_kernel_sizes_decoder = [16, 16, 8, 4]
    config.train = {"seg_len": 8192, "port": 5000, "c_mel": 35, "c_kl": 1.0, "c_commit": 1.0, "c_reconstruct": 1.0}
    # 抗电锯声训练策略：初始 lr=0.0001（降低以提高稳定性），余弦退火 500 轮后降至 40%
    config.lr = 1e-4   # 0.0001 - 降低学习率以减少电锯声
    config.lr_gen = config.lr
    config.lr_disc = config.lr
    config.disc_loss_alpha = 1.0
    config.gen_loss_alpha = 1.0
    config.optimizer_params = {"betas": [0.8, 0.99], "eps": 1e-09, "weight_decay": 0.0}
    t_max = int(epochs)  # 与训练轮数一致，余弦退火在整轮训练内完成
    eta_min = config.lr * 0.4  # 500 轮结束时 LR = 40% 初始值
    config.lr_scheduler = "CosineAnnealingLR"
    config.lr_scheduler_params = {"T_max": t_max, "eta_min": eta_min}
    config.lr_scheduler_gen = "CosineAnnealingLR"
    config.lr_scheduler_gen_params = {"T_max": t_max, "eta_min": eta_min}
    config.lr_scheduler_disc = "CosineAnnealingLR"
    config.lr_scheduler_disc_params = {"T_max": t_max, "eta_min": eta_min}
    config.scheduler_after_epoch = True
    # 梯度裁剪 0.3：日志中 grad_norm_1 常 >200，裁剪过松(1.0)不利于稳定
    config.grad_clip = [0.3, 0.3]
    config.use_amp = True
    config.pin_memory = True
    train_samples, eval_samples = load_tts_samples(config.datasets, eval_split=True, eval_split_size=0.05)
    if not train_samples:
        print("❌ 未加载到训练样本")
        return
    # 训练使用全部样本，不再依赖 ASR/时间戳
    if not train_samples:
        print("❌ 无训练样本，请先准备 meta_train_vits.txt 与对应 wav。")
        return
    print(f"📌 训练样本: {len(train_samples)} 条, 验证: {len(eval_samples)} 条")
    # 不使用 F0/energy 预处理，不传给 trainer
    # 样本很少时保证至少 1 条验证，避免 eval 阶段 "No samples left"
    if not eval_samples and train_samples:
        n_eval = max(1, min(10, len(train_samples) // 10))
        n_eval = min(n_eval, len(train_samples) - 1) if len(train_samples) > 1 else 1
        eval_samples = list(train_samples[-n_eval:])
        train_samples = list(train_samples[:-n_eval])
    if not eval_samples and train_samples:
        eval_samples = list(train_samples[:1])
        train_samples = list(train_samples[1:])
    gpu = torch.cuda.is_available()
    ap = AudioProcessor.init_from_config(config)
    tokenizer, config = TTSTokenizer.init_from_config(config)
    n_chars = tokenizer.characters.num_chars
    required_num_chars = n_chars + 1 if tokenizer.add_blank else n_chars
    config.model_args.num_chars = required_num_chars
    _saved_characters = getattr(config, "characters", None)
    if _saved_characters and required_num_chars != n_chars:
        config.characters = None
    model = Vits(config, ap, tokenizer, speaker_manager=None)
    if _saved_characters:
        config.characters = _saved_characters
    if model.args.num_chars < required_num_chars:
        emb = model.text_encoder.emb
        new_emb = torch.nn.Embedding(
            required_num_chars, emb.embedding_dim,
            padding_idx=getattr(emb, "padding_idx", None),
        ).to(emb.weight.device)
        with torch.no_grad():
            new_emb.weight[: model.args.num_chars].copy_(emb.weight)
        model.text_encoder.emb = new_emb
        model.args.num_chars = required_num_chars
    model.optimize = None
    if gpu:
        model = model.cuda()

    # 不再使用 ASR 时间戳做 duration 监督，使用模型自学习 duration
    _use_ts_durations = False
    _ts_stats = None

    # continue_path 为 run 目录时 Trainer 会在该目录下查找 checkpoint 并断点续训；restore_path 为具体 .pth 时仅加载权重
    if continue_from_run_dir:
        continue_dir = str(continue_from_run_dir)
        restore_path = ""  # 续训由 Trainer 从 run 目录自动加载
    else:
        continue_dir = str(output_dir) if restore_path else ""
    train_args = TrainerArgs(
        restore_path=restore_path or "",
        continue_path=continue_dir,
        gpu=0 if gpu else None,
    )
    # 使用 DummyLogger 替代 TensorBoard，避免长时间训练时 run 目录/events 文件被删导致 FileNotFoundError 崩溃（见 train_log_* 末尾）
    trainer = Trainer(
        train_args,
        config,
        config.output_path,
        dashboard_logger=DummyLogger(),
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
        training_assets={"audio_processor": ap},
        parse_command_line_args=False,
    )
    trainer.config.run_eval = False
    trainer.config.test_delay_epochs = 9999
    # 续训时 run 目录的 config.json 可能含旧 mel_loss_alpha，强制使用新权重（利于降低 loss_mel）
    if continue_from_run_dir:
        trainer.config.mel_loss_alpha = 50.0
        print(f"📂 断点续训: {continue_from_run_dir}")
    elif restore_path:
        trainer.config.mel_loss_alpha = 50.0
        print(f"📂 从最优模型续训: {restore_path}")

    # 强制重置学习率，避免被 TTS 默认值覆盖
     
    print("🎯 开始训练 VITS（本文件自包含）...")
    print(f"   学习率: {config.lr} → 余弦退火 T_max={t_max} 轮，eta_min={eta_min:.2e}，grad_clip={config.grad_clip}")
    _vits_epoch_timing["train_start"] = time.time()
    _vits_epoch_timing["last_epoch_end"] = None
    try:
        trainer.fit()
    except KeyboardInterrupt:
        print("\n⚠️ 训练被中断")
    except BaseException as e:
        import traceback
        traceback.print_exc()
        raise
    finally:
        trimmed_n = (_ts_stats or {}).get("trimmed", 0) if _use_ts_durations else 0
        has_ts_stats = _use_ts_durations and _ts_stats and (
            trimmed_n or _ts_stats.get("use_full", 0)
            or _ts_stats.get("skip_no_match", 0) or _ts_stats.get("skip_too_short", 0)
            or _ts_stats.get("skip_too_long", 0) or _ts_stats.get("skip_dur_fail", 0)
        )
        if has_ts_stats:
            trimmed_list = (_ts_stats or {}).get("trimmed_chars", [])
            trimmed_chars_sum = sum(trimmed_list)
            avg_trim = trimmed_chars_sum / trimmed_n if trimmed_n else 0
            total = ((_ts_stats or {}).get("skip_no_match", 0) + (_ts_stats or {}).get("skip_too_short", 0)
                     + (_ts_stats or {}).get("skip_too_long", 0) + (_ts_stats or {}).get("skip_dur_fail", 0)
                     + trimmed_n + (_ts_stats or {}).get("use_full", 0))
            s = _ts_stats or {}
            print("\n📊 ASR 时间戳统计:")
            print(f"   跳过(无匹配): {s.get('skip_no_match', 0)}")
            print(f"   跳过(过短): {s.get('skip_too_short', 0)}")
            print(f"   跳过(过长): {s.get('skip_too_long', 0)}")
            print(f"   跳过(dur失败): {s.get('skip_dur_fail', 0)}")
            print(f"   截断样本: {trimmed_n}，平均截断长度: {avg_trim:.1f}")
            print(f"   完整使用: {s.get('use_full', 0)}")
            print(f"   总样本访问: {total}")
    print(f"📁 模型保存: {output_dir}")


# ---------- Coqui TTS VITS2 48k 官方标准配置（参数不许改）----------
def get_vits2_48k_config_dict(data_path_str, epochs, chars_from_data):
    """生成 VITS2 48k 官方 config 字典，用于写入 config.json 与训练。"""
    return {
        "model": "vits2",
        "plaintext": True,
        "audio": {
            "sample_rate": 48000,
            "fft_size": 2048,
            "hop_length": 512,
            "win_length": 2048,
            "num_mels": 80,
            "mel_fmin": 40,
            "mel_fmax": 12000,
        },
        "use_speaker_embedding": False,
        "use_sdp": True,
        "noise_scale": 0.335,
        "length_scale": 1.0,
        "batch_size": 32,
        "eval_batch_size": 16,
        "epochs": int(epochs),
        "save_step": 500,
        "print_step": 25,
        "run_eval": False,
        "test_delay_epochs": 9999,
        "num_loader_workers": 4,
        "min_text_len": 1,
        "max_text_len": 50,
        "min_audio_len": int(48000 * 1.5),
        "max_audio_len": int(48000 * 12),
        "datasets": [{
            "formatter": "ljspeech",
            "dataset_name": "codebuddy_48k",
            "path": data_path_str,
            "meta_file_train": "meta_train_vits.txt",
            "meta_file_val": "meta_val_vits.txt",
        }],
        "characters": {"characters": chars_from_data, "pad": "<PAD>", "punctuations": "!'(),-.:;? \\t\\n\\r"},
        "output_path": "",
        "run_name": "vits2_48k",
    }


def _run_vits48k_train(data_path, output_dir, epochs, restore_path=None):
    """
    48k 流程训练：data_path 为 a48_trainer/segments（内含 wav、metadata.csv、train.csv、val.csv 等）+ Coqui VITS2 48k 官方配置。
    不喂 F0/energy、不喂 ASR 时间戳，仅用文本与 48k 音频训练。
    """
    from TTS.tts.configs.vits_config import VitsConfig
    from TTS.tts.configs.shared_configs import CharactersConfig
    from TTS.tts.models.vits import Vits, VitsDataset
    _orig_getitem_48 = VitsDataset.__getitem__
    def _patched_getitem_48(self, idx):
        n = len(self.samples)
        if n == 0:
            raise IndexError("no samples")
        idx = int(idx) % n
        return _orig_getitem_48(self, idx)
    VitsDataset.__getitem__ = _patched_getitem_48
    from TTS.tts.utils.text import tokenizer as _tts_tok_mod
    from TTS.utils.audio import AudioProcessor
    from TTS.tts.datasets import load_tts_samples
    from trainer import Trainer, TrainerArgs
    from trainer.logging import DummyLogger
    from TTS.config.shared_configs import BaseDatasetConfig
    from TTS.tts.utils.text.tokenizer import TTSTokenizer

    data_path = Path(data_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    wavs_sub = data_path / "wavs"
    wavs_sub.mkdir(parents=True, exist_ok=True)
    for w in data_path.glob("*.wav"):
        dest = wavs_sub / w.name
        if not dest.exists() or dest.stat().st_mtime < w.stat().st_mtime:
            dest.write_bytes(w.read_bytes())
    audio_dir = "."
    # 48k：放宽时长/语速过滤，与 config 一致(1.5–12s)，不按语速筛，尽量保留全部数据
    meta_train, meta_val, num_samples, chars_from_data = _prepare_ttsdata_for_train(
        data_path,
        audio_dir,
        min_duration_tts=1.5,
        max_duration_tts=12.0,
        min_cps_tts=0,
    )
    if num_samples == 0 or not chars_from_data:
        print("❌ 无有效训练样本或词表为空，跳过 48k 训练")
        return
    print(f"📊 48k 准备完成: train+val={num_samples}, 词表字符数={len(chars_from_data)}")
    config = VitsConfig()
    config.model = "vits"
    config.output_path = str(output_dir)
    config.run_name = "vits2_48k"
    config.use_phonemes = False
    config.characters = CharactersConfig(
        pad="<PAD>",
        punctuations="!'(),-.:;? \t\n\r",
        characters=chars_from_data,
        phonemes="",
    )
    config.epochs = int(epochs)
    # RTX 5090 优化：24-32GB 显存，可使用更大 batch_size
    config.batch_size = 64  # 5090 显存大，用 64 加速训练
    config.eval_batch_size = 32
    config.save_step = 500
    config.print_step = 25
    config.run_eval = False
    config.test_delay_epochs = 9999
    config.num_loader_workers = 8  # 5090 CPU 核心多，增加数据加载速度
    config.min_text_len = 1
    config.max_text_len = 50
    config.min_audio_len = int(48000 * 1.5)
    config.max_audio_len = int(48000 * 12)
    config.dur_loss_alpha = 10.0
    config.mel_loss_alpha = 50.0  # 提高到 50，改善音频质量
    config.datasets = [
        BaseDatasetConfig(
            formatter="ljspeech",
            dataset_name="codebuddy_48k",
            path=str(data_path),
            meta_file_train=f"{audio_dir}/meta_train_vits.txt",
            meta_file_val=f"{audio_dir}/meta_val_vits.txt",
        )
    ]
    config.test_sentences = [["啊"], ["嗯"], ["好的"]]
    config.audio.sample_rate = 48000
    config.audio.fft_size = 2048
    config.audio.hop_length = 512
    config.audio.win_length = 2048
    config.audio.num_mels = 80
    # 频谱通道数 = fft_size//2+1，须与 posterior_encoder 输入一致
    if hasattr(config, "model_args") and config.model_args is not None:
        config.model_args.out_channels = config.audio.fft_size // 2 + 1  # 2048 -> 1025
    config.audio.mel_fmin = 40
    config.audio.mel_fmax = 12000
    if hasattr(config.audio, "min_level_db"):
        config.audio.min_level_db = -100
    if hasattr(config.audio, "do_sound_norm"):
        config.audio.do_sound_norm = True
    if hasattr(config.audio, "signal_norm"):
        config.audio.signal_norm = True
    if hasattr(config.audio, "symmetric_norm"):
        config.audio.symmetric_norm = True
    # 上采样乘积 = hop_length 512：8*8*4*2 = 512
    config.vits = {
        "inter_channels": 192,
        "hidden_channels": 192,
        "filter_channels": 768,
        "n_heads": 2,
        "n_layers": 6,
        "kernel_size": 3,
        "p_dropout": 0.1,
        "resblock": "1",
        "resblock_kernel_sizes": [3, 7, 11],
        "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        "upsample_rates": [8, 8, 4, 2],
        "upsample_initial_channel": 512,
        "upsample_kernel_sizes": [16, 16, 8, 4],
        "n_layers_q": 3,
        "use_spectral_norm": False,
    }
    if hasattr(config, "model_args") and config.model_args is not None:
        config.model_args.upsample_rates_decoder = [8, 8, 4, 2]
        config.model_args.upsample_kernel_sizes_decoder = [16, 16, 8, 4]
    config.train = {"seg_len": 8192, "port": 5000, "c_mel": 35, "c_kl": 1.0, "c_commit": 1.0, "c_reconstruct": 1.0}
    # 抗电锯声训练策略：初始 lr=0.0001（降低以提高稳定性），余弦退火后降至 40%
    config.lr = 1e-4   # 0.0001 - 降低学习率以减少电锯声
    config.lr_gen = config.lr
    config.lr_disc = config.lr
    config.disc_loss_alpha = 1.0
    config.gen_loss_alpha = 1.0
    config.optimizer_params = {"betas": [0.8, 0.99], "eps": 1e-09, "weight_decay": 0.0}
    t_max = int(epochs)
    eta_min = config.lr * 0.4  # 500 轮结束时 LR = 40% 初始值
    config.lr_scheduler = "CosineAnnealingLR"
    config.lr_scheduler_params = {"T_max": t_max, "eta_min": eta_min}
    config.lr_scheduler_gen = "CosineAnnealingLR"
    config.lr_scheduler_gen_params = {"T_max": t_max, "eta_min": eta_min}
    config.lr_scheduler_disc = "CosineAnnealingLR"
    config.lr_scheduler_disc_params = {"T_max": t_max, "eta_min": eta_min}
    config.scheduler_after_epoch = True
    config.grad_clip = [0.3, 0.3]
    config.use_amp = True
    # 混合精度与 DataLoader：Trainer 读 mixed_precision/precision 以开启 AMP，加速每 step
    config.mixed_precision = True
    config.precision = "fp16"
    config.pin_memory = True
    # batch_size 保持 32（64 已经很大，32 显存更稳），加速主要靠上面 mixed_precision
    config.num_loader_workers = 8
    train_samples, eval_samples = load_tts_samples(config.datasets, eval_split=True, eval_split_size=0.05)
    if not train_samples:
        print("❌ 未加载到训练样本")
        return
    print(f"📌 48k 训练：不使用 F0/energy、不使用 ASR 时间戳，训练 {len(train_samples)} 条, 验证 {len(eval_samples)} 条（batch_size=64, mixed_precision=True, RTX 5090 优化）")
    if not eval_samples and train_samples:
        n_eval = max(1, min(10, len(train_samples) // 10))
        eval_samples = list(train_samples[-n_eval:])
        train_samples = list(train_samples[:-n_eval])
    if not eval_samples and train_samples:
        eval_samples = list(train_samples[:1])
        train_samples = list(train_samples[1:])
    gpu = torch.cuda.is_available()
    ap = AudioProcessor.init_from_config(config)
    tokenizer, config = TTSTokenizer.init_from_config(config)
    n_chars = tokenizer.characters.num_chars
    required_num_chars = n_chars + 1 if tokenizer.add_blank else n_chars
    config.model_args.num_chars = required_num_chars
    _saved_characters = getattr(config, "characters", None)
    if _saved_characters and required_num_chars != n_chars:
        config.characters = None
    model = Vits(config, ap, tokenizer, speaker_manager=None)
    if _saved_characters:
        config.characters = _saved_characters
    if model.args.num_chars < required_num_chars:
        emb = model.text_encoder.emb
        new_emb = torch.nn.Embedding(required_num_chars, emb.embedding_dim, padding_idx=getattr(emb, "padding_idx", None)).to(emb.weight.device)
        with torch.no_grad():
            new_emb.weight[: model.args.num_chars].copy_(emb.weight)
        model.text_encoder.emb = new_emb
        model.args.num_chars = required_num_chars
    model.optimize = None
    if gpu:
        model = model.cuda()
    cfg_path = output_dir / "config.json"
    try:
        cfg_dict = config.to_dict()
    except Exception:
        cfg_dict = get_vits2_48k_config_dict(str(data_path), epochs, chars_from_data)
        cfg_dict["output_path"] = str(output_dir)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg_dict, f, ensure_ascii=False, indent=2)
    print(f"📄 已写入 Coqui VITS2 48k 配置: {cfg_path}")
    continue_dir = str(output_dir) if restore_path else ""
    train_args = TrainerArgs(restore_path=restore_path or "", continue_path=continue_dir, gpu=0 if gpu else None)
    trainer = Trainer(
        train_args, config, config.output_path,
        dashboard_logger=DummyLogger(),
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
        training_assets={"audio_processor": ap},
        parse_command_line_args=False,
    )
    trainer.config.run_eval = False
    trainer.config.test_delay_epochs = 9999
    print("🎯 开始 VITS2 48k 训练（无 F0/无 ASR 时间戳）...")
    print(f"   sample_rate=48000, hop_length=512, fft_size=2048, batch_size={config.batch_size}, eval_batch_size={config.eval_batch_size}")
    try:
        trainer.fit()
    except KeyboardInterrupt:
        print("\n⚠️ 训练被中断")
    except BaseException as e:
        import traceback
        traceback.print_exc()
        raise
    print(f"📁 模型保存: {output_dir}")


# ==================== VITS训练器类 ====================
class VITSTrainer:
    """VITS训练器 - 集成数据清洗功能"""
    
    def __init__(self, config):
        self.config = config
        self.data_path = config.get('data_path', './data')
        self.meta_file = config.get('meta_file', 'metadata.txt')
        self.batch_size = config.get('batch_size', 64)
        self.data_cleaned = False
        self.dataset = None
        self.dataloader = None
        self.model = None
        self.optimizer = None
        self.train_csv = None   # 训练集 CSV 路径，由 main 在拆分或选用数据目录后赋值
        self.val_csv = None     # 验证集 CSV 路径

    def _run_build_xdataset_from_labels(self, min_chinese=1, max_samples=0, force_rebuild=False):
        """从 labels+downloads 重新构建 segments 与 train/val CSV，并生成 segments/meta_train_vits.txt 供清洗使用（支持断点续传）。"""
        if not DATASET_LABELS.is_dir() or not DATASET_DOWNLOADS.is_dir():
            print("⚠️ 未找到 dataset/labels 或 dataset/downloads，跳过从 labels 重新加载（使用已有数据）")
            return False
        print("🔄 从 labels 重新加载数据（断点续传，目标 %d 条，仅保留 1.5～20s 不合并不拆分）..." % LOOPMAX)
        ok = build_dataset_from_labels(
            min_chinese=min_chinese,
            min_duration=1.5,   # 与 CleanConfig.MIN_DURATION 一致
            max_duration=20.0,  # 与 CleanConfig.MAX_DURATION 一致，不拆分长音频
            max_samples=max_samples or 0,
            skip_quality_check=True,
            force_rebuild=force_rebuild,
        )
        if not ok:
            print("⚠️  未产生数据，继续使用已有数据")
            return False
        # 根据新生成的 train.csv / val.csv 生成 segments/meta_train_vits.txt 供 DataCleaner 使用
        train_csv = ROOT / "train.csv"
        val_csv = ROOT / "val.csv"
        meta_path = ROOT / "segments" / "meta_train_vits.txt"
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        lines = []
        intloop=0
        for csv_path in (train_csv, val_csv):
            if intloop>LOOPMAX:
                break
            intloop+=1
            if not csv_path.exists():
                continue
            if csv_path.stat().st_size == 0:
                continue
            try:
                df = pd.read_csv(csv_path, dtype={"audio_path": str, "text": str}, encoding="utf-8-sig")
            except pd.errors.EmptyDataError:
                continue
            for _, row in df.iterrows():
                ap, text = row.get("audio_path", ""), row.get("text", "")
                if not ap or pd.isna(ap):
                    continue
                stem = Path(ap).stem
                text = _strip_punctuation_for_tts(str(text).strip() if not pd.isna(text) else "")
                lines.append(f"{stem}|speak01|{text}")
        if lines:
            meta_path.write_text("\n".join(lines), encoding="utf-8")
            print(f"✅ 已根据 train/val.csv 生成: {meta_path}（{len(lines)} 条）")
        return True

    def prepare_data(self, skip_cleaning=False, skip_processing=False, min_chinese=1, max_samples=0, force_rebuild=False):
        """
        准备数据 - 可从 labels 加载、执行清洗（质量/合并短/切分长），或仅按时长合并/切分后写入 cleaned_audio。

        Args:
            skip_cleaning: 跳过清洗（不跑 DataCleaner）
            skip_processing: 为 True 时不跑「从 labels 加载、清洗」，仅根据 segments/meta_train_vits.txt
                按时长做合并短音频、切分长音频并输出到 cleaned_audio
            min_chinese: 最少中文字符数
            max_samples: 最大样本数
            force_rebuild: 强制清空 segments 从头构建（默认 True，即数据重新加载完全从头）
        """
        segments_path = Path(self.data_path).resolve()
        cleaned_dir = segments_path / CleanConfig.CLEANED_SUBDIR
        segments_path.mkdir(parents=True, exist_ok=True)
        cleaned_dir.mkdir(parents=True, exist_ok=True)

        # 数据全部重新处理：先从 labels 执行 build_dataset_from_labels（强制重建），再按时长合并/切分
        print("🔄 prepare_data：数据全部重新处理，执行 build_dataset_from_labels...")
        built = self._run_build_xdataset_from_labels(
            min_chinese=min_chinese,
            max_samples=max_samples,
            force_rebuild=False,  # 使用参数传入的值，不强制重建
        )
        if not built:
            print("⚠️ 未执行 build_dataset_from_labels（无 dataset/labels 或 dataset/downloads），将基于已有 segments 做时长处理")

        # 仅按时长合并/切分，不加载、不 ASR、不清洗
        print("📐 仅按时长处理：只保留 1.5～20s 音频，不合并不拆分，输出到 cleaned_audio")
        try:
            _prepare_data_length_only(segments_path, cleaned_dir, val_ratio=0.05, seed=42)
        except (FileNotFoundError, ValueError) as e:
            raise RuntimeError(f"仅按时长处理失败: {e}") from e
        self.data_path = str(cleaned_dir)
        self.meta_file = "cleaned_metadata.txt"
        self.data_cleaned = True

        
        # 加载数据集
        print(f"📂 加载数据集: {self.data_path}")
        self.dataset = VITSDataset(self.data_path, self.meta_file)
        n = len(self.dataset)
        if n == 0 and self.data_cleaned:
            # 清洗后为空时，回退到 segments 原始 meta_train_vits.txt
            segments_path = Path(self.data_path).parent
            fallback_meta = "meta_train_vits.txt"
            fallback_dataset = VITSDataset(segments_path, fallback_meta)
            if len(fallback_dataset) > 0:
                print(f"⚠️ 清洗后无样本，回退使用 segments 原始数据: {segments_path}/{fallback_meta}（{len(fallback_dataset)} 条）")
                self.data_path = str(segments_path)
                self.meta_file = fallback_meta
                self.dataset = fallback_dataset
                n = len(self.dataset)
        if n == 0:
            meta_path = Path(self.data_path) / self.meta_file
            raise ValueError(
                "数据集为空，无法训练。\n"
                f"  当前 data_path = {self.data_path}\n"
                f"  当前 meta_file = {self.meta_file}\n"
                f"  请确认上述路径存在且 {meta_path} 内有有效样本；"
                "处理后的数据应位于 anewtrainer 目录下（segments/cleaned_audio 或 segments）。"
            )
        if torch:
            self.dataloader = DataLoader(
                self.dataset,
                batch_size=self.batch_size,
                shuffle=True,
                num_workers=8,
                pin_memory=True
            )
            # 训练集 / 验证集划分（约 90% / 10%）
            n = len(self.dataset)
            n_val = max(1, min(n // 10, 500))
            n_train = n - n_val
            train_set, val_set = torch.utils.data.random_split(
                self.dataset, [n_train, n_val],
                generator=torch.Generator().manual_seed(42)
            )
            self.train_loader = DataLoader(
                train_set, batch_size=self.batch_size, shuffle=True,
                num_workers=4, pin_memory=True
            )
            self.val_loader = DataLoader(
                val_set, batch_size=self.batch_size, shuffle=False,
                num_workers=2, pin_memory=True
            )
            self._n_train = n_train
            self._n_val = n_val
            # 写入 TTS 所需 train.csv / val.csv 及 meta（供 vits_moaning_trainer 训练逻辑使用）
            data_path = Path(self.data_path)
            train_indices = self.train_loader.dataset.indices
            val_indices = self.val_loader.dataset.indices
            # 使用文件名即可，因 train() 中会将 moaning.ROOT 设为 data_path（cleaned_audio），路径为 ROOT/文件名
            def _row(i):
                s = self.dataset.samples[i]
                return {"audio_path": Path(s["audio"]).name, "text": _strip_punctuation_for_tts(s.get("text", "") or "")}
            train_rows = [_row(i) for i in train_indices]
            val_rows = [_row(i) for i in val_indices]
            train_csv = data_path / "train.csv"
            val_csv = data_path / "val.csv"
            pd.DataFrame(train_rows).to_csv(train_csv, index=False, encoding="utf-8-sig")
            pd.DataFrame(val_rows).to_csv(val_csv, index=False, encoding="utf-8-sig")
            for name, rows in [("meta_train_vits.txt", train_rows), ("meta_val_vits.txt", val_rows)]:
                with open(data_path / name, "w", encoding="utf-8") as f:
                    for r in rows:
                        stem = Path(r["audio_path"]).stem
                        f.write(f"{stem}|speak01|{_strip_punctuation_for_tts(r.get('text','') or '')}\n")
            print(f"✅ 已写入 TTS 数据: {train_csv}, {val_csv}, meta_train_vits.txt, meta_val_vits.txt")
        else:
            self.train_loader = None
            self.val_loader = None
            self._n_train = n
            self._n_val = 0
        print(f"✅ 数据准备完成: 训练集 {self._n_train} 条, 验证集 {self._n_val} 条")
    
    def train(self, epochs=100, log_path=None, config=None, resume_from_run_dir=None):
        """使用本文件内的自包含 VITS 训练逻辑（Coqui TTS）。若 data_path 下已有 train.csv/val.csv 可不执行。
        config 可为 dict，含 train_csv、eval_csv 时会在训练前同步到 trainer。
        resume_from_run_dir 非空时从该 run 目录断点续训（F5 重启后自动检测）。"""
        if config and isinstance(config, dict):
            if config.get("train_csv"):
                self.train_csv = Path(config["train_csv"]) if isinstance(config["train_csv"], str) else config["train_csv"]
            if config.get("eval_csv"):
                self.val_csv = Path(config["eval_csv"]) if isinstance(config["eval_csv"], str) else config["eval_csv"]
        if not torch:
            print("⚠️ PyTorch 不可用，跳过训练循环")
            return
        data_path = Path(self.data_path).resolve()
        if not (data_path / "train.csv").exists() or not (data_path / "val.csv").exists():
            print("⚠️ 未找到 train.csv/val.csv，请先执行  () 或确保数据目录正确")
            return
        if resume_from_run_dir:
            print("🔄 断点续训：从已有 run 目录恢复")
        else:
            print("🆕 从头开始训练：不加载 checkpoint")
        output_dir = VITS_OUTPUT_DIR
        output_dir.mkdir(parents=True, exist_ok=True)
        run_repair=None
        
        _run_vits_train_self_contained(
            data_path, output_dir, int(epochs),
            asr_alignment_dir=None, restore_path=None, continue_from_run_dir=resume_from_run_dir,
        )
        print("\n✅ 训练完成（本文件自包含逻辑）")


# ==================== 主函数 ====================
def main():
    parser = argparse.ArgumentParser(description='VITS Trainer with Data Cleaning & Excel Export')
    
      
    parser.add_argument('--prepare_data', action='store_true',
                        help='是否仅仅准备数据（不带此参数则跳过数据准备，直接训练）') 
    
     
    parser.add_argument('--train_only', action='store_true',
                        help='跳过数据准备与清洗，直接训练（要求 data_path 下已有 train.csv/val.csv/meta）')
    parser.add_argument('--train_contiue', action='store_true',
                        help='在已有 run 目录上断点续训；不传则默认从头训练、新建 run')
    parser.add_argument('--reload_data', action='store_true',
                        help='加载数据时删除 segments，从 dataset/labels+downloads 从头重新处理后再训练（可与 --train_only --train_contiue 合用）')
    parser.add_argument('--loopmax', type=int, default=20000,
                        help='单次从 labels 加载的最大条数上限，默认 20000（2万条）')
    parser.add_argument('--epochs', type=int, default=1500,
                        help='训练轮数，默认 1500')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='最多使用多少条样本（默认 0 不限制；设成 10 等可快速跑通）')
    parser.add_argument('--skip_cleaning', action='store_true', default=True,
                        help='跳过清洗步骤（默认 True）')
    parser.add_argument('--skip_processing', action='store_true', default=True,
                        help='跳过处理步骤（默认 True）')
    args = parser.parse_args()

    # 根据 --loopmax 更新全局上限及衍生常量（供 build_dataset_from_labels 等使用）
    global LOOPMAX, TRAIN_SAMPLES_TARGET, VAL_SAMPLES_TARGET, VAL_SAMPLES, DATASET_SIZE_TARGET
    LOOPMAX = args.loopmax
    TRAIN_SAMPLES_TARGET = int(LOOPMAX * 0.9)
    VAL_SAMPLES_TARGET = int(LOOPMAX * 0.1)
    VAL_SAMPLES = int(LOOPMAX * 0.1)
    DATASET_SIZE_TARGET = LOOPMAX

    # 仅保留上述参数，其余用默认值
    data_path = getattr(args, 'data_path', None) or str(SCRIPT_DIR / "segments")
    args.data_path = data_path
    args.meta_file = getattr(args, 'meta_file', None) or 'cleaned_metadata.txt'
    args.batch_size = getattr(args, 'batch_size', 64)
    args.skip_cleaning = getattr(args, 'skip_cleaning', True)
    args.skip_processing = getattr(args, 'skip_processing', True)
    args.min_chinese = getattr(args, 'min_chinese', 1)
    args.max_samples = args.max_samples if args.max_samples is not None else 0   # 默认 0 不限制，用满 3000/loopmax 条
    args.force_rebuild = getattr(args, 'force_rebuild', False)  # 默认 False：使用断点续传，不清空 segments
    args.val_ratio = getattr(args, 'val_ratio', 0.1)
    args.epochs = getattr(args, 'epochs', 1500)          # 默认 1500 轮

    # 全程日志
    log_dir = SCRIPT_DIR / "trainlog"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_stem = f"train_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log_path = log_dir / f"{log_stem}.txt"
    tee = TeeLogger(sys.stdout, log_path)
    _stdout_orig, _stderr_orig = sys.stdout, sys.stderr
    inner = LossFormatStream(tee)
    epoch_stream = EpochTimingStream(inner)
    sys.stdout = epoch_stream
    sys.stderr = epoch_stream
    try:
        print(f"📄 训练日志已写入: {log_path}")
        print("=" * 60)

        config = {
            'data_path': args.data_path,
            'meta_file': args.meta_file,
            'batch_size': args.batch_size,
        }
        trainer = VITSTrainer(config)
        # 跳过 prepare_data，直接使用已有数据
        if not args.train_only:
            args.prepare_data=True
            if args.prepare_data :
                trainer.prepare_data(
                    skip_cleaning=args.skip_cleaning,
                    skip_processing=args.skip_processing,
                    min_chinese=args.min_chinese,
                    max_samples=args.max_samples,
                    force_rebuild=args.force_rebuild,
                )
                # 仅准备数据则到此结束
                print("=" * 60)
                print(f"📄 完整日志已保存: {log_path}")
                print("✅ 仅准备数据完成（未训练）")
        args.train_only=True
        if args.train_only:
            train_dir = None
            if getattr(args, 'reload_data', False) and DATASET_LABELS.is_dir() and DATASET_DOWNLOADS.is_dir():
                # 从 labels 重建至多 loopmax 条（默认 2 万）后再训练
                segments_dir = ROOT / AUDIO_DIR
                print("🔄 --reload_data：删除 segments，从 dataset/labels + dataset/downloads 重新加载（loopmax=%d）" % LOOPMAX)
                if segments_dir.exists():
                    try:
                        if segments_dir.is_symlink():
                            segments_dir.unlink()
                        else:
                            shutil.rmtree(segments_dir)
                        print("   已清空目录: %s" % segments_dir)
                    except Exception as e:
                        print("⚠️ 无法清空 segments: %s" % e)
                        return
                segments_dir.mkdir(parents=True, exist_ok=True)
                trainer.data_path = str(ROOT / "segments")
                trainer.prepare_data(
                    skip_cleaning=True,
                    skip_processing=False,
                    min_chinese=getattr(args, 'min_chinese', 1),
                    max_samples=0,
                    force_rebuild=True,
                )
                train_dir = Path(trainer.data_path)
                trainer.train_csv = train_dir / "train.csv"
                trainer.val_csv = train_dir / "val.csv"
                config["train_csv"] = str(trainer.train_csv)
                config["eval_csv"] = str(trainer.val_csv)
                print("✅ 已从 labels 重建数据，直接训练: %s" % train_dir)
            if train_dir is None:
                # 直接训练：要求已有 train.csv/val.csv
                data_ready = Path(args.data_path).resolve()
                cleaned_dir = data_ready / CleanConfig.CLEANED_SUBDIR
                if _is_tts_data_ready(data_ready) and not (data_ready / "cleaned_metadata.txt").exists():
                    train_dir = data_ready
                elif cleaned_dir.exists() and (cleaned_dir / "cleaned_metadata.txt").exists():
                    deduce48k = data_ready / getattr(CleanConfig, 'DEDUCED_48K_SUBDIR', 'deduce48k')
                    if deduce48k.exists() and (deduce48k / "cleaned_metadata.txt").exists():
                        train_dir = deduce48k
                        print(f"📂 使用 48K 归一化数据: {train_dir}")
                    else:
                        train_dir = cleaned_dir
                    try:
                        _split_cleaned_meta_to_train_val(train_dir, val_ratio=args.val_ratio)
                    except (FileNotFoundError, ValueError) as e:
                        print(f"❌ 拆分失败: {e}")
                        return
                elif cleaned_dir.exists() and _is_tts_data_ready(cleaned_dir):
                    train_dir = cleaned_dir
                else:
                    print("⚠️ --train_only 要求 data_path 或 data_path/cleaned_audio 下已有 train.csv、val.csv 或 cleaned_metadata.txt")
                    return
            trainer.data_path = str(train_dir)
            trainer.train_csv = train_dir / "train.csv"
            trainer.val_csv = train_dir / "val.csv"
            config["train_csv"] = str(trainer.train_csv)
            config["eval_csv"] = str(trainer.val_csv)
            print(f"✅ 跳过清洗，直接训练: {trainer.data_path}")
            # 默认从头训练；仅当传入 --train_contiue 时从已有 run 断点续训
            if getattr(args, 'train_contiue', False):
                resume_run_dir = _get_latest_run_dir()
                if resume_run_dir:
                    print(f"🔄 断点续训: 从 {resume_run_dir} 恢复")
                else:
                    resume_run_dir = None
                    print("⚠️ 未找到可续训的 run，从头训练")
            else:
                resume_run_dir = None
                print("🆕 从头训练，新建 run")
            trainer.train(epochs=args.epochs, log_path=log_path, config=config, resume_from_run_dir=resume_run_dir)
            print("=" * 60)
            print(f"📄 完整日志已保存: {log_path}")
             
 
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout = _stdout_orig
        sys.stderr = _stderr_orig
        tee.close()





if __name__ == '__main__':
    main()
