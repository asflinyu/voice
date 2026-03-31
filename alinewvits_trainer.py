#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
VITS CodeBuddy Trainer - 集成音频数据清洗功能
包含：数据清洗、Excel报告导出、VITS训练

F5 运行：默认使用本机 ASR 服务（http://127.0.0.1:8000），未启动时会自动拉起，无需每次加载阿里/FunASR 模型。
禁用 ASR 服务改用本地模型时加参数：--no_asr_server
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
LOOPMAX = 15000
# 全局采样率：24K，SOXR 重采样，16 位 PCM 单声道
SAMPLE_RATE = 24000
# 24K 抗电锯声配套：hop_length=600 与 decoder 上采样倍率乘积一致（见 _run_vits_train_self_contained）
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

# ali_newasr 缓存：FunASR 模型加载耗时，同一进程内只加载一次
_ALI_NEWASR_CACHE = None

# 使用 ASR 常驻服务则不需每次加载阿里/FunASR 模型。F5 运行时会优先连本机服务，未启动则自动拉起。
# 默认地址 http://127.0.0.1:8000；可用环境变量 ASR_SERVER_URL 或参数 --asr_server_url 覆盖。
DEFAULT_ASR_SERVER_URL = "http://127.0.0.1:8000"
ASR_SERVER_URL = os.environ.get("ASR_SERVER_URL", "").rstrip("/")
# 远程 ASR 并发数：同时请求多条音频，显著提高效率（建议 4～8，过高可能被服务限流）
ASR_WORKERS = 6


def _call_asr_align_api(audio_path: str, ref_text: str = "") -> dict | None:
    """调用 ASR 常驻服务的 /asr/align 接口。返回解析后的响应 dict，失败返回 None。"""
    if not ASR_SERVER_URL:
        return None
    try:
        import urllib.request
        url = f"{ASR_SERVER_URL}/asr/align"
        data = json.dumps({"audio_path": str(audio_path), "ref_text": ref_text or None}).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            out = json.loads(r.read().decode("utf-8"))
        if out.get("ok"):
            return out
        return None
    except Exception as e:
        print(f"ASR API 调用失败 {audio_path}: {e}")
        return None


def _ensure_asr_server(url: str, wait_ready_seconds: int = 120) -> bool:
    """若 ASR 服务未就绪则自动启动 asr_server，等待模型加载完成；若已在运行则直接使用不重复启动。返回是否就绪。"""
    import urllib.request
    from urllib.parse import urlparse
    health = f"{url.rstrip('/')}/health"
    try:
        req = urllib.request.Request(health)
        with urllib.request.urlopen(req, timeout=3) as r:
            if json.loads(r.read().decode("utf-8")).get("ready"):
                print("✅ ASR 服务已就绪（已在运行），跳过启动")
                return True
    except Exception:
        pass
    parsed = urlparse(url)
    port = parsed.port or 8000
    print(f"🔄 ASR 服务未就绪，正在启动 asr_server（端口 {port}），模型加载约 1～2 分钟…")
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "asr_server:app", "--host", "127.0.0.1", "--port", str(port)],
            cwd=str(SCRIPT_DIR),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
    except Exception as e:
        print(f"⚠️ 启动 ASR 服务失败: {e}，将使用本地加载模型")
        return False
    for _ in range(wait_ready_seconds // 2):
        time.sleep(2)
        try:
            with urllib.request.urlopen(urllib.request.Request(health), timeout=3) as r:
                if json.loads(r.read().decode("utf-8")).get("ready"):
                    print("✅ ASR 服务已就绪")
                    return True
        except Exception:
            pass
        if proc.poll() is not None:
            err = (proc.stderr and proc.stderr.read()) or b""
            print(f"⚠️ ASR 服务进程已退出: {err.decode('utf-8', errors='ignore')[:500]}")
            return False
    print("⚠️ ASR 服务启动超时，将使用本地加载模型")
    try:
        proc.terminate()
    except Exception:
        pass
    return False


def _is_tts_data_ready(path):
    """判断目录下是否已有 TTS 所需 train.csv、val.csv、meta_train_vits.txt，无需再准备数据。"""
    p = Path(path)
    return (
        (p / "train.csv").exists()
        and (p / "val.csv").exists()
        and (p / "meta_train_vits.txt").exists()
    )


def _get_train_data_path(base_path):
    """返回可直接用于训练的 data_path：优先 cleaned_audio，否则 base_path（若已具备 TTS 数据）。"""
    base = Path(base_path).resolve()
    if _is_tts_data_ready(base):
        return base
    return base
    # cleaned = base / "cleaned_audio"
    # if cleaned.is_dir() and _is_tts_data_ready(cleaned):
    #     return cleaned
    return None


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


# 用于每轮计时：在 EVAL PERFORMANCE 块后注入「本轮时间 | 加载数据 | 累计时间」
_vits_epoch_timing = {"train_start": None, "last_epoch_end": None}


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
    """在每轮 EVAL PERFORMANCE 块后注入：本轮训练时间、加载数据时间、累计时间。"""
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
        if self._epoch_dur is None and self._total_dur is None:
            return
        epoch_s = self._epoch_dur if self._epoch_dur is not None else 0.0
        total_s = self._total_dur if self._total_dur is not None else 0.0
        total_min = total_s / 60.0
        loader_s = f"{self._loader_time:.3f}" if self._loader_time is not None else "—"
        step_s = f"{self._step_time:.2f}" if self._step_time is not None else "—"
        line = (
            f"  [Epoch 计时] 本轮训练: {epoch_s:.1f}s | "
            f"加载数据: {loader_s}s/step | step: {step_s}s | "
            f"累计: {total_min:.1f}min\n"
        )
        self._out.write(line)

    def write(self, data):
        self._buf += data
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            plain = self._strip_ansi(line)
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
    # 时长限制（硬性规则）；目标 3-6 秒，>6 秒强制切分而非丢弃
    MIN_DURATION = 0.5          # 低于此值直接丢弃
    MAX_DURATION = 6.0          # 高于此值在 ASR gap 处切分（不丢弃）
    SPLIT_TARGET_MIN = 3.0      # 切分后每段目标最小时长
    SPLIT_TARGET_MAX = 6.0      # 切分后每段目标最大时长
    SPLIT_GAP_THRESHOLDS = (1.0, 0.8, 0.5)  # 切点优先在 gap>1s, >0.8s, >0.5s
    # 短音频合并配置
    MERGE_SHORT_ENABLED = True  # 启用 0.5-3 秒短音频合并
    MERGE_SHORT_MIN = 0.5       # 可合并的最短时长
    MERGE_SHORT_MAX = 3.0       # 可合并的最长时长（0.5-3秒均参与合并）
    MERGE_MAX_COUNT = 2         # 一次最多合并几个音频
    MERGE_GAP_SECONDS = 0.3     # 合并时音频间的间隔（秒）
    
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
    DEDUCED_24K_SUBDIR = "deduce24k"   # 24K 归一化后的输出目录，训练时优先使用此目录
    BACKUP_SUBDIR = "backup_original"

    # 音频输出格式（与 TTS 训练一致）：24K 单声道 16 位 PCM
    SAMPLE_RATE = 24000
    CHANNELS = 1

    # 底噪/电流声去除
    HIGHPASS_HZ = 80             # 高通滤波截止频率(Hz)，去除 50/60Hz 工频及低频底噪，0 表示关闭
    ENABLE_DENOISE = True        # 是否启用 FFT 频域降噪（进一步削弱底噪）
    AFFTDN_NF = -25              # FFT 降噪噪声底(dB)，越小降噪越强（-25 为适中）
    # 清洗后统一处理：验证 24K 单声道、可选裁剪静音（抗电锯声数据质量）
    ENFORCE_24K_MONO_AFTER_CLEAN = True   # 清洗完成后强制重采样为 24K、转单声道
    TRIM_SILENCE_AFTER_CLEAN = True       # 清洗完成后裁剪首尾静音（top_db，0=不裁）
    TRIM_SILENCE_TOP_DB = 25              # 静音阈值(dB)，低于此视为静音可裁


def _run_normalize_cleaned_audio_dir(cleaned_dir, enforce=True, do_trim=True, do_denoise=True, out_dir=None):
    """对 cleaned_audio 目录下所有 wav 做 24K 单声道+可选裁剪静音+降噪。不碰 ASR/时间戳。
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
        print("   ⚠️ 24K 归一化需要 librosa/soundfile，已跳过")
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
        # 将 cleaned_metadata.txt 复制到 deduce24k，供后续拆分与训练使用
        meta_src = cleaned_dir / "cleaned_metadata.txt"
        if meta_src.exists():
            import shutil
            shutil.copy2(meta_src, dest_dir / "cleaned_metadata.txt")
    if n_ok:
        dest_hint = f" → {dest_dir}" if dest_dir != cleaned_dir else ""
        print(f"   ✅ 24K 单声道+{'裁剪静音+' if do_trim else ''}{'降噪' if do_denoise else ''}: 已处理 {n_ok} 个 wav{dest_hint}")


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

 

def _load_asr_timestamps(ts_path):
    """解析时间戳文件。支持字级(char\\tstart\\tend)和词级(word\\tstart\\tend，百度格式)。
    词级时自动展开为字级：将词的时长按字符数均分。返回 [(char, start, end), ...]"""
    ts_path = Path(ts_path)
    if not ts_path.exists():
        return None
    items = []
    try:
        for line in ts_path.read_text(encoding="utf-8").strip().splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                content = parts[0]
                start = float(parts[1])
                end = float(parts[2])
                n = len(content)
                if n == 0:
                    continue
                if n == 1:
                    items.append((content, start, end))
                else:
                    # 百度词级时间戳：按字符数均分时长
                    dur = (end - start) / n
                    for i, c in enumerate(content):
                        s = start + i * dur
                        e = start + (i + 1) * dur
                        items.append((c, s, e))
        return items if items else None
    except Exception:
        return None


def _build_alignasr_from_existing(segments_dir, meta_file):
    """从已有 asr_alignment/*.txt 和 meta 生成 segments/alignasr.txt（跳过清洗时使用）"""
    segments_dir = Path(segments_dir)
    asr_dir = segments_dir / "asr_alignment"
    meta_path = segments_dir / meta_file
    alignasr_path = segments_dir / "alignasr.txt"
    if not asr_dir.exists() or not meta_path.exists():
        return
    # 加载 meta: stem|speaker|text
    ref_by_stem = {}
    for line in meta_path.read_text(encoding="utf-8").strip().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split("|", 2)
        if len(parts) >= 3:
            ref_by_stem[parts[0].strip()] = parts[-1].strip()
    lines = []
    for i, ts_file in enumerate(sorted(asr_dir.glob("*.txt"))):
        stem = ts_file.stem
        ref_text = ref_by_stem.get(stem, "")
        timestamps = _load_asr_timestamps(ts_file)
        if not timestamps:
            continue
        asr_text = "".join(t[0] for t in timestamps)
        ts_str = " ".join(f"{c}:{s:.3f}-{e:.3f}" for c, s, e in timestamps)
        lines.append(f"[{i}] 音频={stem}\n原文本={ref_text}\n识别文本={asr_text}\n时间戳={ts_str}\n---\n")
    if lines:
        alignasr_path.write_text("".join(lines), encoding="utf-8")
        print(f"📄 已从已有 ASR 对齐生成: {alignasr_path}")


def _trim_audio_by_timestamps(audio_path, timestamps, output_path, sample_rate=24000, segment_start=None, segment_end=None):
    """根据字级时间戳裁剪音频：取首字 start 到末字 end，去除首尾静音。
    若提供 segment_start/segment_end，则先从原音频提取该区间，再在区间内按 timestamps 裁剪。

    为减少依赖，这里使用标准库 wave + numpy 实现，避免对 librosa/soundfile 的强依赖。
    """
    if not timestamps or len(timestamps) < 1:
        return False
    try:
        import wave
        import numpy as _np

        audio_path = str(audio_path)
        with wave.open(audio_path, "rb") as wf:
            sr = wf.getframerate()
            n_channels = wf.getnchannels()
            n_frames = wf.getnframes()
            audio_bytes = wf.readframes(n_frames)

        if sr <= 0:
            sr = sample_rate
        sample_rate = sr

        wav = _np.frombuffer(audio_bytes, dtype=_np.int16).astype(_np.float32) / 32768.0
        if n_channels > 1:
            wav = wav.reshape(-1, n_channels).mean(axis=1)

        # 先按 segment_start/segment_end 截取
        if segment_start is not None and segment_end is not None:
            start_samp0 = max(0, int(segment_start * sample_rate))
            end_samp0 = min(len(wav), int(segment_end * sample_rate))
            wav = wav[start_samp0:end_samp0]
            offset = segment_start
            timestamps = [(c, s - offset, e - offset) for c, s, e in timestamps]

        first_start = timestamps[0][1]
        last_end = timestamps[-1][2]
        start_samp = int(first_start * sample_rate)
        end_samp = int(last_end * sample_rate)
        start_samp = max(0, min(start_samp, len(wav) - 1))
        end_samp = max(start_samp + 1, min(end_samp, len(wav)))
        trimmed = wav[start_samp:end_samp]
        if len(trimmed) < 0.3 * sample_rate:
            trimmed = wav

        trimmed = _np.clip(trimmed, -1.0, 1.0)
        trimmed_i16 = (trimmed * 32767).astype(_np.int16)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(trimmed_i16.tobytes())
        return True
    except Exception as e:
        print(f"  ⚠️ 时间戳裁剪失败 {Path(audio_path).name}: {e}")
        return False


def _split_long_item_at_gaps(item, ts_path):
    """将时长>6s 的样本在 ASR gap 处切分为多段（每段 3-6s）。返回 [(item, record_base), ...]。"""
    timestamps = _load_asr_timestamps(ts_path)
    if not timestamps or len(timestamps) < 2:
        return [(item, None)]
    total_dur = timestamps[-1][2] - timestamps[0][1]
    if total_dur <= CleanConfig.MAX_DURATION:
        return [(item, None)]
    orig_text = item.get('text', '')
    orig_chars = list(orig_text)
    # 计算相邻字之间的 gap
    gaps = []
    for i in range(len(timestamps) - 1):
        gap = timestamps[i + 1][1] - timestamps[i][2]
        t_mid = (timestamps[i][2] + timestamps[i + 1][1]) / 2
        gaps.append((i + 1, gap, t_mid))
    # 按 gap 从大到小排序，优先在长 gap 处切
    gaps_sorted = sorted(gaps, key=lambda x: -x[1])
    thresholds = CleanConfig.SPLIT_GAP_THRESHOLDS
    t_min, t_max = CleanConfig.SPLIT_TARGET_MIN, CleanConfig.SPLIT_TARGET_MAX
    segments = []
    start_idx = 0
    start_time = timestamps[0][1]
    while start_idx < len(timestamps):
        end_time = timestamps[-1][2]
        seg_dur = end_time - start_time
        if seg_dur <= t_max:
            segments.append((start_idx, len(timestamps), start_time, end_time))
            break
        best_cut = None
        for thresh in thresholds:
            for cut_idx, gap, t_mid in gaps_sorted:
                if cut_idx <= start_idx or cut_idx >= len(timestamps):
                    continue
                if gap < thresh:
                    continue
                seg1_end = timestamps[cut_idx - 1][2]
                seg2_start = timestamps[cut_idx][1]
                seg1_dur = seg1_end - start_time
                seg2_dur = end_time - seg2_start
                if t_min <= seg1_dur <= t_max and t_min <= seg2_dur <= t_max:
                    best_cut = (cut_idx, (seg1_end + seg2_start) / 2)
                    break
            if best_cut:
                break
        if not best_cut:
            for cut_idx, gap, t_mid in gaps_sorted:
                if cut_idx <= start_idx or cut_idx >= len(timestamps):
                    continue
                seg1_end = timestamps[cut_idx - 1][2]
                seg2_start = timestamps[cut_idx][1]
                seg1_dur = seg1_end - start_time
                seg2_dur = end_time - seg2_start
                if seg1_dur >= t_min and seg2_dur >= t_min:
                    best_cut = (cut_idx, (seg1_end + seg2_start) / 2)
                    break
        if not best_cut:
            break
        cut_idx, t_mid = best_cut
        segments.append((start_idx, cut_idx, start_time, t_mid))
        start_idx = cut_idx
        start_time = t_mid
    if len(segments) <= 1:
        return [(item, None)]
    stem = Path(item['audio_file']).stem
    results = []
    for idx, (i0, i1, t0, t1) in enumerate(segments):
        sub_ts = timestamps[i0:i1]
        sub_text = "".join(t[0] for t in sub_ts)
        sub_item = {
            'audio_file': f"{stem}_part{idx}.wav",
            'text': sub_text,
            '_is_split': True,
            '_source_audio': item['audio_file'],
            '_split_start': t0,
            '_split_end': t1,
            '_timestamps': sub_ts,
            '_split_idx': idx,
            '_output_stem': f"{stem}_part{idx}",
        }
        results.append((sub_item, {'split_from': stem, 'part': idx}))
    return results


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
        
        # 尝试添加更多item（最多到max_merge_count个）
        while j < len(sorted_items) and len(candidates) < max_merge_count:
            next_item, next_dur = sorted_items[j]
            # 合并后总时长（含间隔）不超过MAX_DURATION（6秒）
            potential_total = total_duration + next_dur + gap_seconds
            if potential_total <= CleanConfig.MAX_DURATION:
                candidates.append((next_item, next_dur))
                total_duration = potential_total
                j += 1
            else:
                break
        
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
            # 若所有被合并的片段都有 _timestamps，则同步合并时间戳，供后续写入新的 ts 文件
            merged_ts = []
            offset = 0.0
            all_have_ts = True
            for idx_c, (it, dur) in enumerate(candidates):
                ts = it.get('_timestamps')
                if not ts:
                    all_have_ts = False
                    break
                for c_ch, s, e in ts:
                    merged_ts.append((c_ch, s + offset, e + offset))
                if idx_c < len(candidates) - 1:
                    offset += float(dur) + float(gap_seconds)
            if all_have_ts and merged_ts:
                merged_item['_timestamps'] = merged_ts
            merged_results.append(merged_item)
            merge_id += 1
            i = j  # 跳过已合并的items
        else:
            # 无法合并，保留原item
            merged_results.append(current_item)
            i += 1
    
    return merged_results


def _merge_audio_files(input_paths, output_path, gap_seconds=0.3, sample_rate=24000):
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


def _split_long_audio_by_duration(audio_path, text, duration, output_dir, stem_base, chunk_duration=None, sample_rate=24000):
    """
    仅按时长将长音频切分为多段（不依赖 ASR 时间戳），文本按时长比例均分到各段。
    用于 skip_processing 模式下无时间戳时的长音频处理。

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
    """数据清洗主类 - 使用 ASR 字级时间戳裁剪，无降噪/语速/语调校正"""

    def __init__(self, input_dir, meta_file, asr_alignment_dir=None):
        # TTS.utils.audio.AudioProcessor 参数（用于 trim_silence / stft 等）
        tts_audio_config = {
            "sample_rate": 24000,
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
        # 时间戳必须放在 segments/asr_alignment，仅从此目录读取
        self.asr_alignment_dir = self.input_dir / "asr_alignment"
        self.stats = defaultdict(int)
        self.detailed_records = []
        self.checker = AudioChecker()
        self.tts_ap = TTSAudioProcessor(**tts_audio_config) if TTSAudioProcessor else None
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def tts_deducenoisefromwav_with_utils(
        wav: np.ndarray,
        noise_reduction_strength: float = 0.1,
        speed_range: tuple = (0.95, 1.05),
        pitch_range: tuple = (-2, 2),
        seed: int = 42,
        sample_rate: int = 24000,
    ) -> np.ndarray:
        """
        轻量降噪 + 时长/语调正则化。使用 TTS.utils 的 stft/istft 与 librosa 的变速变调。
        """
        random.seed(seed)
        np.random.seed(seed)
        fft_size, hop_length, win_length = 1024, 384, 1024

        # 步骤1：轻量降噪（TTS.utils stft/istft 或 librosa）
        def light_denoise(wav_data, strength):
            if tts_stft is not None and tts_istft is not None:
                S = tts_stft(y=wav_data, fft_size=fft_size, hop_length=hop_length, win_length=win_length)
            else:
                import librosa
                S = librosa.stft(wav_data, n_fft=fft_size, hop_length=hop_length, win_length=win_length)
            mag, phase = np.abs(S), np.angle(S)
            noise_mag = np.min(mag, axis=1, keepdims=True)
            denoised_mag = np.maximum(mag - strength * noise_mag, 0)
            denoised_S = denoised_mag * np.exp(1j * phase)
            if tts_istft is not None:
                return tts_istft(y=denoised_S, hop_length=hop_length, win_length=win_length)
            import librosa
            return librosa.istft(denoised_S, hop_length=hop_length, win_length=win_length)

        wav_denoised = light_denoise(wav, noise_reduction_strength)

        # 步骤2：时长正则化（librosa time_stretch）
        import librosa
        speed_factor = random.uniform(speed_range[0], speed_range[1])
        wav_speed = librosa.effects.time_stretch(wav_denoised, rate=speed_factor)

        # 步骤3：语调正则化（librosa pitch_shift）
        pitch_shift = random.uniform(pitch_range[0], pitch_range[1])
        wav_pitch = librosa.effects.pitch_shift(wav_speed, sr=sample_rate, n_steps=pitch_shift, bins_per_octave=12)

        # 步骤4：长度对齐
        if len(wav_pitch) > len(wav):
            wav_aug = wav_pitch[: len(wav)]
        else:
            wav_aug = np.pad(wav_pitch, (0, len(wav) - len(wav_pitch)), mode="constant")
        return wav_aug.astype(wav.dtype) if wav.dtype != np.float32 else wav_aug.astype(np.float32)

    @staticmethod
    def tts_deducenoisefromwav_with_utils(wav_path, output_path=None, strength=0.1, sample_rate=24000):
        """
        基于 TTS.utils 的 stft/istft 对 wav 文件做轻量降噪，覆盖原文件或写入 output_path。
        """
        wav_path = Path(wav_path)
        if not wav_path.exists():
            return False
        out_path = Path(output_path) if output_path else wav_path
        fft_size, hop_length, win_length = 1024, 384, 1024

        def light_denoise(wav_data, s):
            if tts_stft is not None and tts_istft is not None:
                S = tts_stft(y=wav_data, fft_size=fft_size, hop_length=hop_length, win_length=win_length)
            else:
                import librosa
                S = librosa.stft(wav_data, n_fft=fft_size, hop_length=hop_length, win_length=win_length)
            mag, phase = np.abs(S), np.angle(S)
            noise_mag = np.min(mag, axis=1, keepdims=True)
            denoised_mag = np.maximum(mag - s * noise_mag, 0)
            denoised_S = denoised_mag * np.exp(1j * phase)
            if tts_istft is not None:
                return tts_istft(y=denoised_S, hop_length=hop_length, win_length=win_length)
            import librosa
            return librosa.istft(denoised_S, hop_length=hop_length, win_length=win_length)

        try:
            import librosa
            wav, sr = librosa.load(wav_path, sr=sample_rate)
            wav_denoised = light_denoise(wav, strength)
            try:
                import soundfile as sf
                sf.write(out_path, wav_denoised, sr)
            except ImportError:
                import scipy.io.wavfile
                scipy.io.wavfile.write(out_path, sr, (np.clip(wav_denoised, -1, 1) * 32767).astype(np.int16))
            return True
        except Exception as e:
            print(f"  ⚠️ 降噪失败 {wav_path.name}: {e}")
            return False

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

    def _get_ts_path_for_audio(self, audio_file):
        """从 segments/asr_alignment 获取时间戳文件。找不到则代表该音频不可用于训练。"""
        stem = Path(audio_file).stem
        p = self.asr_alignment_dir / f"{stem}.txt"
        return p if p.exists() else None

    def _check_audio_quality_with_details(self, item):
        is_split = item.get('_is_split', False)
        if is_split:
            audio_path = self.input_dir / item['_source_audio']
            ts_path = None
            timestamps = item.get('_timestamps')
        else:
            audio_path = self.input_dir / item['audio_file']
            ts_path = self._get_ts_path_for_audio(item['audio_file'])
            timestamps = None
        text = item.get('text', '')
        record = {
            'filename': item['audio_file'], 'text': text, 'chinese_chars': self._count_chinese_chars(text),
            'duration': 0, 'status': 'unknown', 'fail_reason': '', 'clipping_detected': False,
            'silence_ratio': 0, 'snr_db': 0, 'processed': False, 'output_file': '', 'ts_path': None
        }
        if not is_split and not ts_path:
            # 无时间戳的样本不参与训练：直接过滤
            self.stats['no_ts_file'] = self.stats.get('no_ts_file', 0) + 1
            record['status'] = 'filtered'
            record['fail_reason'] = '无 ASR 时间戳文件'
            return None, record
        elif is_split:
            timestamps = item.get('_timestamps')
            ts_duration = item['_split_end'] - item['_split_start']
            record['ts_path'] = str(self.asr_alignment_dir / f"{item['_output_stem']}.txt")
        else:
            record['ts_path'] = str(ts_path)
            timestamps = _load_asr_timestamps(ts_path)
            if not timestamps:
                self.stats['asr_empty_ts'] = self.stats.get('asr_empty_ts', 0) + 1
                record['status'] = 'filtered'
                record['fail_reason'] = 'ASR 对齐为空（无拼音匹配，不输出音频）'
                return None, record
            item['_timestamps'] = timestamps
            ts_duration = timestamps[-1][2] - timestamps[0][1]
        record['ts_duration'] = round(ts_duration, 2)
        # ASR 文本与原文本对齐检查：支持 1) 前缀匹配（长度一致）2) 子串匹配（规则2 中间匹配段）
        # 时间戳不为空时，必须输出对应音频；仅当完全无匹配才过滤
        if timestamps:
            asr_chars = [t[0] for t in timestamps]
            orig_chars = list(text)
            total_len = max(len(orig_chars), len(asr_chars), 1)
            x_prefix = _prefix_match_len(orig_chars, asr_chars)
            orig_str = "".join(orig_chars)
            asr_str = "".join(asr_chars)
            x_substr = len(asr_str) if (asr_str and asr_str in orig_str) else 0
            x = max(x_prefix, x_substr)
            if x < 1:
                self.stats['asr_mismatch'] = self.stats.get('asr_mismatch', 0) + 1
                record['status'] = 'filtered'
                record['fail_reason'] = 'ASR 与原文本不一致(无前缀或子串匹配)'
                return None, record
            # 未开启“凡有时间戳即参与”时，才按匹配比例过滤
            if not getattr(CleanConfig, 'INCLUDE_ALL_WITH_TIMESTAMP', False):
                if x < total_len * CleanConfig.ASR_MIN_ALIGN_RATIO:
                    self.stats['asr_low_match'] = self.stats.get('asr_low_match', 0) + 1
                    record['status'] = 'filtered'
                    record['fail_reason'] = f'ASR 与原文本匹配比例过低({x}/{total_len} < {CleanConfig.ASR_MIN_ALIGN_RATIO})'
                    return None, record
        if not audio_path.exists():
            record['status'] = 'failed'
            record['fail_reason'] = '文件不存在'
            self.stats['file_not_found'] += 1
            return None, record
        duration = (item['_split_end'] - item['_split_start']) if is_split else self.checker.check_duration(audio_path)
        record['duration'] = round(duration, 2)
        if record.get('ts_path') is None:
            record['ts_duration'] = record['duration']
        # 有时戳且开启“凡有时间戳即参与”时，用截取后时长(ts_duration)判断过短，避免因原文件短而误杀
        eff_duration = duration
        if timestamps and getattr(CleanConfig, 'INCLUDE_ALL_WITH_TIMESTAMP', False):
            eff_duration = max(duration, record.get('ts_duration', 0) or 0)
        if eff_duration < CleanConfig.MIN_DURATION:
            self.stats['too_short'] += 1
            record['status'] = 'filtered'
            record['fail_reason'] = f'时长过短({eff_duration:.2f}s < {CleanConfig.MIN_DURATION}s)'
            return None, record
        if not is_split and duration > CleanConfig.MAX_DURATION:
            self.stats['too_long'] += 1
            record['status'] = 'filtered'
            record['fail_reason'] = f'时长过长({duration:.2f}s > {CleanConfig.MAX_DURATION}s)，应在切分阶段处理'
            return None, record
        if CleanConfig.MIN_CHINESE_CHARS > 0:
            chinese_count = len(timestamps) if timestamps else record['chinese_chars']
            if chinese_count < CleanConfig.MIN_CHINESE_CHARS:
                self.stats['skipped_chinese'] += 1
                record['status'] = 'filtered'
                record['fail_reason'] = f'中文字符不足({chinese_count} < {CleanConfig.MIN_CHINESE_CHARS})'
                return None, record
        # 时长-文本对齐检查：有 ASR 时间戳时用 ts_duration。开启“凡有时间戳即参与”时跳过此项（时间戳已做截取）
        chinese_count = record['chinese_chars']
        if timestamps:
            chinese_count = len(timestamps)  # 实际输出为时间戳对应字符
        if chinese_count > 0 and not getattr(CleanConfig, 'INCLUDE_ALL_WITH_TIMESTAMP', False):
            ts_dur = record.get('ts_duration', duration)
            min_reasonable = chinese_count * 0.05
            check_dur = duration if (ts_dur < min_reasonable and ts_dur > 0) else ts_dur
            expected_min = chinese_count * CleanConfig.DURATION_PER_CHAR_MIN
            expected_max = chinese_count * CleanConfig.DURATION_PER_CHAR_MAX
            r = CleanConfig.ALIGN_STRICT_RATIO
            if check_dur < expected_min * r or check_dur > expected_max / r:
                self.stats['misaligned'] = self.stats.get('misaligned', 0) + 1
                record['status'] = 'filtered'
                record['fail_reason'] = (
                    f'时长与文本长度不匹配(疑似未对齐): {check_dur:.2f}s, '
                    f'约{chinese_count}字预期{expected_min:.2f}-{expected_max:.2f}s'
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
            sr = self.tts_ap.sample_rate if self.tts_ap else 24000
            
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
                # 若合并前的片段都有 _timestamps，则此时 item['_timestamps'] 已由 _merge_short_items 合并好；
                # 在此写出新的时间戳文件，保证合并后的音频也拥有完整的字级时间戳
                merged_ts = item.get('_timestamps')
                if merged_ts:
                    self.asr_alignment_dir.mkdir(parents=True, exist_ok=True)
                    stem = item.get('_output_stem') or Path(item['audio_file']).stem
                    ts_path = self.asr_alignment_dir / f"{stem}.txt"
                    ts_path.write_text(
                        "\n".join(f"{c}\t{s:.3f}\t{e:.3f}" for c, s, e in merged_ts),
                        encoding="utf-8",
                    )
                    record['ts_path'] = str(ts_path)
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
        sr = self.tts_ap.sample_rate if self.tts_ap else 24000
        success = False

        # 1. 优先使用 ASR 字级时间戳裁剪（a1.py 输出格式）
        timestamps = item.get('_timestamps')
        if timestamps:
            if is_split:
                success = _trim_audio_by_timestamps(
                    input_path, timestamps, output_path, sample_rate=sr,
                    segment_start=item['_split_start'], segment_end=item['_split_end']
                )
            else:
                success = _trim_audio_by_timestamps(input_path, timestamps, output_path, sample_rate=sr)
            if success:
                record['trim_method'] = 'asr_timestamps'
                if is_split:
                    # 写入切分段的 ASR 对齐文件（时间戳相对本段起点）
                    self.asr_alignment_dir.mkdir(parents=True, exist_ok=True)
                    offset = item['_split_start']
                    rel_ts = [(c, s - offset, e - offset) for c, s, e in timestamps]
                    ts_path = self.asr_alignment_dir / f"{item['_output_stem']}.txt"
                    ts_path.write_text("\n".join(f"{c}\t{s:.3f}\t{e:.3f}" for c, s, e in rel_ts), encoding="utf-8")

        # 2. 无时间戳或时间戳裁剪失败时的保守回退：直接复制原始音频到输出目录
        if not success:
            try:
                shutil.copy2(input_path, output_path)
                success = True
                record['trim_method'] = 'copy_original'
            except Exception as e:
                print(f"  ⚠️ 保守裁剪失败: {e}")

        if success and output_path.exists():
            record['processed'] = True
            record['output_file'] = str(output_path.relative_to(self.input_dir))
            record['duration'] = round(self.checker.check_duration(output_path), 2)
            # 使用 ASR 时间戳裁剪时，文本取时间戳中的字符（只保留识别成功的前缀，与音频一致）
            text_out = ("".join(t[0] for t in timestamps) if timestamps
                        and record.get('trim_method') == 'asr_timestamps' else item['text'])
            return {'audio_file': str(output_path.relative_to(self.input_dir)), 'text': text_out}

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
                f.write(f"{item['audio_file']}|{item['text']}\n")
        return output_meta

    def _normalize_cleaned_audio_24k_mono_denoise_trim(self):
        """清洗完成后：24K 单声道+降噪+裁剪静音，结果写入 segments/deduce24k，训练时使用 deduce24k。"""
        if not getattr(CleanConfig, 'ENFORCE_24K_MONO_AFTER_CLEAN', True):
            return
        deduce24k = self.input_dir / getattr(CleanConfig, 'DEDUCED_24K_SUBDIR', 'deduce24k')
        _run_normalize_cleaned_audio_dir(
            self.output_dir,
            enforce=True,
            do_trim=getattr(CleanConfig, 'TRIM_SILENCE_AFTER_CLEAN', True) and getattr(CleanConfig, 'TRIM_SILENCE_TOP_DB', 25) > 0,
            do_denoise=getattr(CleanConfig, 'ENABLE_DENOISE', True),
            out_dir=deduce24k,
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
            ['无时间戳文件', self.stats.get('no_ts_file', 0), ''],
            ['ASR与原文本不一致', self.stats.get('asr_mismatch', 0), ''],
            ['ASR匹配比例过低', self.stats.get('asr_low_match', 0), ''],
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

    def _run_detect_asr(self, metadata):
        """使用 a1.py 的 FunASR 算法获取时间戳，误差>10%则不生成时间戳文件。时间戳写入 segments/asr_alignment。
        若设置了环境变量 ASR_SERVER_URL，则请求远程 ASR 服务，不本地加载模型。"""
        global _ALI_NEWASR_CACHE
        if self.asr_alignment_dir.is_symlink():
            self.asr_alignment_dir.unlink()
        self.asr_alignment_dir.mkdir(parents=True, exist_ok=True)
        alignasr_path = self.input_dir / "alignasr.txt"
        asrcontents = alignasr_path.read_text(encoding="utf-8") if alignasr_path.exists() else ""
        n_already = len(asrcontents.split("音频="))
        n_new, skipped_err, failed = 0, 0, 0

        # 使用远程 ASR 服务（模型常驻内存，训练器不加载）
        if ASR_SERVER_URL:
            try:
                import urllib.request
                req = urllib.request.Request(f"{ASR_SERVER_URL}/health")
                with urllib.request.urlopen(req, timeout=5) as r:
                    ok = json.loads(r.read().decode("utf-8")).get("ready", False)
                if not ok:
                    print(f"⚠️ ASR 服务 {ASR_SERVER_URL} 未就绪（模型未加载），请先启动: cd 本目录 && python asr_server.py")
                    return
            except Exception as e:
                print(f"⚠️ 无法连接 ASR 服务 {ASR_SERVER_URL}，请先启动: python asr_server.py 或 uvicorn asr_server:app --port 8000\n  错误: {e}")
                return
            print(f"📡 使用远程 ASR 服务 {ASR_SERVER_URL}（不加载本地模型，并发 {ASR_WORKERS} 路），时间戳输出: {self.asr_alignment_dir}")
            sys.stdout.flush()
            # 构建待处理列表（跳过已有对齐、缺失文件）
            todo = []
            for i, item in enumerate(metadata):
                if i > LOOPMAX:
                    break
                audio_file = item["audio_file"]
                ref_text = item.get("text", "")
                stem = Path(audio_file).stem
                if asrcontents is not None and asrcontents.find(f"音频={stem}") != -1:
                    continue
                audio_path = self.input_dir / audio_file
                if not audio_path.exists():
                    failed += 1
                    continue
                todo.append((i, stem, ref_text, str(audio_path.resolve())))
            total_todo = len(todo)
            if total_todo:
                print(f"   ASR 待处理: {total_todo} 条，开始并发请求…")
                sys.stdout.flush()
            # 并发调用 ASR 接口
            from concurrent.futures import ThreadPoolExecutor, as_completed
            results = []  # (i, stem, ref_text, resp or None)
            done_count = 0
            with ThreadPoolExecutor(max_workers=ASR_WORKERS) as ex:
                futures = {ex.submit(_call_asr_align_api, path, ref_text): (i, stem, ref_text) for i, stem, ref_text, path in todo}
                for fut in as_completed(futures):
                    i, stem, ref_text = futures[fut]
                    try:
                        resp = fut.result()
                        results.append((i, stem, ref_text, resp))
                    except Exception:
                        results.append((i, stem, ref_text, None))
                    done_count += 1
                    if total_todo and (done_count <= 3 or done_count % 50 == 0 or done_count == total_todo):
                        print(f"   ASR 进度: 已请求 {done_count}/{total_todo} 条，识别出内容 {resp.get('text', '')}")
                        sys.stdout.flush()
            # 按原顺序写回时间戳与 alignasr
            results.sort(key=lambda x: x[0])
            for i, stem, ref_text, resp in results:
                if not resp or not resp.get("merged"):
                    failed += 1
                    continue
                merged_list = resp["merged"]
                text = resp.get("text", "")
                merged = [(m["c"], m["s"], m["e"]) for m in merged_list]
                alignment = [f"{c}\t{s:.3f}\t{e:.3f}" for c, s, e in merged]
                ts_path = self.asr_alignment_dir / f"{stem}.txt"
                ts_path.write_text("\n".join(alignment), encoding="utf-8")
                ts_str = " ".join(f"{c}:{s:.3f}-{e:.3f}" for c, s, e in merged)
                with open(alignasr_path, "a", encoding="utf-8") as f:
                    f.write(f"[{n_already}] 音频={stem}\n原文本={ref_text}\n识别文本={text}\n时间戳={ts_str}\n---\n")
                n_already += 1
                n_new += 1
            if n_new or todo:
                print(f"   ASR 进度: 新生成 {n_new}, 失败 {failed}, 已跳过已有 {n_already - n_new} 条")
            if n_new == 0 and metadata:
                meta_name = self.meta_file.name if hasattr(self.meta_file, "name") else Path(self.meta_file).name
                if not alignasr_path.exists() or alignasr_path.stat().st_size == 0:
                    _build_alignasr_from_existing(self.input_dir, meta_name)
            print(f"   FunASR 完成（远程服务）: 已有对齐跳过 {n_already}, 新生成 {n_new}, 失败 {failed}")
            return

        # 本地加载 FunASR 模型
        if _ALI_NEWASR_CACHE is not None:
            model, _compute_aligned_pinyin_acc = _ALI_NEWASR_CACHE
        else:
            try:
                from ali_newasr import model, _compute_aligned_pinyin_acc
            except ImportError:
                try:
                    sys.path.insert(0, str(SCRIPT_DIR))
                    from ali_newasr import model, _compute_aligned_pinyin_acc
                except ImportError as e:
                    print(f"⚠️ 无法导入 ali_newasr 模块（FunASR Paraformer-Large），跳过 ASR 时间戳生成: {e}")
                    return
            _ALI_NEWASR_CACHE = (model, _compute_aligned_pinyin_acc)
        print(f"📡 开始 FunASR 对齐（ali_newasr.py Paraformer-Large，断点续准备：已有非空对齐文件跳过），时间戳输出: {self.asr_alignment_dir}")
        for i, item in enumerate(metadata):
            if i > LOOPMAX:
                break
            audio_file = item["audio_file"]
            ref_text = item.get("text", "")
            stem = Path(audio_file).stem
            if asrcontents is not None and asrcontents.find(f"[{i}] 音频={stem}") != -1:
                continue
            audio_path = self.input_dir / audio_file
            if not audio_path.exists():
                failed += 1
                continue
            try:
                results = model.generate(input=str(audio_path), batch_size_s=300)
            except Exception as e:
                failed += 1
                continue
            if not results:
                failed += 1
                continue
            result = results[0]
            text = result.get("text", "")
            timestamp = result.get("timestamp", [])
            if not text:
                failed += 1
                continue
            if ref_text:
                chars = list(text.replace(" ", ""))
                acc, n_ref, err, merged = _compute_aligned_pinyin_acc(ref_text, chars, timestamp or [])
                if i % 25 == 0:
                    print(i, ",alignment,ori:", ref_text, ",识别出文本->", text, ",时间戳->", merged)
            else:
                chars = list(text.replace(" ", ""))
                ts_list = timestamp or []
                if ts_list and len(chars) == len(ts_list):
                    merged = [(c, ts[0] / 1000, ts[1] / 1000) for c, ts in zip(chars, ts_list)]
                elif ts_list:
                    total_dur = (ts_list[-1][1] - ts_list[0][0]) / 1000 if len(ts_list) > 1 else 0.1
                    dur_per = total_dur / len(chars) if chars else 0
                    merged = [(c, i * dur_per, (i + 1) * dur_per) for i, c in enumerate(chars)]
                else:
                    dur = 0.1 / len(chars) if chars else 0.1
                    merged = [(c, i * dur, (i + 1) * dur) for i, c in enumerate(chars)]
            alignment = [f"{c}\t{s:.3f}\t{e:.3f}" for c, s, e in merged]
            ts_path = self.asr_alignment_dir / f"{stem}.txt"
            ts_path.write_text("\n".join(alignment), encoding="utf-8")
            ts_str = " ".join(f"{c}:{s:.3f}-{e:.3f}" for c, s, e in merged)
            with open(alignasr_path, "a", encoding="utf-8") as f:
                f.write(f"[{i}] 音频={stem}\n原文本={ref_text}\n识别文本={text}\n时间戳={ts_str}\n---\n")
            n_new += 1
        if n_new == 0 and metadata:
            meta_name = self.meta_file.name if hasattr(self.meta_file, "name") else Path(self.meta_file).name
            if not alignasr_path.exists() or alignasr_path.stat().st_size == 0:
                _build_alignasr_from_existing(self.input_dir, meta_name)
        print(f"   FunASR 完成（断点续准备）: 已有对齐跳过 {n_already}, 新生成 {n_new}, 误差>10%跳过 {skipped_err}, 失败 {failed}")

    def run(self):
        print("=" * 70)
        print("🧹 开始数据清洗流程")
        print("=" * 70)
        self._backup_original()
        metadata = self._load_metadata()
        self._run_detect_asr(metadata)
        self.stats['total'] = len(metadata)
        print(f"📁 加载了 {len(metadata)} 条标注记录")
        if len(metadata) < DATASET_SIZE_TARGET:
            print(f"   💡 当前数据来自 segments/{self.meta_file.name} 的行数。若要训练 {DATASET_SIZE_TARGET} 条，请在该文件中放入至少 {DATASET_SIZE_TARGET} 行（stem|speak01|文本），并保证 segments/ 或 segments/wavs/ 下有对应 .wav")
        # 展开：所有条目均进入质量筛选（含无时间戳的 speak01 等）；长样本可在后续按 ASR gap 切分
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
        ts_used = sum(1 for r in self.detailed_records if r.get("ts_path"))
        if ts_used > 0:
            print(f"📌 其中 {ts_used} 条有 ASR 字级时间戳，将用于精确裁剪（无降噪/语速/语调校正）")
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
                print(f"🔗 短音频合并: 发现 {len(short_items)} 条 0.5-3 秒音频，尝试合并（最多{CleanConfig.MERGE_MAX_COUNT}个/组）...")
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
        self._normalize_cleaned_audio_24k_mono_denoise_trim()
        excel_path = self._generate_excel_report()
        noalign_count, noalign_dir = self._export_noalign_records()
        n_ts = len([r for r in self.detailed_records if r.get('ts_path')])
        print("=" * 70)
        print(f"✅ 清洗完成: {len(cleaned_items)}/{len(metadata)} 保留（仅含 ASR 时间戳的样本参与训练）")
        if getattr(CleanConfig, 'INCLUDE_ALL_WITH_TIMESTAMP', False):
            print(f"📌 已启用「凡有时间戳即参与」：有 ASR 时间戳的样本均保留，未做匹配比例/时长-文本对齐严格过滤")
        print(f"📌 ASR 时间戳: 共 {n_ts} 条有对齐，参与训练 {len(cleaned_items)} 条；无时间戳 {noalign_count} 条已放入 noalign/")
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
    """根据标注文件名找 downloads 下同名音频。支持无空格 stem 与「数字 空格 其余」变体。"""
    downloads_dir = Path(downloads_dir)
    candidates = [basename]
    if basename and basename[0].isdigit():
        i = 0
        while i < len(basename) and basename[i].isdigit():
            i += 1
        if i < len(basename):
            candidates.append(basename[:i] + " " + basename[i:])
    for stem in candidates:
        for ext in (".mp3", ".wav", ".flac", ".m4a"):
            p = downloads_dir / (stem + ext)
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
    line_idx
    for label_file in sorted(DATASET_LABELS.glob("*.txt")):
        total_files += 1
        with open(label_file, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parsed = _parse_label_line(line)
                random_num = random.randint(0, 40)
                if random_num == 0:
                    print(f"第{total_files}个文件，第{line_idx}行: {parsed}")
                    line_idx += 1   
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


def build_dataset_from_labels(min_chinese=1, min_duration=1.0, max_duration=12.0, sample_rate=24000, max_samples=0, skip_quality_check=False, force_rebuild=False):
    """
    从 dataset/labels + dataset/downloads 构建训练数据（支持断点续传）：
    - 只保留标注长度 >= min_chinese 个汉字的样本
    - 只保留时长在 [min_duration, max_duration] 秒的片段（1-12s 供 DataCleaner 合并短/切分长）
    - max_samples>0 时只保留前 max_samples 条（用于快速试训）
    - 从 mp3 切条为 wav 写入 segments，并生成 train.csv / val.csv
    - 断点续传：不删除已有 segments，从中断处继续；force_rebuild=True 时强制清空重建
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
    if _soxr_available():
        print(f"  使用 SOXR 重采样至 {sample_rate}Hz、16 位 PCM 单声道")
    else:
        print(f"  使用 kaiser_best 重采样至 {sample_rate}Hz（建议 pip install soxr 以启用 SOXR）")
    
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
            full_audio, sr = librosa.load(str(mp3_path), sr=sample_rate, mono=True, res_type=res_type)
        except Exception as e:
            skipped_error += 1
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
                print(mp3_path.name,start_samp, end_samp,text,dur)
                segment_wav = full_audio[start_samp:end_samp]
                # 底噪/电流声：高通滤波去除低频（与 CleanConfig.HIGHPASS_HZ 一致）
                highpass_hz = getattr(CleanConfig, 'HIGHPASS_HZ', 80)
                if highpass_hz and highpass_hz > 0 and butter is not None and filtfilt is not None:
                    nyq = 0.5 * sample_rate
                    hp = min(highpass_hz, nyq - 1)
                    if hp > 0:
                        b, a = butter(4, hp / nyq, btype='high')
                        segment_wav = filtfilt(b, a, segment_wav)
                if len(segment_wav) < 0.2 * sr:
                    skipped_duration += 1
                    continue
                seg_name = f"segment_{len(rows):06d}"
                wav_path = segments_dir / f"{seg_name}.wav"
                try:
                    wav_int = (np.clip(segment_wav, -1, 1) * 32767).astype(np.int16)
                    if sf:
                        sf.write(str(wav_path), wav_int, sample_rate)
                    elif scipy_wavfile:
                        scipy_wavfile.write(str(wav_path), sample_rate, wav_int)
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

    if not rows:
        print(f"❌ 从 labels 未得到任何合格样本（汉字>={min_chinese}，时长 {min_duration}-{max_duration}s）")
        print(f"   跳过: 标注<{min_chinese}汉字={skipped_short_text}, 时长不符={skipped_duration}, 重复过多={skipped_duplicate}, 无音频/错误={skipped_no_audio}/{skipped_error}")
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
    print(f"   跳过: 标注<{min_chinese}汉字={skipped_short_text}, 时长不符={skipped_duration}, 重复过多={skipped_duplicate}, 无音频={skipped_no_audio}, 错误={skipped_error}")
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
    # 生成约 2 秒、22050Hz 单声道 16bit 静音 wav
    sr, duration = 22050, 2.0
    n_frames = int(sr * duration)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((b"\x00\x00" * n_frames))
    meta_path.write_text("placeholder|speak01|占位测试\n", encoding="utf-8")
    print("⚠️ 已创建最小占位数据（placeholder.wav + meta_train_vits.txt），请替换为真实数据后重新运行。")


# ==================== 仅按时长合并/切分（不跑 ASR、不跑清洗）====================
def _prepare_data_length_only(segments_path, cleaned_dir, val_ratio=0.05, seed=42):
    """
    根据 segments/meta_train_vits.txt 仅按时长做：短音频合并、长音频按时长切分、其余复制到 cleaned_audio，
    不执行加载 labels、ASR、质量清洗。输出 cleaned_metadata.txt 并拆分为 train/val 与 meta。
    用于 skip_processing=True 时快速得到可训练数据。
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
                "asr_alignment_dir": "",
            })
            ok = trainer._run_build_xdataset_from_labels(min_chinese=1, max_samples=0, force_rebuild=False)
        except Exception:
            ok = False
        # 有些情况下 _run_build_xdataset_from_labels 始终写入 ROOT/segments，下方做一次兜底拷贝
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
    # 分类：短(可合并)、长(需切分)、普通
    short_items = []
    long_items = []
    normal_items = []
    for it in items_with_dur:
        d = it["duration"]
        if CleanConfig.MERGE_SHORT_MIN <= d <= CleanConfig.MERGE_SHORT_MAX and CleanConfig.MERGE_SHORT_ENABLED:
            short_items.append(({"audio_file": it["audio_file"], "text": it["text"]}, d))
        elif d > CleanConfig.MAX_DURATION:
            long_items.append(it)
        else:
            normal_items.append(it)
    # 短音频合并
    merged_entries = []
    if len(short_items) >= 2:
        merged_list = _merge_short_items(
            short_items,
            max_merge_count=CleanConfig.MERGE_MAX_COUNT,
            gap_seconds=CleanConfig.MERGE_GAP_SECONDS,
        )
        merge_id = 0
        for m in merged_list:
            if m.get("_is_merged"):
                src_paths = [Path(s) for s in m["_merge_sources"]]
                src_paths = [p for p in src_paths if p.exists()]
                if len(src_paths) < 2:
                    continue
                out_name = m.get("audio_file", f"merged{merge_id}.wav")
                if not out_name.endswith(".wav"):
                    out_name = out_name + ".wav"
                out_path = cleaned_dir / out_name
                if _merge_audio_files(
                    [str(p) for p in src_paths],
                    out_path,
                    gap_seconds=CleanConfig.MERGE_GAP_SECONDS,
                    sample_rate=CleanConfig.SAMPLE_RATE,
                ):
                    merged_entries.append((out_name, m.get("text", "").strip()))
                merge_id += 1
            else:
                # 未合并的短片段：复制到 cleaned
                src = m.get("audio_file", "")
                if src and Path(src).exists():
                    out_name = Path(src).name
                    shutil.copy2(src, cleaned_dir / out_name)
                    merged_entries.append((out_name, m.get("text", "").strip()))
    else:
        for it, _ in short_items:
            src = it.get("audio_file", "")
            if src and Path(src).exists():
                out_name = Path(src).name
                shutil.copy2(src, cleaned_dir / out_name)
                merged_entries.append((out_name, it.get("text", "").strip()))
    # 长音频按时长切分
    for it in long_items:
        parts = _split_long_audio_by_duration(
            it["audio_file"],
            it["text"],
            it["duration"],
            cleaned_dir,
            Path(it["audio_file"]).stem,
            chunk_duration=CleanConfig.SPLIT_TARGET_MAX,
            sample_rate=CleanConfig.SAMPLE_RATE,
        )
        merged_entries.extend(parts)
    # 普通片段：复制
    for it in normal_items:
        src = it["audio_file"]
        if Path(src).exists():
            out_name = Path(src).name
            shutil.copy2(src, cleaned_dir / out_name)
            merged_entries.append((out_name, it["text"]))
    # 写入 cleaned_metadata.txt
    meta_out = cleaned_dir / "cleaned_metadata.txt"
    with open(meta_out, "w", encoding="utf-8") as f:
        for name, text in merged_entries:
            f.write(f"{name}|{text}\n")
    n_total = len(merged_entries)
    # 拆分为 train/val 并写入 meta_train_vits.txt / meta_val_vits.txt、train.csv、val.csv
    _split_cleaned_meta_to_train_val(cleaned_dir, val_ratio=val_ratio, seed=seed)
    print(f"✅ 仅按时长处理完成: {n_total} 条 → {cleaned_dir}（已合并短、切分长、拆分 train/val）")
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
        audio_file, text = parts[0].strip(), parts[1].strip()
        stem = Path(audio_file).stem
        lines.append((stem, text))
    if not lines:
        # 清洗后 0 条时写入最小占位，避免流程中断
        import wave
        cleaned_dir.mkdir(parents=True, exist_ok=True)
        wav_path = cleaned_dir / "placeholder.wav"
        sr, n_frames = 22050, int(22050 * 2.0)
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
        stem, gender, text = parts[0].strip(), parts[1].strip(), parts[2].strip()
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


def _prepare_ttsdata_for_train(root_path, audio_dir="."):
    """为 TTS 准备 meta 与 wavs 链接，返回 (meta_train, meta_val, num_samples, chars_from_data)。"""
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
    # 计算 duration 并过滤：1.5–7s，语速>=1.5字/秒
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
    if "duration" in train_df.columns:
        train_df = train_df[(train_df["duration"] >= 1.5) & (train_df["duration"] <= 7.0)]
        if "text" in train_df.columns:
            text_lens = train_df["text"].astype(str).str.replace(" ", "", regex=False).str.replace("，", "", regex=False).str.replace("。", "", regex=False).str.len()
            dur = train_df["duration"].replace(0, float("nan"))
            cps = (text_lens / dur).fillna(0)
            train_df = train_df[cps >= 1.5]
        train_df = train_df.reset_index(drop=True)
    if "duration" in val_df.columns:
        val_df = val_df[(val_df["duration"] >= 1.5) & (val_df["duration"] <= 7.0)]
        if "text" in val_df.columns:
            text_lens = val_df["text"].astype(str).str.replace(" ", "", regex=False).str.replace("，", "", regex=False).str.replace("。", "", regex=False).str.len()
            dur = val_df["duration"].replace(0, float("nan"))
            cps = (text_lens / dur).fillna(0)
            val_df = val_df[cps >= 1.5]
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
            text = str(row.get("text", "")).strip()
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


def _get_ts_path_for_sample(audio_file, data_path, asr_alignment_dir=None):
    """从 segments/asr_alignment 获取时间戳文件。找不到则样本不可用于训练。"""
    stem = Path(audio_file).stem
    data_path = Path(data_path).resolve()
    # 先查 data_path 下的 asr_alignment（占位时间戳与 train 同目录），再查上级
    candidates = [data_path / "asr_alignment", data_path.parent / "asr_alignment"]
    if asr_alignment_dir:
        candidates.insert(0, Path(asr_alignment_dir))
    for base in candidates:
        if base:
            p = Path(base) / f"{stem}.txt"
            if p.exists():
                return p
    return None


def _prefix_match_len(orig_chars, asr_chars):
    """计算原文本与 ASR 结果从首字起连续一致的长度。"""
    n = min(len(orig_chars), len(asr_chars))
    for i in range(n):
        if orig_chars[i] != asr_chars[i]:
            return i
    return n


# ==================== 韵律/音高/能量 配置与提取 ====================
# 语速/语调矫正：采用「温和裁剪」——只压掉极端值，保留自然语速与语调，推理时不生成朗读腔。
class ProsodyConfig:
    """F0/语速/能量：温和裁剪语速与语调，避免训练/推理时生成朗读式音频。"""
    # ----- 语速 / Duration（温和裁剪） -----
    target_chars_per_sec = 4.0
    use_per_char_duration_norm = False
    per_char_duration_blend = 0.5
    # 温和裁剪：每字时长限制在 mean±N*std 内，只压极端值；3.0 保留大部分自然语速，避免 2.0 那种朗读腔
    duration_soft_clip_std = 3.0   # 原 None=不裁易留极端；2.0 易成朗读腔；3.0 温和裁剪
    # ----- F0（温和裁剪） -----
    target_f0_mean = 0.0
    target_f0_std = 1.0
    # 温和裁剪：F0 限制在 ±Nσ，只压极端音高；2.5 保留自然语调，避免 1.5 压扁成朗读腔
    f0_retain_std = 2.5   # 原 None=不裁；1.5 易压扁语调；2.5 温和裁剪
    f0_smooth_win = 0   # 保持 0：不平滑，不把自然起伏当噪声抹掉（原 3 易成朗读腔）
    # ----- Energy（温和裁剪） -----
    energy_use_log = True
    energy_retain_std = 2.5   # 温和裁剪能量，只压极端响度，保留自然变化
    # ----- 数据增强：温和、不人为加朗读式抖动 -----
    pitch_jitter_std = 0.0   # 不额外加 pitch 抖动，避免掩盖自然语调
    speed_perturb_range = (0.9, 1.1)
    energy_perturb_std = 0.05   # 轻微扰动即可
    # ----- 开关与路径 -----
    # use_f0_energy=True 时，latent 会加 F0/energy 条件；辅助 loss_f0/loss_energy 督促 z 编码音高/响度，有利于降低 loss_mel
    use_f0_energy = True
    f0_energy_cache_dir = "f0_energy_cache"
    f0_energy_stats_file = "f0_energy_stats.json"


def _extract_f0_energy(audio_path, sample_rate=24000, hop_length=384, win_length=None):
    """从单条音频提取帧级 F0 与能量。F0 用 librosa.yin，能量为帧 RMS。返回 (f0, energy) 均为 1D numpy，长度一致。"""
    win_length = win_length or min(1024, 4 * hop_length)
    try:
        import librosa
        y, sr = librosa.load(str(audio_path), sr=sample_rate, mono=True)
    except Exception:
        return None, None
    n_frames = 1 + (len(y) - win_length) // hop_length
    if n_frames <= 0:
        return None, None
    # F0: librosa.yin 按帧
    try:
        f0, voiced_flag, _ = librosa.yin(
            y, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
            sr=sr, frame_length=win_length, hop_length=hop_length,
            fill_na=0.0,
        )
    except Exception:
        f0 = np.zeros(n_frames, dtype=np.float32)
    # 若长度不一致则裁剪/填充到 n_frames
    if len(f0) > n_frames:
        f0 = f0[:n_frames]
    elif len(f0) < n_frames:
        f0 = np.pad(f0, (0, n_frames - len(f0)), mode="constant", constant_values=0.0)
    # 能量：帧 RMS，用 librosa.util.frame 与 hop 对齐
    try:
        import librosa.util as librosa_util
        frames = librosa_util.frame(np.asarray(y, dtype=np.float32), frame_length=win_length, hop_length=hop_length)
        energy = np.sqrt(np.mean(frames ** 2, axis=0)).astype(np.float32)
    except Exception:
        energy = np.zeros(n_frames, dtype=np.float32)
    if len(energy) > n_frames:
        energy = energy[:n_frames]
    elif len(energy) < n_frames:
        energy = np.pad(energy, (0, n_frames - len(energy)), mode="constant", constant_values=1e-5)
    return f0, energy


def _normalize_f0_log_zscore(f0, global_mean=None, global_std=None, target_mean=0.0, target_std=1.0, retain_std=None):
    """F0: log(f0+1) → z-score → scale+shift；retain_std 表示裁剪到 ±Nσ 保留自然波动。"""
    eps = 1e-6
    log_f0 = np.log(np.asarray(f0, dtype=np.float64) + eps)
    voiced = log_f0 > np.log(eps + 1)
    if global_mean is None:
        global_mean = np.mean(log_f0[voiced]) if np.any(voiced) else 0.0
    if global_std is None:
        global_std = np.std(log_f0[voiced]) if np.any(voiced) and np.sum(voiced) > 1 else 1.0
    if global_std < 1e-8:
        global_std = 1.0
    out = (log_f0 - global_mean) / global_std * target_std + target_mean
    if retain_std is not None and retain_std > 0:
        out = np.clip(out, -retain_std, retain_std)
    return out.astype(np.float32), global_mean, global_std


def _smooth_f0(f0, win=3):
    """对 F0 做短窗中值/均值平滑，抑制重复字或极端跳动；win 为帧数。"""
    if win < 2 or len(f0) < win:
        return f0
    out = np.asarray(f0, dtype=np.float64)
    half = win // 2
    for i in range(len(out)):
        lo, hi = max(0, i - half), min(len(out), i + half + 1)
        segment = out[lo:hi]
        voiced = segment > 1e-6
        if np.any(voiced):
            out[i] = float(np.median(segment[voiced]))
    return out.astype(np.float32)


def _normalize_energy_zscore(energy, global_mean=None, global_std=None, use_log=True, retain_std=None):
    """能量：可选 log(energy+eps) 后 z-score；retain_std 则裁剪到 ±Nσ。"""
    e = np.asarray(energy, dtype=np.float64)
    e = np.clip(e, 1e-8, None)
    if use_log:
        e = np.log(e + 1e-8)
    if global_mean is None:
        global_mean = np.mean(e)
    if global_std is None:
        global_std = np.std(e)
    if global_std < 1e-8:
        global_std = 1.0
    out = (e - global_mean) / global_std
    if retain_std is not None and retain_std > 0:
        out = np.clip(out, -retain_std, retain_std)
    return out.astype(np.float32), global_mean, global_std


def _normalize_energy_zscore_legacy(energy, global_mean=None, global_std=None):
    """兼容旧调用：不 log、不 clip。"""
    return _normalize_energy_zscore(energy, global_mean, global_std, use_log=False, retain_std=None)


def _timestamps_to_token_durations(timestamps, token_ids, add_blank, sample_rate=24000, hop_length=384, target_chars_per_sec=None, char_mean_duration_frames=None, per_char_blend=0.0, char_duration_stats=None, duration_soft_clip_std=None):
    """将 [(char,start,end),...] 转为 token 级帧数。
    - target_chars_per_sec: 整句按目标字/秒缩放；
    - char_mean_duration_frames + per_char_blend: 字级向均长混合；
    - char_duration_stats + duration_soft_clip_std: 软归一化，每字裁剪到 mean±N*std，保留自然波动、抑制极端。"""
    if not timestamps:
        return None
    char_dur_sec = [max(1e-4, ts[2] - ts[1]) for ts in timestamps]
    frames_per_sec = sample_rate / hop_length
    char_dur_frames = [max(1, int(round(d * frames_per_sec))) for d in char_dur_sec]
    if target_chars_per_sec is not None and target_chars_per_sec > 0:
        total_sec = sum(char_dur_sec)
        if total_sec > 1e-6:
            num_chars = len(char_dur_frames)
            actual_cps = num_chars / total_sec
            scale = target_chars_per_sec / actual_cps
            scaled = [max(1, int(round(d * scale))) for d in char_dur_frames]
            char_dur_frames = scaled
    if char_mean_duration_frames and per_char_blend > 0:
        for i, (char, _, _) in enumerate(timestamps):
            mean_f = char_mean_duration_frames.get(char)
            if mean_f is not None:
                blended = per_char_blend * mean_f + (1.0 - per_char_blend) * char_dur_frames[i]
                char_dur_frames[i] = max(1, int(round(blended)))
    # 软归一化：每字裁剪到 mean±(duration_soft_clip_std*std)，保留 ±1~2σ 波动
    if char_duration_stats and duration_soft_clip_std is not None and duration_soft_clip_std > 0:
        for i, (char, _, _) in enumerate(timestamps):
            st = char_duration_stats.get(char)
            if st is not None:
                mean_f, std_f = st["mean"], max(0.5, st["std"])
                lo = max(1, int(mean_f - duration_soft_clip_std * std_f))
                hi = int(mean_f + duration_soft_clip_std * std_f)
                char_dur_frames[i] = max(1, min(hi, max(lo, char_dur_frames[i])))
    n_chars = len(char_dur_frames)
    if add_blank:
        # [blank, c0, blank, c1, ...] -> [0, d0, 0, d1, ...]，共 2*n_chars+1
        expected_tokens = 2 * n_chars + 1
        if len(token_ids) != expected_tokens:
            return None
        token_durs = []
        for i in range(len(token_ids)):
            if i % 2 == 0:
                token_durs.append(0)
            else:
                char_idx = (i - 1) // 2
                token_durs.append(char_dur_frames[char_idx])
        return token_durs
    else:
        if len(token_ids) != n_chars:
            return None
        return char_dur_frames


def _ts_to_token_durations(ts_path, token_ids, add_blank, sample_rate=24000, hop_length=384, target_chars_per_sec=None, char_mean_duration_frames=None, per_char_blend=0.0, char_duration_stats=None, duration_soft_clip_std=None):
    """从文件加载时间戳并转为 token 级帧数。"""
    timestamps = _load_asr_timestamps(ts_path)
    return _timestamps_to_token_durations(timestamps, token_ids, add_blank, sample_rate, hop_length, target_chars_per_sec, char_mean_duration_frames, per_char_blend, char_duration_stats, duration_soft_clip_std)


def _augment_samples_with_ts_path(samples, data_path, asr_alignment_dir=None):
    """为训练样本添加 ts_path，供后续加载时使用。"""
    n = 0
    for s in samples:
        af = s.get("audio_file")
        if af:
            ts = _get_ts_path_for_sample(af, data_path, asr_alignment_dir)
            if ts:
                s["ts_path"] = str(ts)
                n += 1
    return n


def _build_char_duration_stats(samples, data_path, sample_rate=24000, hop_length=384):
    """从所有带 ASR 时间戳的样本统计每个字的时长分布：mean、std（帧数），用于软归一化与字级混合。返回 {char: {"mean": float, "std": float}}。"""
    data_path = Path(data_path).resolve()
    frames_per_sec = sample_rate / hop_length
    char_to_durs_sec = defaultdict(list)
    for s in samples:
        ts_path = s.get("ts_path")
        if not ts_path:
            ts_path = _get_ts_path_for_sample(s.get("audio_file"), data_path)
        if not ts_path or not Path(ts_path).exists():
            continue
        timestamps = _load_asr_timestamps(ts_path)
        if not timestamps:
            continue
        for char, start, end in timestamps:
            char_to_durs_sec[char].append(max(1e-4, end - start))
    out = {}
    for ch, durs in char_to_durs_sec.items():
        if len(durs) < 2:
            mean_sec = float(np.mean(durs))
            out[ch] = {"mean": max(1.0, mean_sec * frames_per_sec), "std": 1.0}
        else:
            durs_f = np.array(durs, dtype=np.float64) * frames_per_sec
            out[ch] = {"mean": float(np.mean(durs_f)), "std": max(0.5, float(np.std(durs_f)))}
    return out


def _build_char_mean_duration(samples, data_path, sample_rate=24000, hop_length=384):
    """兼容：从 char_duration_stats 抽 mean，用于字级混合。"""
    stats = _build_char_duration_stats(samples, data_path, sample_rate, hop_length)
    return {ch: v["mean"] for ch, v in stats.items()}


def _run_f0_energy_preprocess(data_path, samples, sample_rate=24000, hop_length=384):
    """为所有样本提取 F0/energy，做 log-zscore 归一化，写入 cache 并保存全局统计供推理。返回 (cache_dir, stats_path) 或 (None, None)。"""
    data_path = Path(data_path).resolve()
    cache_dir = data_path / getattr(ProsodyConfig, "f0_energy_cache_dir", "f0_energy_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    # 每字 duration 分布（mean+std），用于软裁剪与可选字级混合
    char_stats = _build_char_duration_stats(samples, data_path, sample_rate, hop_length)
    if char_stats:
        with open(cache_dir / "char_duration_stats.json", "w", encoding="utf-8") as f:
            json.dump(char_stats, f, ensure_ascii=False, indent=0)
        print(f"   字级时长分布: {len(char_stats)} 个字 (mean±std)")
        if getattr(ProsodyConfig, "use_per_char_duration_norm", False):
            char_mean = {ch: v["mean"] for ch, v in char_stats.items()}
            with open(cache_dir / "char_mean_duration.json", "w", encoding="utf-8") as f:
                json.dump(char_mean, f, ensure_ascii=False, indent=0)
    # 第一轮：收集全局 log_f0 与 log_energy（若 energy_use_log）统计
    all_log_f0 = []
    all_energy = []
    energy_use_log = getattr(ProsodyConfig, "energy_use_log", True)
    for s in samples:
        af = s.get("audio_file")
        if not af:
            continue
        full_path = data_path / af if not Path(af).is_absolute() else Path(af)
        if not full_path.exists():
            full_path = data_path / "wavs" / Path(af).name
        if not full_path.exists():
            continue
        f0, energy = _extract_f0_energy(str(full_path), sample_rate, hop_length)
        if f0 is None:
            continue
        log_f0 = np.log(np.asarray(f0, dtype=np.float64) + 1e-6)
        voiced = log_f0 > np.log(1e-5 + 1)
        if np.any(voiced):
            all_log_f0.extend(log_f0[voiced].tolist())
        if energy_use_log:
            all_energy.extend(np.log(np.asarray(energy, dtype=np.float64) + 1e-8).tolist())
        else:
            all_energy.extend(energy.tolist())
    if not all_log_f0 and not all_energy:
        return None, None
    f0_mean = float(np.mean(all_log_f0)) if all_log_f0 else 0.0
    f0_std = float(np.std(all_log_f0)) if len(all_log_f0) > 1 else 1.0
    if f0_std < 1e-8:
        f0_std = 1.0
    energy_mean = float(np.mean(all_energy)) if all_energy else 0.0
    energy_std = float(np.std(all_energy)) if len(all_energy) > 1 else 1.0
    if energy_std < 1e-8:
        energy_std = 1.0
    stats = {
        "f0_mean": f0_mean, "f0_std": f0_std,
        "energy_mean": energy_mean, "energy_std": energy_std,
        "sample_rate": sample_rate, "hop_length": hop_length,
    }
    stats_path = data_path / getattr(ProsodyConfig, "f0_energy_stats_file", "f0_energy_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    # 第二轮：归一化并写 cache
    for s in samples:
        af = s.get("audio_file")
        if not af:
            continue
        stem = Path(af).stem
        full_path = data_path / af if not Path(af).is_absolute() else Path(af)
        if not full_path.exists():
            full_path = data_path / "wavs" / Path(af).name
        if not full_path.exists():
            continue
        f0, energy = _extract_f0_energy(str(full_path), sample_rate, hop_length)
        if f0 is None:
            continue
        n_f0, _, _ = _normalize_f0_log_zscore(
            f0, f0_mean, f0_std, ProsodyConfig.target_f0_mean, ProsodyConfig.target_f0_std,
            retain_std=getattr(ProsodyConfig, "f0_retain_std", None),
        )
        if getattr(ProsodyConfig, "f0_smooth_win", 0) > 0:
            n_f0 = _smooth_f0(n_f0, ProsodyConfig.f0_smooth_win)
        n_energy, _, _ = _normalize_energy_zscore(
            energy, energy_mean, energy_std,
            use_log=energy_use_log,
            retain_std=getattr(ProsodyConfig, "energy_retain_std", None),
        )
        np.savez_compressed(
            cache_dir / f"{stem}.npz",
            f0=n_f0.astype(np.float32),
            energy=n_energy.astype(np.float32),
        )
    print(f"   F0/energy 预处理完成: cache={cache_dir}, stats={stats_path}")
    return str(cache_dir), str(stats_path)


def _patch_vits_for_ts_durations(model, config, tokenizer):
    """接入 ASR 时间戳作为 duration 监督：自定义 Dataset + 训练时使用预计算 duration；可选 F0/energy 条件与语速矫正。"""
    from TTS.tts.models.vits import VitsDataset

    sample_rate = getattr(config.audio, "sample_rate", 24000)
    hop_length = getattr(config.audio, "hop_length", 384)
    add_blank = getattr(tokenizer, "add_blank", True)
    data_path = Path(config.datasets[0].path).resolve() if config.datasets else Path(".")
    cache_dir = data_path / getattr(ProsodyConfig, "f0_energy_cache_dir", "f0_energy_cache")
    use_f0_energy = getattr(ProsodyConfig, "use_f0_energy", True) and cache_dir.exists()

    MIN_MATCH_CHARS = 1  # 至少保留 1 个一致字符才参与训练
    TRUNCATE_RATIO = 0.5  # 仅当前缀匹配 < 总长度 50% 时截断，否则用原样

    # 统计：供 preprocess 后打印
    _ts_stats = {"skip_no_match": 0, "skip_too_short": 0, "skip_too_long": 0, "skip_dur_fail": 0, "trimmed": 0, "use_full": 0, "trimmed_chars": []}

    def _apply_prosody_augment(out, self_dataset):
        """训练时对 duration 做 speed perturbation、对 energy 做 perturbation，学分布提高鲁棒性。"""
        if not getattr(self_dataset, "_augment", False):
            return
        sp = getattr(ProsodyConfig, "speed_perturb_range", None)
        if sp and "durations" in out and out["durations"]:
            scale = random.uniform(sp[0], sp[1])
            out["durations"] = [max(1, int(round(d * scale))) for d in out["durations"]]
        if "energy" in out and out["energy"] is not None:
            std = getattr(ProsodyConfig, "energy_perturb_std", 0.0)
            if std > 0:
                e = np.asarray(out["energy"], dtype=np.float32)
                out["energy"] = e * (1.0 + np.random.randn(len(e)).astype(np.float32) * std)

    def _load_f0_energy_for_item(item, end_frame=None):
        """从 cache 加载 F0/energy，若 end_frame 则截断（trimmed 时）。"""
        if not use_f0_energy:
            return None, None
        stem = Path(item.get("audio_file", "")).stem
        npz_path = cache_dir / f"{stem}.npz"
        if not npz_path.exists():
            return None, None
        try:
            data = np.load(npz_path)
            f0 = np.asarray(data["f0"], dtype=np.float32)
            energy = np.asarray(data["energy"], dtype=np.float32)
        except Exception:
            return None, None
        if end_frame is not None and end_frame > 0:
            if len(f0) > end_frame:
                f0 = f0[:end_frame]
                energy = energy[:end_frame]
            elif len(f0) < end_frame:
                f0 = np.pad(f0, (0, end_frame - len(f0)), mode="constant", constant_values=0.0)
                energy = np.pad(energy, (0, end_frame - len(energy)), mode="constant", constant_values=0.0)
        # 数据增强：pitch jitter（F0 小抖动，学分布不学固定值）
        if getattr(ProsodyConfig, "pitch_jitter_std", 0) > 0 and random.random() < 0.5:
            jitter = float(ProsodyConfig.pitch_jitter_std)
            f0 = f0 + np.random.randn(len(f0)).astype(np.float32) * jitter
        return f0, energy

    class VitsDatasetWithDurations(VitsDataset):
        def __getitem__(self, idx):
            out = super().__getitem__(idx)
            item = self.samples[idx]
            ts_path = item.get("ts_path")
            if not ts_path:
                # 无 ts_path 时添加占位 durations，避免 collate 时 KeyError（batch 中部分有 durations 会触发）
                n = len(out.get("token_ids", []))
                out["durations"] = [1] * n if n else []
                end_frame = (out["wav"].shape[1] // hop_length) if out.get("wav") is not None and use_f0_energy else None
                f0, energy = _load_f0_energy_for_item(item, end_frame)
                if f0 is not None:
                    out["f0"], out["energy"] = f0, energy
                _apply_prosody_augment(out, self)
                return out
            timestamps = _load_asr_timestamps(ts_path)
            if not timestamps:
                n = len(out.get("token_ids", []))
                out["durations"] = [1] * n if n else []
                _apply_prosody_augment(out, self)
                return out
            asr_chars = [t[0] for t in timestamps]
            orig_chars = list(item["text"])
            total_len = max(len(orig_chars), len(asr_chars), 1)
            x = _prefix_match_len(orig_chars, asr_chars)
            if x < MIN_MATCH_CHARS:
                _ts_stats["skip_no_match"] += 1
                self.rescue_item_idx = (self.rescue_item_idx + 1) % max(len(self.samples), 1)
                return self.__getitem__(self.rescue_item_idx)
            # 控制截断比例：仅当 x < 50% 总长度时截断
            if x >= total_len * TRUNCATE_RATIO:
                # 匹配比例足够高，用原样（不截断），仅对前 x 字提供 duration 监督
                use_full = True
            else:
                use_full = False

            if use_full:
                # 使用完整样本，durations 仅覆盖前 x 字（其余填 0）
                trimmed_ts = timestamps[:x]
                full_token_ids = out["token_ids"]
                n_full = len(orig_chars)
                if add_blank:
                    n_tokens_prefix = 2 * x + 1
                else:
                    n_tokens_prefix = x
                durs = _timestamps_to_token_durations(
                    trimmed_ts, full_token_ids[:n_tokens_prefix], add_blank, sample_rate, hop_length,
                    getattr(ProsodyConfig, "target_chars_per_sec", None),
                    getattr(self, "_char_mean_duration_frames", None),
                    getattr(self, "_per_char_duration_blend", 0.0),
                    getattr(self, "_char_duration_stats", None),
                    getattr(ProsodyConfig, "duration_soft_clip_std", None),
                )
                if durs is None:
                    _ts_stats["skip_dur_fail"] += 1
                    self.rescue_item_idx = (self.rescue_item_idx + 1) % max(len(self.samples), 1)
                    return self.__getitem__(self.rescue_item_idx)
                dur_padded = [0] * len(full_token_ids)
                for i in range(len(durs)):
                    dur_padded[i] = durs[i]
                out["durations"] = dur_padded
                _ts_stats["use_full"] += 1
                f0, energy = _load_f0_energy_for_item(item, None)
                if f0 is not None:
                    out["f0"], out["energy"] = f0, energy
                _apply_prosody_augment(out, self)
                return out

            # 截取前 x 字参与训练
            trimmed_ts = timestamps[:x]
            trimmed_text = "".join(orig_chars[:x])
            end_sec = trimmed_ts[-1][2]
            end_samp = min(int(end_sec * sample_rate), out["wav"].shape[1])
            min_audio_len = getattr(config, "min_audio_len", 49680)  # ~2.07s @24kHz
            if end_samp < min_audio_len or end_samp < 1:
                _ts_stats["skip_too_short"] += 1
                self.rescue_item_idx = (self.rescue_item_idx + 1) % max(len(self.samples), 1)
                return self.__getitem__(self.rescue_item_idx)
            out["wav"] = out["wav"][:, :end_samp].contiguous()
            new_token_ids = model.tokenizer.text_to_ids(trimmed_text)
            if len(new_token_ids) > getattr(config, "max_text_len", 50):
                _ts_stats["skip_too_long"] += 1
                self.rescue_item_idx = (self.rescue_item_idx + 1) % max(len(self.samples), 1)
                return self.__getitem__(self.rescue_item_idx)
            durs = _timestamps_to_token_durations(
                trimmed_ts, new_token_ids, add_blank, sample_rate, hop_length,
                getattr(ProsodyConfig, "target_chars_per_sec", None),
                getattr(self, "_char_mean_duration_frames", None),
                getattr(self, "_per_char_duration_blend", 0.0),
                getattr(self, "_char_duration_stats", None),
                getattr(ProsodyConfig, "duration_soft_clip_std", None),
            )
            if durs is None or len(durs) != len(new_token_ids):
                _ts_stats["skip_dur_fail"] += 1
                self.rescue_item_idx = (self.rescue_item_idx + 1) % max(len(self.samples), 1)
                return self.__getitem__(self.rescue_item_idx)
            out["raw_text"] = trimmed_text
            out["token_ids"] = new_token_ids
            out["token_len"] = len(new_token_ids)
            out["durations"] = durs
            _ts_stats["trimmed"] += 1
            _ts_stats["trimmed_chars"].append(x)
            end_frame = end_samp // hop_length
            f0, energy = _load_f0_energy_for_item(item, end_frame)
            if f0 is not None:
                out["f0"], out["energy"] = f0, energy
            _apply_prosody_augment(out, self)
            return out

        def collate_fn(self, batch):
            has_dur = any("durations" in b for b in batch)
            has_f0 = any("f0" in b for b in batch)
            out = super().collate_fn(batch)
            if has_dur:
                B = len(batch)
                max_len = max(len(b["token_ids"]) for b in batch)
                dur_pad = torch.zeros(B, max_len, dtype=torch.long)
                for i, b in enumerate(batch):
                    d = b.get("durations")
                    if d is not None:
                        dur_pad[i, : len(d)] = torch.LongTensor(d)
                out["durations"] = dur_pad
            if has_f0:
                B = len(batch)
                max_mel = max((len(b.get("f0", [])) for b in batch), default=0)
                if max_mel > 0:
                    f0_pad = torch.zeros(B, max_mel, dtype=torch.float32)
                    energy_pad = torch.zeros(B, max_mel, dtype=torch.float32)
                    for i, b in enumerate(batch):
                        f0_arr = b.get("f0")
                        en_arr = b.get("energy")
                        if f0_arr is not None:
                            f0_pad[i, : len(f0_arr)] = torch.from_numpy(np.asarray(f0_arr, dtype=np.float32))
                        if en_arr is not None:
                            energy_pad[i, : len(en_arr)] = torch.from_numpy(np.asarray(en_arr, dtype=np.float32))
                    out["f0"] = f0_pad
                    out["energy"] = energy_pad
            return out

    def patched_get_loader(config, assets, is_eval, samples, verbose, num_gpus, rank=None):
        dataset = VitsDatasetWithDurations(
            model_args=model.args,
            samples=samples,
            batch_group_size=0 if is_eval else config.batch_group_size * config.batch_size,
            min_text_len=config.min_text_len,
            max_text_len=config.max_text_len,
            min_audio_len=config.min_audio_len,
            max_audio_len=config.max_audio_len,
            phoneme_cache_path=config.phoneme_cache_path,
            precompute_num_workers=config.precompute_num_workers,
            verbose=verbose,
            tokenizer=model.tokenizer,
            start_by_longest=config.start_by_longest,
        )
        dataset.preprocess_samples()
        dataset._augment = not is_eval  # 仅训练时做 speed/energy perturbation
        # 字级 duration 分布：均长(字级混合) + mean±std(软裁剪)
        _char_mean_json = cache_dir / "char_mean_duration.json"
        _char_stats_json = cache_dir / "char_duration_stats.json"
        if _char_stats_json.exists():
            try:
                dataset._char_duration_stats = json.loads(_char_stats_json.read_text(encoding="utf-8"))
            except Exception:
                dataset._char_duration_stats = None
        else:
            dataset._char_duration_stats = None
        if getattr(ProsodyConfig, "use_per_char_duration_norm", False) and _char_mean_json.exists():
            try:
                dataset._char_mean_duration_frames = json.loads(_char_mean_json.read_text(encoding="utf-8"))
                dataset._per_char_duration_blend = getattr(ProsodyConfig, "per_char_duration_blend", 0.5)
            except Exception:
                dataset._char_mean_duration_frames = None
                dataset._per_char_duration_blend = 0.0
        else:
            dataset._char_mean_duration_frames = None
            dataset._per_char_duration_blend = 0.0
        from torch.utils.data import DataLoader
        sampler = model.get_sampler(config, dataset, num_gpus)
        if sampler is None:
            loader = DataLoader(
                dataset,
                batch_size=config.eval_batch_size if is_eval else config.batch_size,
                shuffle=False,
                collate_fn=dataset.collate_fn,
                drop_last=False,
                num_workers=config.num_eval_loader_workers if is_eval else config.num_loader_workers,
                pin_memory=False,
            )
        else:
            if num_gpus > 1:
                from torch.utils.data.distributed import DistributedSampler
                loader = DataLoader(
                    dataset,
                    sampler=sampler,
                    batch_size=config.eval_batch_size if is_eval else config.batch_size,
                    collate_fn=dataset.collate_fn,
                    num_workers=config.num_eval_loader_workers if is_eval else config.num_loader_workers,
                    pin_memory=False,
                )
            else:
                loader = DataLoader(
                    dataset,
                    batch_sampler=sampler,
                    collate_fn=dataset.collate_fn,
                    num_workers=config.num_eval_loader_workers if is_eval else config.num_loader_workers,
                    pin_memory=False,
                )
        return loader

    model.get_data_loader = patched_get_loader

    # F0/energy 条件与辅助 loss：为 decoder 提供音高/能量条件，并加 f0_loss、energy_loss 约束
    hidden = getattr(model.args, "hidden_channels", 192)
    device = next(model.parameters()).device
    if use_f0_energy:
        model.f0_embed = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(),
            nn.Linear(64, hidden),
        ).to(device)
        model.energy_embed = nn.Sequential(
            nn.Linear(1, 64), nn.ReLU(),
            nn.Linear(64, hidden),
        ).to(device)
        model.f0_predictor = nn.Conv1d(hidden, 1, kernel_size=1).to(device)
        model.energy_predictor = nn.Conv1d(hidden, 1, kernel_size=1).to(device)
        # 提高 F0/energy 辅助损失权重，使 latent 更好对齐音高/响度，从而降低 loss_mel（见 train_log_*_analysis.md 第 5 节）
        config.f0_loss_alpha = 0.6
        config.energy_loss_alpha = 0.6
    else:
        config.f0_loss_alpha = 0.0
        config.energy_loss_alpha = 0.0

    def _slice_f0_energy_like_z(f0, energy, slice_ids, seg_len, device):
        """按 rand_segments 的 slice_ids 从 [B,T] 中切出 [B, seg_len]。"""
        B = f0.shape[0]
        out_f0 = torch.zeros(B, seg_len, device=device, dtype=f0.dtype)
        out_energy = torch.zeros(B, seg_len, device=device, dtype=energy.dtype)
        for i in range(B):
            start = int(slice_ids[i].item())
            end = min(start + seg_len, f0.shape[1])
            L = end - start
            out_f0[i, :L] = f0[i, start:end]
            out_energy[i, :L] = energy[i, start:end]
        return out_f0, out_energy

    # 训练时用 ASR duration 替代 attn_durations 作为 duration loss 目标
    _orig_forward_mas = model.forward_mas
    def patched_forward_mas(outputs, z_p, m_p, logs_p, x, x_mask, y_mask, g, lang_emb, ext_durations=None):
        import math
        attn_mask = torch.unsqueeze(x_mask, -1) * torch.unsqueeze(y_mask, 2)
        with torch.no_grad():
            o_scale = torch.exp(-2 * logs_p)
            logp1 = torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1]).unsqueeze(-1)
            logp2 = torch.einsum("klm, kln -> kmn", [o_scale, -0.5 * (z_p**2)])
            logp3 = torch.einsum("klm, kln -> kmn", [m_p * o_scale, z_p])
            logp4 = torch.sum(-0.5 * (m_p**2) * o_scale, [1]).unsqueeze(-1)
            logp = logp2 + logp3 + logp1 + logp4
            from TTS.tts.utils.helpers import maximum_path
            attn = maximum_path(logp, attn_mask.squeeze(1)).unsqueeze(1).detach()
        attn_durations = attn.sum(3)
        if ext_durations is not None:
            # 使用 ASR 预计算 duration 作为监督（仅在有有效值的位置替换）
            dr = ext_durations.float().to(attn_durations.device)
            if dr.dim() == 2:
                dr = dr.unsqueeze(1)  # (B, T) -> (B, 1, T)，duration_predictor 要求 dr 为 (B, 1, T)
            valid = (dr > 0) & x_mask.bool()
            attn_durations = torch.where(valid, torch.clamp(dr, min=1e-4), attn_durations)
        if model.args.use_sdp:
            loss_duration = model.duration_predictor(
                x.detach() if model.args.detach_dp_input else x,
                x_mask,
                attn_durations,
                g=g.detach() if model.args.detach_dp_input and g is not None else g,
                lang_emb=lang_emb.detach() if model.args.detach_dp_input and lang_emb is not None else lang_emb,
            )
            loss_duration = loss_duration / torch.sum(x_mask)
        else:
            attn_log_durations = torch.log(attn_durations + 1e-6) * x_mask
            log_durations = model.duration_predictor(
                x.detach() if model.args.detach_dp_input else x,
                x_mask,
                g=g.detach() if model.args.detach_dp_input and g is not None else g,
                lang_emb=lang_emb.detach() if model.args.detach_dp_input and lang_emb is not None else lang_emb,
            )
            loss_duration = torch.sum((log_durations - attn_log_durations) ** 2, [1, 2]) / torch.sum(x_mask)
        outputs["loss_duration"] = loss_duration
        return outputs, attn

    _orig_forward = model.forward
    def patched_forward(x, x_lengths, y, y_lengths, waveform, aux_input=None):
        aux_input = aux_input or {}
        ext_dur = aux_input.get("durations")
        f0_in = aux_input.get("f0")
        energy_in = aux_input.get("energy")
        sid, g, lid, _ = model._set_cond_input(aux_input)
        if model.args.use_speaker_embedding and sid is not None:
            g = model.emb_g(sid).unsqueeze(-1)
        lang_emb = None
        if model.args.use_language_embedding and lid is not None:
            lang_emb = model.emb_l(lid).unsqueeze(-1)
        x, m_p, logs_p, x_mask = model.text_encoder(x, x_lengths, lang_emb=lang_emb)
        z, m_q, logs_q, y_mask = model.posterior_encoder(y, y_lengths, g=g)
        z_p = model.flow(z, y_mask, g=g)
        outputs, attn = patched_forward_mas(
            {}, z_p, m_p, logs_p, x, x_mask, y_mask, g=g, lang_emb=lang_emb, ext_durations=ext_dur
        )
        from TTS.tts.utils.helpers import rand_segments, segment
        m_p = torch.einsum("klmn, kjm -> kjn", [attn, m_p])
        logs_p = torch.einsum("klmn, kjm -> kjn", [attn, logs_p])
        z_slice, slice_ids = rand_segments(z, y_lengths, model.spec_segment_size, let_short_samples=True, pad_short=True)
        seg_len = z_slice.shape[2]
        if use_f0_energy and f0_in is not None and energy_in is not None:
            f0_in = f0_in.to(z_slice.device)
            energy_in = energy_in.to(z_slice.device)
            # f0/energy 与 latent z 帧数必须一致，否则会报 size mismatch (e.g. 24576 vs 8192)
            z_len = z.shape[2]
            if f0_in.shape[1] != z_len or energy_in.shape[1] != z_len:
                import torch.nn.functional as F
                new_len = z_len
                if f0_in.dim() == 2:
                    f0_in = F.interpolate(f0_in.unsqueeze(1), size=new_len, mode="linear", align_corners=False).squeeze(1)
                if energy_in.dim() == 2:
                    energy_in = F.interpolate(energy_in.unsqueeze(1), size=new_len, mode="linear", align_corners=False).squeeze(1)
            f0_slice, energy_slice = _slice_f0_energy_like_z(f0_in, energy_in, slice_ids, seg_len, z_slice.device)
            f0_emb = model.f0_embed(f0_slice.unsqueeze(-1)).permute(0, 2, 1)
            energy_emb = model.energy_embed(energy_slice.unsqueeze(-1)).permute(0, 2, 1)
            z_slice = z_slice + f0_emb + energy_emb
        z_slice, spec_segment_size, slice_ids, _ = model.upsampling_z(z_slice, slice_ids=slice_ids)
        o = model.waveform_decoder(z_slice, g=g)
        target_len = spec_segment_size * model.config.audio.hop_length
        # 使 decoder 输出与 wav_seg 长度一致，避免 discriminator / mel loss 维度 24576 vs 8192
        if o.shape[2] != target_len:
            import torch.nn.functional as F
            o = F.interpolate(o, size=target_len, mode="linear", align_corners=False)
        wav_seg = segment(
            waveform,
            slice_ids * model.config.audio.hop_length,
            target_len,
            pad_short=True,
        )
        if model.args.use_speaker_encoder_as_loss and model.speaker_manager is not None and model.speaker_manager.encoder is not None:
            wavs_batch = torch.cat((wav_seg, o), dim=0)
            if model.audio_transform is not None:
                wavs_batch = model.audio_transform(wavs_batch)
            pred_embs = model.speaker_manager.encoder.forward(wavs_batch, l2_norm=True)
            gt_spk_emb, syn_spk_emb = torch.chunk(pred_embs, 2, dim=0)
        else:
            gt_spk_emb, syn_spk_emb = None, None
        outputs.update({
            "model_outputs": o,
            "alignments": attn.squeeze(1),
            "m_p": m_p, "logs_p": logs_p,
            "z": z, "z_p": z_p, "m_q": m_q, "logs_q": logs_q,
            "waveform_seg": wav_seg,
            "gt_spk_emb": gt_spk_emb,
            "syn_spk_emb": syn_spk_emb,
            "slice_ids": slice_ids,
        })
        # F0/energy 辅助 loss：从 z 预测 F0、energy，与目标对齐；取最小长度避免 pred 与 target 维度不一致
        if use_f0_energy and f0_in is not None and energy_in is not None and hasattr(model, "f0_predictor"):
            T = min(z.shape[2], f0_in.shape[1])
            if T > 0:
                pred_f0 = model.f0_predictor(z[:, :, :T]).squeeze(1)
                pred_energy = model.energy_predictor(z[:, :, :T]).squeeze(1)
                T_use = min(pred_f0.shape[1], pred_energy.shape[1], f0_in.shape[1], y_mask.shape[1])
                if T_use > 0:
                    pred_f0 = pred_f0[:, :T_use]
                    pred_energy = pred_energy[:, :T_use]
                    f0_t = f0_in[:, :T_use].to(z.device)
                    en_t = energy_in[:, :T_use].to(z.device)
                    mask = y_mask[:, :T_use].float()
                    loss_f0 = (torch.sum((pred_f0 - f0_t) ** 2 * mask) / (torch.sum(mask) + 1e-6))
                    loss_energy = (torch.sum((pred_energy - en_t) ** 2 * mask) / (torch.sum(mask) + 1e-6))
                    outputs["loss_f0"] = loss_f0
                    outputs["loss_energy"] = loss_energy
        return outputs

    model.forward = patched_forward

    _orig_train_step = model.train_step
    def patched_train_step(batch, criterion, optimizer_idx):
        if optimizer_idx == 0 and "durations" in batch:
            batch["durations"] = batch["durations"].to(batch["tokens"].device)
        return _orig_train_step(batch, criterion, optimizer_idx)

    # TTS train_step 中 aux_input 硬编码，需在调用 forward 时注入 durations、f0、energy
    _real_forward = model.forward
    _real_train_step = model.train_step
    f0_alpha = getattr(config, "f0_loss_alpha", 0.0)
    energy_alpha = getattr(config, "energy_loss_alpha", 0.0)

    _aux_injected_logged = [False]  # 一次性提示：是否已打印过 aux 注入状态
    def _train_step_with_durations(batch, criterion, optimizer_idx):
        def _forward_with_aux(*args, aux_input=None, **kwargs):
            aux = dict(aux_input or {})
            # 始终将校准后的 duration/f0/energy 注入 forward，供 Generator 使用（TTS 仅在 optimizer_idx==0 时调 forward）
            if "durations" in batch and batch["durations"] is not None:
                aux["durations"] = batch["durations"].to(args[0].device)
            if "f0" in batch and batch["f0"] is not None:
                aux["f0"] = batch["f0"].to(args[0].device)
                aux["energy"] = batch["energy"].to(args[0].device)
            if not _aux_injected_logged[0] and optimizer_idx == 0:
                _aux_injected_logged[0] = True
                has_dur = aux.get("durations") is not None
                has_f0 = aux.get("f0") is not None
                if use_f0_energy and not has_f0:
                    print("⚠️ [aux] F0/energy 未注入：batch 中无 f0/energy，请检查 f0_energy_cache 是否已生成且路径一致")
                elif has_dur and has_f0:
                    print("✅ [aux] 已注入 durations + f0/energy 至 Coqui TTS forward（语速/语调校准已参与训练）")
                    print(f"    loss 权重: f0_alpha={getattr(config, 'f0_loss_alpha', 0):.2f}, energy_alpha={getattr(config, 'energy_loss_alpha', 0):.2f}, mel_alpha={getattr(config, 'mel_loss_alpha', 35):.1f}（利于 latent 校准、降低 loss_mel）")
                elif has_dur:
                    print("✅ [aux] 已注入 durations；f0/energy 未启用或未在 batch 中")
            return _real_forward(*args, aux_input=aux, **kwargs)

        # TTS 的 train_step 使用 criterion[optimizer_idx](...)，故 criterion 需为列表
        crit_list = criterion if isinstance(criterion, (list, tuple)) else [criterion]
        def wrapped_criterion(outputs, *cargs, **ckwargs):
            loss = crit_list[optimizer_idx](outputs, *cargs, **ckwargs)
            if isinstance(loss, (list, tuple)):
                loss = loss[0]
            if optimizer_idx == 0 and "loss_f0" in outputs:
                loss = loss + f0_alpha * outputs["loss_f0"] + energy_alpha * outputs["loss_energy"]
            return loss
        criterion_to_use = [wrapped_criterion if i == 0 else crit_list[i] for i in range(len(crit_list))]

        if optimizer_idx == 0:
            model.forward = lambda *a, aux_input=None, **kw: _forward_with_aux(*a, aux_input=aux_input or {}, **kw)
        try:
            outputs, loss_dict = _real_train_step(batch, criterion_to_use, optimizer_idx)
            # 将 F0/energy 损失并入 loss_dict，便于日志中显示（预处理已写入 cache，训练时应参与并可见）
            if isinstance(outputs, dict) and isinstance(loss_dict, dict):
                if "loss_f0" in outputs:
                    loss_dict["loss_f0"] = outputs["loss_f0"].detach() if hasattr(outputs["loss_f0"], "detach") else outputs["loss_f0"]
                if "loss_energy" in outputs:
                    loss_dict["loss_energy"] = outputs["loss_energy"].detach() if hasattr(outputs["loss_energy"], "detach") else outputs["loss_energy"]
            return outputs, loss_dict
        finally:
            model.forward = _real_forward

    model.train_step = _train_step_with_durations
    return _ts_stats


def _run_vits_train_self_contained(data_path, output_dir, epochs, asr_alignment_dir=None, restore_path=None):
    """自包含 VITS 训练：仅用本文件与 TTS 库。restore_path 非空时从该 checkpoint 续训（最优模型继续训练）。"""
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
    config.batch_size = 16  # 稍大 batch 利于稳定收敛，显存不足可改为 8
    config.eval_batch_size = min(16, config.batch_size)
    config.save_step = 500
    config.print_step = 25  # 每 10 step 打印一次，首轮即有输出（约 26 step/epoch，避免长时间无输出像卡住）
    # 关键：关闭训练过程中的验证/测试句合成，否则会一直卡在 "Synthesizing test sentences" 无法进入正式训练
    config.run_eval = False
    config.test_delay_epochs = 9999  # 若日后开启 run_eval，可延后首轮 test_run
    config.num_loader_workers = 4
    config.min_text_len = 1
    config.max_text_len = 50
    # 与 config.audio.sample_rate=24000 一致，按 24kHz 换算
    config.min_audio_len = 49680   # ~2.07s @24kHz
    config.max_audio_len = 144000  # 6s @24kHz，与清洗后 3-6s 目标一致
    config.dur_loss_alpha = 10.0  # 强制重视时长
    # 略提高 mel 权重，配合 F0/energy 校准一起推动 loss_mel 进一步下降（分析见 train_log_*_analysis.md）
    config.mel_loss_alpha = getattr(config, "mel_loss_alpha", 40.0)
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
    # 24K 抗电锯声：sample_rate=24000, hop_length=600, mel_fmax=12000，与 decoder 上采样倍率一致
    config.audio.sample_rate = 24000
    config.audio.fft_size = 1024
    config.audio.win_length = 1024
    config.audio.hop_length = 600
    config.audio.num_mels = 80
    config.audio.mel_fmin = 80   # 避免 0Hz 带入 DC/底噪，人声基频约 80Hz 起，利于降低 loss_mel 基线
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
        "upsample_rates": [8, 5, 5, 3],   # 乘积=600，与 hop_length=600 配套，抗电锯声
        "upsample_initial_channel": 512,
        "upsample_kernel_sizes": [16, 10, 10, 6],
        "n_layers_q": 3,
        "use_spectral_norm": False,
    }
    # model_args 供 TTS Vits 使用：上采样倍率乘积必须等于 hop_length
    if hasattr(config, "model_args") and config.model_args is not None:
        config.model_args.upsample_rates_decoder = [8, 5, 5, 3]
        config.model_args.upsample_kernel_sizes_decoder = [16, 10, 10, 6]
    config.train = {"seg_len": 8192, "port": 5000, "c_mel": 35, "c_kl": 1.0, "c_commit": 1.0, "c_reconstruct": 1.0}
    # 抗电锯声训练策略：低学习率 0.0001 + 至少 3000 轮 + 平衡 GAN 损失
    config.lr = 1e-4
    config.lr_gen = config.lr
    config.lr_disc = config.lr
    config.disc_loss_alpha = 1.0
    config.gen_loss_alpha = 1.0
    config.optimizer_params = {"betas": [0.8, 0.99], "eps": 1e-09, "weight_decay": 0.0}
    t_max = int(epochs)  # 与训练轮数一致，余弦退火在整轮训练内完成
    eta_min = config.lr * 0.5  # 结束时 LR = 50% 初始值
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
    # 为样本添加 ASR 时间戳路径，供训练时加载 duration 监督
    n_ts_train = _augment_samples_with_ts_path(train_samples, data_path, asr_alignment_dir)
    n_ts_eval = _augment_samples_with_ts_path(eval_samples, data_path, asr_alignment_dir)
    # 仅保留有 ASR 时间戳的样本参与训练；无论是否 skip_cleaning，训练/验证用的音频都必须已有 ASR 时间戳
    train_samples = [s for s in train_samples if s.get('ts_path')]
    eval_samples = [s for s in eval_samples if s.get('ts_path')]
    if not train_samples:
        print("❌ 无任何样本带 ASR 时间戳，无法训练。训练与验证用的每条音频都必须有 ASR 时间戳（segments/asr_alignment/*.txt），即使使用 --skip_cleaning 也需先跑完 ASR 对齐或提供已有时间戳。")
        return
    if n_ts_train or n_ts_eval:
        print(f"📌 仅使用带 ASR 时间戳样本: 训练 {len(train_samples)} 条, 验证 {len(eval_samples)} 条")
    # F0/energy 预处理：按当前 ProsodyConfig 重新执行（温和归一化：仅 log-zscore，不裁剪/不平滑），写入 cache
    if getattr(ProsodyConfig, "use_f0_energy", True):
        print("📐 正在执行语速/语调预处理 F0/energy（log-zscore + 温和裁剪，保留自然语速语调，推理避免朗读腔）…")
        _run_f0_energy_preprocess(data_path, train_samples + eval_samples, config.audio.sample_rate, config.audio.hop_length)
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

    # 使用带时间戳的 Dataset 与训练逻辑（当样本有 ts_path 时）
    _use_ts_durations = any(s.get("ts_path") for s in train_samples)
    _ts_stats = None
    if _use_ts_durations:
        _ts_stats = _patch_vits_for_ts_durations(model, config, tokenizer)

    # continue_path 必须是 run 目录，Trainer 会在该目录下查找 checkpoint；restore_path 为具体 .pth 文件时仅作加载用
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
    if restore_path:
        trainer.config.mel_loss_alpha = 40.0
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
    
    def clean_data(self, force=False, min_chinese=1, max_samples=0, include_all_timestamped=False):
        """
        训练前清洗数据（与 main 中 clean_only/F5 流程使用同一 DataCleaner 配置）
        
        Args:
            force: 强制重新清洗
            min_chinese: 最少中文字符数
            max_samples: 最大样本数
            include_all_timestamped: 凡有 ASR 时间戳的样本均参与训练，不做严格过滤
        """
        # 设置清洗配置
        CleanConfig.MIN_CHINESE_CHARS = min_chinese
        CleanConfig.MAX_SAMPLES = max_samples
        CleanConfig.INCLUDE_ALL_WITH_TIMESTAMP = include_all_timestamped
        
        asr_dir = self.config.get("asr_alignment_dir") or None
        cleaner = DataCleaner(self.data_path, self.meta_file, asr_alignment_dir=asr_dir)
        result = cleaner.run()
        
        # 更新路径为清洗后的路径
        self.data_path = result['output_dir']
        self.meta_file = 'cleaned_metadata.txt'
        self.data_cleaned = True
        
        return result
    
    def _run_build_xdataset_from_labels(self, min_chinese=1, max_samples=0, force_rebuild=False):
        """从 labels+downloads 重新构建 segments 与 train/val CSV，并生成 segments/meta_train_vits.txt 供清洗使用（支持断点续传）。"""
        if not DATASET_LABELS.is_dir() or not DATASET_DOWNLOADS.is_dir():
            print("⚠️ 未找到 dataset/labels 或 dataset/downloads，跳过从 labels 重新加载（使用已有数据）")
            return False
        print("🔄 从 labels 重新加载数据（断点续传，目标 1 万条，合并短/切分长）...")
        ok = build_dataset_from_labels(
            min_chinese=min_chinese,
            min_duration=1.0,   # 允许 1-3s 短片段，DataCleaner 会合并
            max_duration=120.0,  # 允许更长片段，DataCleaner 会在 gap 处切分为 3-6s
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
                text = str(text).strip() if not pd.isna(text) else ""
                lines.append(f"{stem}|speak01|{text}")
        if lines:
            meta_path.write_text("\n".join(lines), encoding="utf-8")
            print(f"✅ 已根据 train/val.csv 生成: {meta_path}（{len(lines)} 条）")
        return True

    def prepare_data(self, skip_cleaning=False, skip_processing=False, min_chinese=1, max_samples=0, force_rebuild=False, include_all_timestamped=False):
        """
        准备数据 - 可从 labels 加载、执行清洗（ASR/质量/合并短/切分长），或仅按时长合并/切分后写入 cleaned_audio。

        Args:
            skip_cleaning: 跳过清洗（不跑 DataCleaner）
            skip_processing: 为 True 时不跑「从 labels 加载、ASR、清洗」，仅根据 segments/meta_train_vits.txt
                按时长做合并短音频、切分长音频并输出到 cleaned_audio（不依赖时间戳）
            min_chinese: 最少中文字符数
            max_samples: 最大样本数
            force_rebuild: 强制清空 segments 从头构建（默认断点续传）
            include_all_timestamped: 凡有 ASR 时间戳的样本均参与训练，不做匹配比例、时长-文本对齐等严格过滤
        """
        segments_path = Path(self.data_path).resolve()
        asr_alignment_dir = segments_path / "asr_alignment"
        cleaned_dir = segments_path / CleanConfig.CLEANED_SUBDIR
        # 仅在 force_rebuild=True 时清空 segments，否则保留已有数据（含 asr_alignment 时间戳），避免每次运行都删掉已识别的时间戳
        if segments_path.exists():
            if force_rebuild:
                shutil.rmtree(segments_path)
                segments_path.mkdir()
                asr_alignment_dir.mkdir(parents=True, exist_ok=True)
                cleaned_dir.mkdir(parents=True, exist_ok=True)
                print("🔄 已强制清空 segments，从 labels 重新构建")
            else:
                if (segments_path / "meta_train_vits.txt").exists():
                    print("📂 保留已有 segments（含 asr_alignment 时间戳），不删除，仅做时长处理与清洗")
                asr_alignment_dir.mkdir(parents=True, exist_ok=True)
                cleaned_dir.mkdir(parents=True, exist_ok=True)
        else:
            segments_path.mkdir(parents=True, exist_ok=True)
            asr_alignment_dir.mkdir(parents=True, exist_ok=True)
            cleaned_dir.mkdir(parents=True, exist_ok=True)
        skip_processing=True
        if skip_processing:
            # 仅按时长合并/切分，不加载、不 ASR、不清洗
            print("📐 仅按时长处理：根据 segments/meta_train_vits.txt 合并短、切分长，输出到 cleaned_audio（不跑加载/ASR/清洗）")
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
                return {"audio_path": Path(s["audio"]).name, "text": s["text"]}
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
                        f.write(f"{stem}|speak01|{r['text']}\n")
            print(f"✅ 已写入 TTS 数据: {train_csv}, {val_csv}, meta_train_vits.txt, meta_val_vits.txt")
        else:
            self.train_loader = None
            self.val_loader = None
            self._n_train = n
            self._n_val = 0
        print(f"✅ 数据准备完成: 训练集 {self._n_train} 条, 验证集 {self._n_val} 条")
    
    def train(self, epochs=100, log_path=None, config=None):
        """使用本文件内的自包含 VITS 训练逻辑（Coqui TTS）。若 data_path 下已有 train.csv/val.csv 可不执行  
        config 可为 dict，含 train_csv、eval_csv 时会在训练前同步到 trainer。"""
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
        print("🆕 从头开始训练：不加载 checkpoint")
        output_dir = VITS_OUTPUT_DIR
        output_dir.mkdir(parents=True, exist_ok=True)
        run_repair=None
        if run_repair is not None:
            print("🔧 步骤0: 音频对齐修复...")
        
            # 检查是否已修复过（避免重复处理）
            repaired_train = ROOT / "repaired_data" / "train.csv"
            repaired_val = ROOT / "repaired_data" / "val.csv"
            
            if not repaired_train.exists():
                # 准备输入JSON（从现有train.csv生成）
                original_train = ROOT / "train.csv"
                if original_train.exists():
                    train_df_original = pd.read_csv(original_train)
                    
                    # 转换为JSON格式
                    input_data = []
                    for _, row in train_df_original.iterrows():
                        input_data.append({
                            "audio_path": str(row["audio_path"]),
                            "text": str(row["text"])
                        })
                    
                    input_json = ROOT / "align_input.json"
                    with open(input_json, 'w', encoding='utf-8') as f:
                        json.dump(input_data, f, ensure_ascii=False, indent=2)
                    
                    print(f"   准备修复 {len(input_data)} 条样本...")
                    
                    # 调用对齐修复
                    try:
                        result = run_repair(
                            input_json=input_json,
                            output_dir=ROOT / "repaired_data",
                            whisper_model_size="base",
                            trim_silence=True,
                            report_excel=ROOT / "align_report.xlsx"
                        )
                        
                        print(f"✅ 对齐修复完成:")
                        print(f"   保留: {result.get('kept', 0)}条")
                        print(f"   ASR替换: {result.get('replaced', 0)}条") 
                        print(f"   需审核: {result.get('review', 0)}条")
                        if result.get('report_excel'):
                            print(f"   报告: {result['report_excel']}")
                    except Exception as e:
                        traceback.print_exec()
                        print(f"⚠️  对齐修复失败: {e}")
                        print("   将使用原始数据继续训练")
            else:
                print("✅ 检测到已修复数据，跳过对齐步骤")
        asr_dir = self.config.get("asr_alignment_dir") or ""
        _run_vits_train_self_contained(data_path, output_dir, int(epochs), asr_alignment_dir=asr_dir or None)
        print("\n✅ 训练完成（本文件自包含逻辑）")


# ==================== 主函数 ====================
def main():
    parser = argparse.ArgumentParser(description='VITS Trainer with Data Cleaning & Excel Export')
    
    # 数据相关（默认使用脚本所在目录下的 segments）
    parser.add_argument('--data_path', type=str, default=DEFAULT_DATA_PATH,
                        help='数据目录路径（默认: 脚本同目录/segments）')
    parser.add_argument('--prepare_data', action='store_true',
                        help='是否仅仅准备数据')
    parser.add_argument('--meta_file', type=str, default=DEFAULT_META_FILE,
                        help='标注文件名（默认 meta_train_vits.txt）')
    
    # 清洗相关
    parser.add_argument('--skip_cleaning', action='store_true',
                        help='跳过数据清洗')
    parser.add_argument('--skip_processing', action='store_true',
                        help='不跑加载/ASR/清洗，仅根据 segments/meta_train_vits.txt 按时长合并短、切分长并输出到 cleaned_audio')
    parser.add_argument('--force_cleaning', action='store_true',
                        help='强制重新清洗')
    parser.add_argument('--asr_alignment_dir', type=str, default='',
                        help='ASR 字级时间戳目录（a1.py 输出），默认自动查找 segments 同级的 asr_alignment')
    parser.add_argument('--asr_server_url', type=str, default='',
                        help='ASR 常驻服务地址，如 http://localhost:8000；不设则默认用本机 8000 并自动启动服务（F5 一键运行）')
    parser.add_argument('--no_asr_server', action='store_true',
                        help='不使用 ASR 服务，改为本地加载模型（默认会优先用本机 ASR 服务）')
    parser.add_argument('--asr_workers', type=int, default=6,
                        help='远程 ASR 并发数（默认 6），提高对齐效率')
    parser.add_argument('--min_chinese', type=int, default=1,
                        help='最少中文字符数（默认1）')
    parser.add_argument('--max_samples', type=int, default=0,
                        help='清洗时最多保留的样本数，0=不限制。数据集总条数由 segments/meta_train_vits.txt 行数决定，要 3000 条请在该文件中放 3000 行')
    parser.add_argument('--force_rebuild', action='store_true',
                        help='强制清空 segments 并从头构建（默认断点续传）')
    
    # 训练相关
    parser.add_argument('--batch_size', type=int, default=16,
                        help='批次大小')
    parser.add_argument('--epochs', type=int, default=3000,
                        help='训练轮数（默认3000）')
    
    # 仅清洗模式
    parser.add_argument('--clean_only', action='store_true',
                        help='仅执行数据清洗，不训练')
    # 数据已准备好时跳过准备与检测，直接训练
    parser.add_argument('--train_only', action='store_true',
                        help='跳过数据准备与清洗，直接训练（要求 data_path 下已有 train.csv/val.csv/meta）')
    # 不处理数据，直接在 vits_codebuddy_output 下最新 run 的最优模型上续训，直到训练结束
    parser.add_argument('--resume_best', action='store_true',
                        help='不处理数据，从最新 run 的最优模型续训直到结束')
    parser.add_argument('--resume_from_run', type=str, default='',
                        help='断点续训时指定 run 目录路径（或设置环境变量 VITS_RESUME_RUN），优先于自动查找 vits_codebuddy_output 下最新 run')
    # 仅对已有 cleaned_audio 做 24K 单声道+裁剪静音+降噪，不碰 labels/downloads/ASR/时间戳
    parser.add_argument('--normalize_cleaned_only', action='store_true',
                        help='仅对 data_path/cleaned_audio 下 wav 做 24K 单声道+裁剪静音+降噪，不跑 ASR 不训练')
    parser.add_argument('--no_train', action='store_true',
                        help='跑完数据准备与清洗、拆分，但不执行训练（仅分析训练数据时使用）')
    parser.add_argument('--include_all_timestamped', action='store_true',
                        help='凡有 ASR 时间戳的样本均参与训练，不再做匹配比例、时长-文本对齐等严格过滤（时间戳已做截取时使用）')
    # 从 segments 下的 meta_train_vits.txt 拆分为训练/验证集后直接训练（不使用 cleaned_audio）
    parser.add_argument('--from_segments_meta', action='store_true',
                        help='从 data_path 的 meta_train_vits.txt 拆分为 train/val，写入 train.csv/val.csv 等，并用该目录训练')
    parser.add_argument('--val_ratio', type=float, default=0.05,
                        help='--from_segments_meta 时验证集比例（默认 0.05）')
    args = parser.parse_args()

    # 命令行或环境变量指定 ASR 服务；未设置且未禁用则默认用本机 8000（F5 一键走服务、不重复加载模型）
    if getattr(args, 'no_asr_server', False):
        globals()['ASR_SERVER_URL'] = ''
    elif getattr(args, 'asr_server_url', ''):
        globals()['ASR_SERVER_URL'] = args.asr_server_url.rstrip('/')
    elif os.environ.get('ASR_SERVER_URL'):
        globals()['ASR_SERVER_URL'] = os.environ.get('ASR_SERVER_URL', '').rstrip('/')
    else:
        globals()['ASR_SERVER_URL'] = DEFAULT_ASR_SERVER_URL
    globals()['ASR_WORKERS'] = getattr(args, 'asr_workers', 6)

    # 全程日志：train_log_日期时间.txt，与控制台同步输出；训练损失等指标保留 2 位小数显示
    # 同时重定向 stderr，因 Coqui TTS / logging 默认写 stderr，否则日志文件会缺少大量训练输出
    log_stem = f"train_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log_path = SCRIPT_DIR / f"{log_stem}.txt"
    tee = TeeLogger(sys.stdout, log_path)
    _stdout_orig, _stderr_orig = sys.stdout, sys.stderr
    inner = LossFormatStream(tee)
    epoch_stream = EpochTimingStream(inner)
    sys.stdout = epoch_stream
    sys.stderr = epoch_stream
    try:
        print(f"📄 训练日志已写入: {log_path}")
        print("=" * 60)

        # 配置
        config = {
            'data_path': args.data_path,
            'meta_file': args.meta_file,
            'batch_size': args.batch_size,
            'asr_alignment_dir': args.asr_alignment_dir if getattr(args, 'asr_alignment_dir', '') else '',
        }

        # 初始化训练器
        trainer = VITSTrainer(config)

        # ========== F5 默认流程：数据加载 → 清洗 → 训练 ==========
        segments_path = Path(args.data_path).resolve()
        meta_name = args.meta_file or DEFAULT_META_FILE
        cleaned_dir = segments_path / CleanConfig.CLEANED_SUBDIR
        # 不强制关闭 prepare_data，便于需要时从 labels 加载
        if args.prepare_data:
            if ASR_SERVER_URL and not getattr(args, 'skip_cleaning', True) and not _ensure_asr_server(ASR_SERVER_URL):
                globals()['ASR_SERVER_URL'] = ''
            trainer.prepare_data(
                skip_cleaning=args.skip_cleaning,
                skip_processing=getattr(args, 'skip_processing', False),
                min_chinese=args.min_chinese,
                max_samples=args.max_samples,
                force_rebuild=args.force_rebuild,
                include_all_timestamped=getattr(args, 'include_all_timestamped', False),
            )
             
        # 仅清洗模式（与 prepare_data 内 clean_data 使用同一 DataCleaner 配置）
        # 默认不启用，仅当命令行显式传入 --clean_only 时才只做清洗不训练
        # 这里不覆盖 args.clean_only，保留用户参数含义
        if args.clean_only:
            if segments_path.exists() and (segments_path / meta_name).exists():
                # 使用 ASR 服务时先确保已就绪（未启动则自动拉起，F5 一键运行）
                if ASR_SERVER_URL and not _ensure_asr_server(ASR_SERVER_URL):
                    globals()['ASR_SERVER_URL'] = ''
                CleanConfig.MIN_CHINESE_CHARS = getattr(args, 'min_chinese', 1)
                CleanConfig.MAX_SAMPLES = getattr(args, 'max_samples', 0)
                CleanConfig.INCLUDE_ALL_WITH_TIMESTAMP = getattr(args, 'include_all_timestamped', False)
                asr_dir = args.asr_alignment_dir if getattr(args, 'asr_alignment_dir', '') else None
                cleaner = DataCleaner(segments_path, meta_name, asr_alignment_dir=asr_dir)
                cleaner.run()
                print(f"✅ 清洗完成，输出: {cleaner.output_dir}")
            else:
                print("⚠️ segments 或 meta 不存在，跳过清洗")
             

        # --normalize_cleaned_only：仅对已有 cleaned_audio 做 24K 单声道+裁剪静音+降噪，输出到 segments/deduce24k
        if getattr(args, "normalize_cleaned_only", False):
            segments_path = Path(args.data_path).resolve()
            cleaned_dir = segments_path / CleanConfig.CLEANED_SUBDIR
            if segments_path.name == CleanConfig.CLEANED_SUBDIR or (segments_path / "cleaned_metadata.txt").exists():
                cleaned_dir = segments_path
                segments_path = cleaned_dir.parent
            if not cleaned_dir.exists():
                print(f"❌ 目录不存在: {cleaned_dir}，请先完成清洗或指定 --data_path 为 segments 或 segments/cleaned_audio")
                return
            if not (cleaned_dir / "cleaned_metadata.txt").exists():
                print(f"❌ 未找到 cleaned_metadata.txt，请先完成清洗")
                return
            deduce24k = segments_path / getattr(CleanConfig, 'DEDUCED_24K_SUBDIR', 'deduce24k')
            print(f"📂 归一化（24K 单声道+裁剪静音+降噪）: {cleaned_dir} → {deduce24k}")
            _run_normalize_cleaned_audio_dir(cleaned_dir, enforce=True, do_trim=True, do_denoise=True, out_dir=deduce24k)
            print("✅ 归一化完成，结果已写入 segments/deduce24k，训练时将自动使用该目录")
            return

        # --resume_best：不处理数据，从最优模型续训直到结束
        if getattr(args, "resume_best", False):
            run_dir = (getattr(args, "resume_from_run", "") or os.environ.get("VITS_RESUME_RUN", "") or "").strip()
            if run_dir:
                run_dir = str(Path(run_dir).resolve())
            if not run_dir:
                run_dir = _get_latest_run_dir()
            if not run_dir:
                print("❌ 未找到可续训的 run（vits_codebuddy_output 下需有含 config.json 与 checkpoint 的目录）")
                return
            best_path = _get_best_model_path(run_dir)
            if not best_path:
                print("❌ 该 run 下未找到 best_model_*.pth 或 checkpoint_*.pth")
                return
            run_path = Path(run_dir)
            config_path = run_path / "config.json"
            if not config_path.exists():
                print("❌ 该 run 下未找到 config.json")
                return
            try:
                saved_cfg = json.loads(config_path.read_text(encoding="utf-8"))
                data_path = (saved_cfg.get("datasets") or [{}])[0].get("path")
                epochs_saved = saved_cfg.get("epochs", args.epochs)
            except (json.JSONDecodeError, IndexError, KeyError) as e:
                print(f"❌ 读取 config.json 失败: {e}")
                return
            if not data_path or not Path(data_path).exists():
                print(f"❌ 配置中的 data_path 不存在: {data_path}")
                return
            print(f"📂 续训 run: {run_dir}")
            print(f"📂 最优模型: {best_path}")
            print(f"📂 数据目录: {data_path}，目标轮数: {epochs_saved}")
            _run_vits_train_self_contained(
                data_path,
                output_dir=run_dir,
                epochs=int(epochs_saved),
                asr_alignment_dir=None,
                restore_path=best_path,
            )
            print("=" * 60)
            print(f"📄 完整日志已保存: {log_path}")
            print("✅ 从最优模型续训完成")
            return

        # --from_segments_meta：从 meta_train_vits.txt 拆分，用原始 segments 训练（不经过清洗）
        if args.from_segments_meta:
            try:
                train_count, val_count = _split_meta_to_train_val(segments_path, meta_file="meta_train_vits.txt", val_ratio=args.val_ratio)
            except (FileNotFoundError, ValueError) as e:
                print(f"❌ {e}")
                return
            trainer.data_path = str(segments_path)
            trainer.train_csv = segments_path / "train.csv"
            trainer.val_csv = segments_path / "val.csv"
            config["train_csv"] = str(trainer.train_csv)
            config["eval_csv"] = str(trainer.val_csv)
            print(f"✅ 使用 segments 原始数据训练: 训练 {train_count} 条, 验证 {val_count} 条")
            trainer.train(epochs=args.epochs, log_path=log_path, config=config)
            print("=" * 60)
            print(f"📄 完整日志已保存: {log_path}")
            return
        if args.train_only:
            data_ready = Path(args.data_path).resolve()
            cleaned_dir = data_ready / CleanConfig.CLEANED_SUBDIR
            # 支持 data_path 直接指向 cleaned_audio，或 data_path/cleaned_audio
            # 若 cleaned_audio 下存在 cleaned_metadata.txt，一律以其为准重新拆分，避免 meta_train_vits 与 cleaned_metadata 行数不一致（历史残留）
            if _is_tts_data_ready(data_ready) and not (data_ready / "cleaned_metadata.txt").exists():
                train_dir = data_ready
            elif cleaned_dir.exists() and (cleaned_dir / "cleaned_metadata.txt").exists():
                # 优先使用 24K 归一化目录 segments/deduce24k
                deduce24k = data_ready / getattr(CleanConfig, 'DEDUCED_24K_SUBDIR', 'deduce24k')
                if deduce24k.exists() and (deduce24k / "cleaned_metadata.txt").exists():
                    train_dir = deduce24k
                    print(f"📂 使用 24K 归一化数据: {train_dir}")
                else:
                    train_dir = cleaned_dir
                try:
                    train_count, val_count = _split_cleaned_meta_to_train_val(train_dir, val_ratio=args.val_ratio)
                except (FileNotFoundError, ValueError) as e:
                    print(f"❌ 拆分失败: {e}")
                    return
            elif cleaned_dir.exists() and _is_tts_data_ready(cleaned_dir):
                train_dir = cleaned_dir
            else:
                print("⚠️ --train_only 要求 data_path 或 data_path/cleaned_audio 下已有 train.csv、val.csv、meta_train_vits.txt，或 cleaned_metadata.txt 以自动拆分")
                return
            trainer.data_path = str(train_dir)
            trainer.train_csv = train_dir / "train.csv"
            trainer.val_csv = train_dir / "val.csv"
            config["train_csv"] = str(trainer.train_csv)
            config["eval_csv"] = str(trainer.val_csv)
            print(f"✅ 跳过清洗，直接训练: {trainer.data_path}")
            trainer.train(epochs=args.epochs, log_path=log_path, config=config)
            print("=" * 60)
            print(f"📄 完整日志已保存: {log_path}")
            return
        

        # ========== 默认 F5 流程：清洗 → 拆分 cleaned_meta → 训练 ==========
        # 若 segments 或 meta 不存在，先尝试从 dataset/labels + dataset/downloads 重新加载并生成 segments
        if not segments_path.exists() or not (segments_path / meta_name).exists():
            if DATASET_LABELS.is_dir() and DATASET_DOWNLOADS.is_dir():
                print("📂 segments 或 meta 不存在，正在从 dataset/labels + dataset/downloads 重新加载数据…")
                if ASR_SERVER_URL and not getattr(args, 'skip_cleaning', True) and not _ensure_asr_server(ASR_SERVER_URL):
                    globals()['ASR_SERVER_URL'] = ''
                ok = trainer._run_build_xdataset_from_labels(
                    min_chinese=getattr(args, 'min_chinese', 1),
                    max_samples=getattr(args, 'max_samples', 0),
                    force_rebuild=False,
                )
                if ok:
                    segments_path = Path(args.data_path).resolve()
                    cleaned_dir = segments_path / CleanConfig.CLEANED_SUBDIR
                    print("✅ 已从 labels 重新生成 segments 与 meta_train_vits.txt，继续执行清洗与训练")
                else:
                    print("⚠️ 从 labels 构建未产生数据，请检查 dataset/labels 与 dataset/downloads")
                    return
            else:
                print("⚠️ segments 或 meta 不存在，且未找到 dataset/labels 或 dataset/downloads，无法执行默认流程")
                print("   请恢复 segments 与 meta_train_vits.txt，或确保 dataset/labels、dataset/downloads 存在后重新运行")
                return
            if not segments_path.exists() or not (segments_path / meta_name).exists():
                print("⚠️ 重新加载后仍无 segments/meta，无法执行默认流程")
                return
        # 默认流程要跑清洗时，若使用 ASR 服务则先确保已就绪（未启动则自动拉起）
        if not args.skip_cleaning and ASR_SERVER_URL and not _ensure_asr_server(ASR_SERVER_URL):
            globals()['ASR_SERVER_URL'] = ''
        if not args.skip_cleaning:
            CleanConfig.MIN_CHINESE_CHARS = getattr(args, 'min_chinese', 1)
            CleanConfig.MAX_SAMPLES = getattr(args, 'max_samples', 0)
            CleanConfig.INCLUDE_ALL_WITH_TIMESTAMP = getattr(args, 'include_all_timestamped', False)
            asr_dir = args.asr_alignment_dir if getattr(args, 'asr_alignment_dir', '') else None
            cleaner = DataCleaner(segments_path, meta_name, asr_alignment_dir=asr_dir)
            run_result = cleaner.run()
            total = cleaner.stats.get("total", 0)
            kept = len([r for r in cleaner.detailed_records if r.get("processed")])
            n_ts = len([r for r in cleaner.detailed_records if r.get("ts_path")])
            noalign = cleaner.stats.get("no_ts_file", 0) + cleaner.stats.get("asr_empty_ts", 0)
            print(f"✅ 数据清洗完成: 保留 {kept}/{total} 条 → {cleaner.output_dir}")
            print("")
            print("📊 运行数据与 ASR 时间戳分析:")
            print(f"   总标注记录数: {total}")
            print(f"   有 ASR 时间戳记录数: {n_ts}")
            print(f"   参与训练（清洗通过且有时间戳）: {kept}")
            print(f"   无时间戳（已导出到 noalign/）: {run_result.get('noalign_count', noalign)}")
            print("   是否合理: 参与训练音频均要求有 ASR 时间戳；无时间戳的已单独存于 segments/noalign/，不参与训练。")
            print("")
        else:
            print("⏭️ 跳过清洗（--skip_cleaning）")
            # 仅当 alignasr.txt 不存在或为空时从 asr_alignment 生成，不覆盖已有内容
            alignasr_path = segments_path / "alignasr.txt"
            if not alignasr_path.exists() or alignasr_path.stat().st_size == 0:
                _build_alignasr_from_existing(segments_path, meta_name)

        # 2. 拆分为 train/val：跳过清洗时用 segments/meta_train_vits.txt，否则用 cleaned_metadata
        if args.skip_cleaning and (segments_path / meta_name).exists():
            try:
                train_count, val_count = _split_meta_to_train_val(segments_path, meta_file=meta_name, val_ratio=args.val_ratio)
            except (FileNotFoundError, ValueError) as e:
                print(f"❌ 拆分失败: {e}")
                return
            train_dir = segments_path
        elif cleaned_dir.exists() and (cleaned_dir / "cleaned_metadata.txt").exists():
            # 优先使用 24K 归一化目录 segments/deduce24k 进行训练
            deduce24k = segments_path / getattr(CleanConfig, 'DEDUCED_24K_SUBDIR', 'deduce24k')
            if deduce24k.exists() and (deduce24k / "cleaned_metadata.txt").exists():
                train_dir = deduce24k
                print(f"📂 使用 24K 归一化数据: {train_dir}")
            else:
                train_dir = cleaned_dir
            try:
                train_count, val_count = _split_cleaned_meta_to_train_val(train_dir, val_ratio=args.val_ratio)
            except (FileNotFoundError, ValueError) as e:
                traceback.print_exc()
                print(f"❌ 拆分失败: {e}")
                return
        else:
            print("⚠️ 未找到 cleaned_audio/cleaned_metadata.txt 或 segments/meta_train_vits.txt，请先执行清洗或提供数据")
            return

        # 3. 训练（--no_train 时仅输出统计，不执行训练）
        trainer.data_path = str(train_dir)
        trainer.train_csv = train_dir / "train.csv"
        trainer.val_csv = train_dir / "val.csv"
        config["train_csv"] = str(trainer.train_csv)
        config["eval_csv"] = str(trainer.val_csv)
        print(f"📊 训练数据就绪: {trainer.data_path}（训练 {train_count} 条, 验证 {val_count} 条）")
        if getattr(args, 'no_train', False):
            print("⏭️ 已跳过训练（--no_train）")
        else:
            print(f"🚀 开始训练: {trainer.data_path}")
            trainer.train(epochs=args.epochs, log_path=log_path, config=config)

        print("=" * 60)
        print(f"📄 完整日志已保存: {log_path}")
        print("✅ F5 流程完成：数据加载 → 清洗" + ("" if getattr(args, 'no_train', False) else " → 训练"))
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        sys.stdout = _stdout_orig
        sys.stderr = _stderr_orig
        tee.close()


if __name__ == '__main__':
    main()
