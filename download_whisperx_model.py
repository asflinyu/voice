#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WhisperX 模型下载器 - 支持断点续传
下载 faster-whisper-large-v2 模型（约3GB）
"""

import os
import sys
import time
from pathlib import Path

# 模型信息
MODEL_NAME = "Systran/faster-whisper-large-v2"
CACHE_DIR = Path.home() / ".cache" / "huggingface" / "hub"

def get_cache_size():
    """获取已下载的大小"""
    model_dir = CACHE_DIR / f"models--{MODEL_NAME.replace('/', '--')}"
    if not model_dir.exists():
        return 0
    
    total_size = 0
    for file in model_dir.rglob("*"):
        if file.is_file():
            total_size += file.stat().st_size
    return total_size

def format_size(size_bytes):
    """格式化文件大小"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} TB"

def download_with_progress():
    """下载模型并显示进度"""
    try:
        import whisperx
        import torch
        print("[检查] WhisperX 已安装")
    except ImportError:
        print("[安装] 正在安装 WhisperX...")
        os.system("uv pip install whisperx --index-url https://mirrors.aliyun.com/pypi/simple/ -q")
        import whisperx
        import torch
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[设备] 使用 {device.upper()}")
    print(f"[缓存] {CACHE_DIR}")
    
    # 显示初始状态
    initial_size = get_cache_size()
    print(f"[初始] 已下载: {format_size(initial_size)}")
    print(f"[目标] faster-whisper-large-v2 (约 3 GB)")
    print("-" * 60)
    
    # 开始下载
    print("[开始] 正在加载模型（首次会自动下载）...")
    print("[提示] 下载过程约 5-15 分钟，取决于网速")
    print("[提示] 支持断点续传，可随时中断后再继续")
    print("-" * 60)
    
    start_time = time.time()
    last_size = initial_size
    
    try:
        # 加载模型（会自动下载）
        compute_type = "float16" if device == "cuda" else "int8"
        model = whisperx.load_model("large-v2", device, compute_type=compute_type)
        
        # 显示最终状态
        final_size = get_cache_size()
        elapsed = time.time() - start_time
        
        print("-" * 60)
        print(f"[完成] 模型下载成功！")
        print(f"[大小] {format_size(final_size)}")
        print(f"[耗时] {elapsed/60:.1f} 分钟")
        print(f"[速度] {format_size((final_size - initial_size) / elapsed)}/s")
        return True
        
    except KeyboardInterrupt:
        print("\n[中断] 下载被用户中断")
        current_size = get_cache_size()
        print(f"[进度] 当前已下载: {format_size(current_size)}")
        print("[提示] 再次运行脚本可继续下载")
        return False
    except Exception as e:
        print(f"\n[错误] 下载失败: {e}")
        current_size = get_cache_size()
        print(f"[进度] 当前已下载: {format_size(current_size)}")
        return False

def main():
    print("=" * 60)
    print("WhisperX 模型下载器")
    print("=" * 60)
    
    # 检查 HuggingFace 镜像
    if "HF_ENDPOINT" not in os.environ:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        print("[镜像] 使用 HF-Mirror 加速下载")
    
    # 开始下载
    success = download_with_progress()
    
    if success:
        print("\n[成功] 模型已准备就绪，可以使用 demo4_whisperx_diarization.py")
        sys.exit(0)
    else:
        print("\n[失败] 请检查网络连接后重试")
        sys.exit(1)

if __name__ == "__main__":
    main()
