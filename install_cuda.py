#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Install CUDA PyTorch for RTX 3060"""

import subprocess
import sys

def run_cmd(cmd, desc):
    print(f"\n{'='*50}")
    print(f"[步骤] {desc}")
    print(f"{'='*50}")
    result = subprocess.run(cmd, shell=True, capture_output=False, text=True)
    return result.returncode == 0

def main():
    print("\n" + "="*50)
    print("  Installing CUDA PyTorch for RTX 3060")
    print("="*50 + "\n")
    
    # Step 1: Uninstall CPU torch
    if not run_cmd("uv pip uninstall torch torchvision torchaudio -y --system", 
                   "卸载CPU版PyTorch"):
        print("[警告] 卸载可能失败，继续安装...")
    
    # Step 2: Install CUDA torch
    print("\n[提示] 下载约2GB，需要5-10分钟，请耐心等待...")
    if not run_cmd("uv pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118 --system",
                   "安装CUDA 11.8版PyTorch"):
        print("[错误] 安装失败")
        return 1
    
    # Step 3: Verify
    print("\n" + "="*50)
    print("[验证] 检查GPU是否可用...")
    print("="*50)
    
    verify_cmd = '''python -c "import torch; print('\n' + '='*50); print('PyTorch版本:', torch.__version__); print('CUDA可用:', torch.cuda.is_available()); print('CUDA版本:', torch.version.cuda if torch.cuda.is_available() else 'N/A'); print('GPU数量:', torch.cuda.device_count()); [print(f'GPU {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else print('未检测到GPU'); print('='*50)"'''
    
    subprocess.run(verify_cmd, shell=True)
    
    print("\n✅ 安装完成！")
    return 0

if __name__ == "__main__":
    sys.exit(main())
