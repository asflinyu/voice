#!/usr/bin/env python3
"""直接测试 F5-TTS"""
import sys
import os
sys.path.insert(0, 'd:/wawa/clonevoice/F5-TTS')

from f5_tts.api import F5TTS
import soundfile as sf
import time

print("[1/3] Loading F5-TTS model...")
tts = F5TTS()
print("[OK] Model loaded")

print("\n[2/3] Checking methods...")
methods = [m for m in dir(tts) if not m.startswith('_')]
print("Available methods:", methods)

if 'infer' in methods:
    print("[OK] Found 'infer' method")
else:
    print("[ERROR] No 'infer' method found!")
    sys.exit(1)

print("\n[3/3] Testing synthesis...")
audio_file = "d:/wawa/clonevoice/15814478064_20260328_151418.m4a"
wav_file = "d:/wawa/clonevoice/test_ref.wav"

if not os.path.exists(audio_file):
    print(f"[ERROR] Audio file not found: {audio_file}")
    sys.exit(1)

# Convert m4a to wav first
print("Converting m4a to wav...")
import subprocess
subprocess.run([
    "D:\\Users\\Administrator\\miniconda3\\envs\\xiaozhi\\Library\\bin\\ffmpeg.exe",
    "-i", audio_file,
    "-ar", "24000",
    "-ac", "1",
    wav_file,
    "-y"
], check=True, capture_output=True)
print(f"[OK] Converted to {wav_file}")

start = time.time()
try:
    wav, sr = tts.infer(
        ref_file=wav_file,
        ref_text="",
        gen_text="我真的想你了啊"
    )
    elapsed = time.time() - start
    
    output_path = "d:/wawa/clonevoice/test_output.wav"
    sf.write(output_path, wav, sr)
    print(f"[OK] Generated in {elapsed:.2f}s")
    print(f"[OK] Output: {output_path}")
except Exception as e:
    print(f"[ERROR] {e}")
    import traceback
    traceback.print_exc()
