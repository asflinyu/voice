@echo off
echo ==========================================
echo  Installing TTS Dependencies
echo ==========================================

set PYTHON=D:\Users\Administrator\miniconda3\envs\xiaozhi\python
set PIP=D:\Users\Administrator\miniconda3\envs\xiaozhi\python -m pip

:: Install basic dependencies
echo [1/3] Installing base packages...
%PIP% install gradio soundfile torchaudio -i https://mirrors.aliyun.com/pypi/simple/ --quiet

:: Install F5-TTS
echo [2/3] Installing F5-TTS...
%PIP% install f5-tts -i https://mirrors.aliyun.com/pypi/simple/ --quiet 2>nul

:: Install CosyVoice dependencies
echo [3/3] Installing CosyVoice dependencies...
%PIP% install transformers accelerate -i https://mirrors.aliyun.com/pypi/simple/ --quiet

echo [OK] Installation complete!
pause
