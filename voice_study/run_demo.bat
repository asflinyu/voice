@echo off
chcp 65001 >nul
title Voice Study Demo
cd /d "%~dp0"

echo ========================================
echo   声纹学习 Demo 启动器
echo ========================================
echo.

:: 激活conda环境
call conda activate xiaozhi
if %errorlevel% neq 0 (
    echo [错误] 无法激活xiaozhi环境
    pause
    exit /b 1
)

echo [OK] conda环境: xiaozhi
echo.

:: 显示菜单
echo 请选择要运行的Demo:
echo.
echo 1. Demo1 - Vosk语音识别
echo    用法: python demo1_vosk_asr.py --file audio.wav
echo.
echo 2. Demo2 - 声纹识别
echo    用法: python demo2_speaker_recognition.py --compare a.wav b.wav
echo.
echo 3. Demo3 - 语音克隆
echo    用法: python demo3_voice_cloning.py --reference ref.wav --text "你好"
echo.
echo 4. 安装缺失依赖
echo.
echo 0. 退出
echo.

set /p choice="请输入选项 (0-4): "

if "%choice%"=="1" (
    echo.
    echo [Demo1] Vosk语音识别
    echo 请准备WAV音频文件...
    set /p audiofile="请输入WAV文件路径: "
    python demo1_vosk_asr.py --file "%audiofile%"
) else if "%choice%"=="2" (
    echo.
    echo [Demo2] 声纹识别
    set /p audio1="请输入第一个WAV文件: "
    set /p audio2="请输入第二个WAV文件: "
    python demo2_speaker_recognition.py --compare "%audio1%" "%audio2%"
) else if "%choice%"=="3" (
    echo.
    echo [Demo3] 语音克隆
    set /p refaudio="请输入参考WAV文件: "
    set /p text="请输入要合成的文本: "
    python demo3_voice_cloning.py --reference "%refaudio%" --text "%text%"
) else if "%choice%"=="4" (
    echo.
    echo [安装依赖] 使用UV+阿里镜像...
    uv pip install --system accelerate==0.25.0 ffmpeg-python==0.2.0 sounddevice==0.4.6
    uv pip install --system TTS==0.22.0
) else if "%choice%"=="0" (
    exit /b 0
) else (
    echo [错误] 无效选项
)

echo.
pause
