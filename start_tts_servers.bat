@echo off
echo ==========================================
echo  Starting TTS Servers
echo ==========================================
echo.

set PYTHON=D:\Users\Administrator\miniconda3\envs\xiaozhi\python

:: Start F5-TTS Server
echo [1/2] Starting F5-TTS on port 7862...
start "F5-TTS Server" cmd /c "cd /d d:\wawa\clonevoice && %PYTHON% f5_tts_web.py"

:: Wait a bit
timeout /t 3 /nobreak >nul

:: Start CosyVoice Server
echo [2/2] Starting CosyVoice on port 7863...
start "CosyVoice Server" cmd /c "cd /d d:\wawa\clonevoice && %PYTHON% cosyvoice_web.py"

echo.
echo ==========================================
echo  Servers starting...
echo  F5-TTS:     http://127.0.0.1:7862
echo  CosyVoice:  http://127.0.0.1:7863
echo ==========================================
echo.
pause
