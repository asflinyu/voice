@echo off
title WhisperX Model Downloader
echo ==========================================
echo WhisperX Model Downloader
echo ==========================================
echo.
echo [INFO] Downloading faster-whisper-large-v2 (~3GB)
echo [INFO] Supports resume. Safe to close and restart.
echo.

cd /d "%~dp0"

conda run -n xiaozhi python download_whisperx_model.py

echo.
echo ==========================================
if %ERRORLEVEL% == 0 (
    echo [OK] Download complete!
) else (
    echo [WARN] Download incomplete. Run again to resume.
)
echo ==========================================
pause
