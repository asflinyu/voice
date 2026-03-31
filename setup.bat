@echo off
chcp 65001 >nul
title Voice Study Setup
echo ========================================
echo   Voice Study Environment Setup
echo ========================================
echo.

:: Check conda
echo [INFO] Checking conda installation...
where conda >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] conda not found. Please install Anaconda or Miniconda first.
    pause
    exit /b 1
)
echo [OK] conda is installed

:: Check git
echo [INFO] Checking git installation...
where git >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] git not found. Please install git first.
    pause
    exit /b 1
)
echo [OK] git is installed

:: Check/Install UV
echo [INFO] Checking UV installation...
where uv >nul 2>&1
if %errorlevel% neq 0 (
    echo [INFO] UV not found. Installing UV...
    powershell -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
)
echo [OK] UV is installed

:: Configure UV with Aliyun mirror
echo [INFO] Configuring UV with Aliyun PyPI mirror...
if not exist "%USERPROFILE%\.config\uv" mkdir "%USERPROFILE%\.config\uv"
echo [pip] > "%USERPROFILE%\.config\uv\uv.toml"
echo index-url = "https://mirrors.aliyun.com/pypi/simple/" >> "%USERPROFILE%\.config\uv\uv.toml"
echo [OK] UV configured with Aliyun mirror

:: Check/Create conda environment xiaozhi
echo [INFO] Checking conda environment 'xiaozhi'...
conda env list | findstr "^xiaozhi " >nul
if %errorlevel% equ 0 (
    echo [WARN] conda environment 'xiaozhi' already exists
) else (
    echo [INFO] Creating conda environment 'xiaozhi' (Python 3.9)...
    conda create -n xiaozhi python=3.9 -y
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create conda environment
        pause
        exit /b 1
    )
    echo [OK] conda environment created
)

:: Create project directory
echo [INFO] Creating project directory: voice_study
if not exist "voice_study" mkdir "voice_study"
cd "voice_study"
echo [OK] Project directory: %CD%

:: Step 2: Clone repositories
echo.
echo ========================================
echo   Step 2: Clone Repositories
echo ========================================

:: Clone vosk-api
echo [INFO] [Cloning vosk-api]
if exist "vosk-api" (
    echo [SKIP] Directory vosk-api already exists
) else (
    git clone https://github.com/alphacep/vosk-api.git vosk-api --depth 1
    if %errorlevel% equ 0 (
        echo [OK] vosk-api cloned successfully
    ) else (
        echo [FAIL] Failed to clone vosk-api
    )
)

:: Clone ECAPA-TDNN
echo [INFO] [Cloning ECAPA-TDNN]
if exist "ECAPA-TDNN" (
    echo [SKIP] Directory ECAPA-TDNN already exists
) else (
    git clone https://github.com/TaoRuijie/ECAPA-TDNN.git ECAPA-TDNN --depth 1
    if %errorlevel% equ 0 (
        echo [OK] ECAPA-TDNN cloned successfully
    ) else (
        echo [FAIL] Failed to clone ECAPA-TDNN
    )
)

:: Clone voice-pro
echo [INFO] [Cloning voice-pro]
if exist "voice-pro" (
    echo [SKIP] Directory voice-pro already exists
) else (
    git clone https://github.com/abus-aikorea/voice-pro.git voice-pro --depth 1
    if %errorlevel% equ 0 (
        echo [OK] voice-pro cloned successfully
    ) else (
        echo [FAIL] Failed to clone voice-pro
    )
)

:: Clone TTS-WebUI
echo [INFO] [Cloning TTS-WebUI]
if exist "TTS-WebUI" (
    echo [SKIP] Directory TTS-WebUI already exists
) else (
    git clone https://github.com/rsxdalv/TTS-WebUI.git TTS-WebUI --depth 1
    if %errorlevel% equ 0 (
        echo [OK] TTS-WebUI cloned successfully
    ) else (
        echo [FAIL] Failed to clone TTS-WebUI
    )
)

:: Step 3: Install dependencies
echo.
echo ========================================
echo   Step 3: Install Dependencies with UV
echo ========================================

echo [INFO] Activating conda environment 'xiaozhi'...
call conda activate xiaozhi

if %errorlevel% neq 0 (
    echo [ERROR] Failed to activate conda environment
    pause
    exit /b 1
)
echo [OK] conda environment 'xiaozhi' activated

echo [INFO] Upgrading base tools...
uv pip install --upgrade pip setuptools wheel

:: Install vosk-api dependencies
echo [INFO] [Installing vosk-api dependencies]
if exist "vosk-api" (
    cd vosk-api
    uv pip install vosk==0.3.45 librosa==0.10.1 soundfile==0.12.1 pyaudio==0.2.13
    if %errorlevel% equ 0 (
        echo [OK] vosk-api dependencies installed
    ) else (
        echo [FAIL] Failed to install vosk-api dependencies
    )
    cd ..
)

:: Install ECAPA-TDNN dependencies
echo [INFO] [Installing ECAPA-TDNN dependencies]
if exist "ECAPA-TDNN" (
    cd ECAPA-TDNN
    uv pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 scikit-learn==1.3.2 pandas==2.1.4 numpy==1.26.2 matplotlib==3.8.2 librosa==0.10.1
    if %errorlevel% equ 0 (
        echo [OK] ECAPA-TDNN dependencies installed
    ) else (
        echo [FAIL] Failed to install ECAPA-TDNN dependencies
    )
    cd ..
)

:: Install voice-pro dependencies
echo [INFO] [Installing voice-pro dependencies]
if exist "voice-pro" (
    cd voice-pro
    uv pip install gradio==4.13.0 transformers==4.36.2 accelerate==0.25.0 ffmpeg-python==0.2.0 sounddevice==0.4.6 fairseq==0.12.2
    if %errorlevel% equ 0 (
        echo [OK] voice-pro dependencies installed
    ) else (
        echo [FAIL] Failed to install voice-pro dependencies
    )
    cd ..
)

:: Install TTS-WebUI dependencies
echo [INFO] [Installing TTS-WebUI dependencies]
if exist "TTS-WebUI" (
    cd TTS-WebUI
    if exist "requirements.txt" (
        uv pip install -r requirements.txt
    )
    uv pip install gradio==4.13.0 transformers==4.36.2 accelerate==0.25.0 ffmpeg-python==0.2.0 sounddevice==0.4.6
    if %errorlevel% equ 0 (
        echo [OK] TTS-WebUI dependencies installed
    ) else (
        echo [FAIL] Failed to install TTS-WebUI dependencies
    )
    cd ..
)

:: Summary
echo.
echo ========================================
echo   Setup Complete Summary
echo ========================================
echo.
echo [INFO] All operations completed!
echo.
echo ========================================
echo   All repositories cloned!
echo   conda environment: xiaozhi (Python 3.9)
echo   UV configured with Aliyun mirror
echo   Dependencies installed!
echo ========================================
echo.
echo Project directory: %CD%
echo.
echo Usage:
echo   1. Activate environment: conda activate xiaozhi
echo   2. Enter project: cd voice_study
echo   3. Repository directories:
echo      - vosk-api\    : Speaker verification
echo      - ECAPA-TDNN\  : Speaker recognition algorithm
echo      - voice-pro\   : Voice + Voice cloning
echo      - TTS-WebUI\   : Production voice implementation
echo.
echo UV commands:
echo   - Install:   uv pip install package_name
echo   - Uninstall: uv pip uninstall package_name
echo   - List:      uv pip list
echo   - Export:    uv pip freeze ^> requirements.txt
echo.
pause
