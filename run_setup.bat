@echo off
chcp 65001 >nul
echo ========================================
echo   声纹学习环境一键配置脚本
echo ========================================
echo.

:: 检查conda
where conda >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] conda未安装，请先安装Anaconda或Miniconda
    pause
    exit /b 1
)
echo [SUCCESS] conda已安装

:: 检查git
where git >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] git未安装，请先安装git
    pause
    exit /b 1
)
echo [SUCCESS] git已安装

:: 检查UV
where uv >nul 2>&1
if %errorlevel% neq 0 (
    echo [INFO] UV未安装，正在安装...
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
)
echo [SUCCESS] UV已安装

:: 配置UV阿里镜像
echo [INFO] 配置UV使用阿里PyPI镜像...
if not exist "%USERPROFILE%\.config\uv" mkdir "%USERPROFILE%\.config\uv"
(
echo [pip]
echo index-url = "https://mirrors.aliyun.com/pypi/simple/"
echo trusted-host = ["mirrors.aliyun.com"]
) > "%USERPROFILE%\.config\uv\uv.toml"
echo [SUCCESS] UV已配置阿里镜像

:: 检查/创建conda环境 xiaozhi
echo [INFO] 检查conda环境'xiaozhi'...
conda env list | findstr "^xiaozhi " >nul
if %errorlevel% equ 0 (
    echo [WARN] conda环境 'xiaozhi' 已存在
) else (
    echo [INFO] 创建conda环境 'xiaozhi' (Python 3.9)...
    conda create -n xiaozhi python=3.9 -y
    if %errorlevel% neq 0 (
        echo [ERROR] conda环境创建失败
        pause
        exit /b 1
    )
    echo [SUCCESS] conda环境创建成功
)

:: 创建项目目录
echo [INFO] 创建项目目录: voice_study
if not exist "voice_study" mkdir "voice_study"
cd "voice_study"
echo [SUCCESS] 项目目录: %CD%

:: 步骤2: 批量克隆仓库
echo.
echo ========================================
echo   步骤2: 批量克隆仓库
echo ========================================

:: 克隆 vosk-api
echo [INFO] 【开始克隆 vosk-api】
if exist "vosk-api" (
    echo [WARN] 目录 vosk-api 已存在，跳过克隆
) else (
    git clone https://github.com/alphacep/vosk-api.git vosk-api --depth 1
    if %errorlevel% equ 0 (
        echo [SUCCESS] 【vosk-api 克隆成功】
    ) else (
        echo [ERROR] 【vosk-api 克隆失败】
    )
)

:: 克隆 ECAPA-TDNN
echo [INFO] 【开始克隆 ECAPA-TDNN】
if exist "ECAPA-TDNN" (
    echo [WARN] 目录 ECAPA-TDNN 已存在，跳过克隆
) else (
    git clone https://github.com/TaoRuijie/ECAPA-TDNN.git ECAPA-TDNN --depth 1
    if %errorlevel% equ 0 (
        echo [SUCCESS] 【ECAPA-TDNN 克隆成功】
    ) else (
        echo [ERROR] 【ECAPA-TDNN 克隆失败】
    )
)

:: 克隆 voice-pro
echo [INFO] 【开始克隆 voice-pro】
if exist "voice-pro" (
    echo [WARN] 目录 voice-pro 已存在，跳过克隆
) else (
    git clone https://github.com/abus-aikorea/voice-pro.git voice-pro --depth 1
    if %errorlevel% equ 0 (
        echo [SUCCESS] 【voice-pro 克隆成功】
    ) else (
        echo [ERROR] 【voice-pro 克隆失败】
    )
)

:: 克隆 TTS-WebUI
echo [INFO] 【开始克隆 TTS-WebUI】
if exist "TTS-WebUI" (
    echo [WARN] 目录 TTS-WebUI 已存在，跳过克隆
) else (
    git clone https://github.com/rsxdalv/TTS-WebUI.git TTS-WebUI --depth 1
    if %errorlevel% equ 0 (
        echo [SUCCESS] 【TTS-WebUI 克隆成功】
    ) else (
        echo [ERROR] 【TTS-WebUI 克隆失败】
    )
)

:: 步骤3: 依赖安装
echo.
echo ========================================
echo   步骤3: 使用UV+阿里镜像安装依赖
echo ========================================

echo [INFO] 激活conda环境 'xiaozhi'...
call conda activate xiaozhi

if %errorlevel% neq 0 (
    echo [ERROR] conda环境激活失败
    pause
    exit /b 1
)
echo [SUCCESS] conda环境 'xiaozhi' 已激活

echo [INFO] 升级基础工具...
uv pip install --upgrade pip setuptools wheel

:: 安装 vosk-api 依赖
echo [INFO] 【UV安装 vosk-api 依赖】
if exist "vosk-api" (
    cd vosk-api
    uv pip install vosk==0.3.45 librosa==0.10.1 soundfile==0.12.1 pyaudio==0.2.13
    if %errorlevel% equ 0 (
        echo [SUCCESS] 【vosk-api 依赖安装完成】
    ) else (
        echo [ERROR] 【vosk-api 依赖安装失败】
    )
    cd ..
)

:: 安装 ECAPA-TDNN 依赖
echo [INFO] 【UV安装 ECAPA-TDNN 依赖】
if exist "ECAPA-TDNN" (
    cd ECAPA-TDNN
    uv pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 scikit-learn==1.3.2 pandas==2.1.4 numpy==1.26.2 matplotlib==3.8.2 librosa==0.10.1
    if %errorlevel% equ 0 (
        echo [SUCCESS] 【ECAPA-TDNN 依赖安装完成】
    ) else (
        echo [ERROR] 【ECAPA-TDNN 依赖安装失败】
    )
    cd ..
)

:: 安装 voice-pro 依赖
echo [INFO] 【UV安装 voice-pro 依赖】
if exist "voice-pro" (
    cd voice-pro
    uv pip install gradio==4.13.0 transformers==4.36.2 accelerate==0.25.0 ffmpeg-python==0.2.0 sounddevice==0.4.6 fairseq==0.12.2
    if %errorlevel% equ 0 (
        echo [SUCCESS] 【voice-pro 依赖安装完成】
    ) else (
        echo [ERROR] 【voice-pro 依赖安装失败】
    )
    cd ..
)

:: 安装 TTS-WebUI 依赖
echo [INFO] 【UV安装 TTS-WebUI 依赖】
if exist "TTS-WebUI" (
    cd TTS-WebUI
    if exist "requirements.txt" (
        uv pip install -r requirements.txt
    )
    uv pip install gradio==4.13.0 transformers==4.36.2 accelerate==0.25.0 ffmpeg-python==0.2.0 sounddevice==0.4.6
    if %errorlevel% equ 0 (
        echo [SUCCESS] 【TTS-WebUI 依赖安装完成】
    ) else (
        echo [ERROR] 【TTS-WebUI 依赖安装失败】
    )
    cd ..
)

:: 完成总结
echo.
echo ========================================
echo   配置完成总结
echo ========================================
echo.
echo [INFO] 所有操作完成！
echo.
echo ========================================
echo   所有仓库克隆完成！
echo   conda环境: xiaozhi (Python 3.9)
echo   UV已配置阿里镜像
echo   依赖安装完成！
echo ========================================
echo.
echo 项目目录: %CD%
echo.
echo 使用说明:
echo   1. 激活环境: conda activate xiaozhi
echo   2. 进入项目: cd voice_study
echo   3. 各仓库目录:
echo      - vosk-api\    : 声纹快速验证
echo      - ECAPA-TDNN\  : 声纹核心算法
echo      - voice-pro\   : 声纹+语音克隆
echo      - TTS-WebUI\   : 工程化声纹实现
echo.
echo UV常用命令:
echo   - 安装包:   uv pip install ^<package^>
echo   - 卸载包:   uv pip uninstall ^<package^>
echo   - 查看列表: uv pip list
echo   - 导出:     uv pip freeze ^> requirements.txt
echo.
pause
