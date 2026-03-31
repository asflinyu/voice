@echo off
chcp 65001 >nul
echo ========================================
echo  Installing CUDA PyTorch for RTX 3060
echo ========================================
echo.

:: Activate conda
call conda activate xiaozhi
if errorlevel 1 (
    echo [ERROR] Failed to activate xiaozhi environment
    pause
    exit /b 1
)

echo [1/4] Uninstalling CPU version torch...
uv pip uninstall torch torchvision torchaudio -y --system

echo.
echo [2/4] Installing CUDA 11.8 version torch...
echo This may take 5-10 minutes, please wait...
uv pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118 --system

echo.
echo [3/4] Installing additional CUDA libraries...
uv pip install nvidia-cudnn-cu11 nvidia-cuda-runtime-cu11 --system

echo.
echo [4/4] Verifying installation...
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"

echo.
echo ========================================
echo Installation Complete!
echo ========================================
pause
