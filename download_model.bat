@echo off
echo ========================================
echo  Downloading Vosk Chinese Model
echo ========================================
echo.

set MODEL_DIR=d:\wawa\clonevoice\model
set MODEL_URL=https://alphacephei.com/vosk/models/vosk-model-small-cn-0.22.zip
set MODEL_ZIP=%MODEL_DIR%\vosk-model-small-cn-0.22.zip

if not exist "%MODEL_DIR%" mkdir "%MODEL_DIR%"

echo [1/3] Downloading model (about 40MB)...
powershell -Command "Invoke-WebRequest -Uri '%MODEL_URL%' -OutFile '%MODEL_ZIP%' -UseBasicParsing"
if errorlevel 1 (
    echo [ERROR] Download failed
    exit /b 1
)

echo [2/3] Extracting...
powershell -Command "Expand-Archive -Path '%MODEL_ZIP%' -DestinationPath '%MODEL_DIR%' -Force"
if errorlevel 1 (
    echo [ERROR] Extract failed
    exit /b 1
)

echo [3/3] Cleaning up...
del "%MODEL_ZIP%"

echo.
echo ========================================
echo  Model installed successfully!
echo  Location: %MODEL_DIR%\vosk-model-small-cn-0.22
echo ========================================
