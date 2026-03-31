# VSCode 终端执行文案

## 第一部分：WSL2/Ubuntu 安装（以管理员身份运行）

以**管理员身份**打开 PowerShell，执行：

```powershell
# 安装WSL2和Ubuntu
wsl --install -d Ubuntu-22.04

# 重启电脑后，设置Ubuntu用户名密码
# 然后进入WSL
wsl
```

---

## 第二部分：在 WSL Ubuntu 中配置环境（复制到VSCode终端执行）

### 步骤1：进入WSL并更新系统

```bash
# 进入WSL（如果是Windows终端，执行）
wsl

# 更新Ubuntu系统
sudo apt update && sudo apt upgrade -y

# 安装基础工具
sudo apt install -y git curl wget vim python3 python3-pip

# 安装conda（Miniconda）
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p $HOME/miniconda3

# 初始化conda
~/miniconda3/bin/conda init bash

# 重新加载配置
source ~/.bashrc
```

### 步骤2：创建conda环境并安装UV

```bash
# 禁用conda自动激活
conda config --set auto_activate_base false

# 创建xiaozhi环境
conda create -n xiaozhi python=3.9 -y

# 安装UV
curl -LsSf https://astral.sh/uv/install.sh | sh

# 添加UV到PATH
export PATH="$HOME/.cargo/bin:$PATH"

# 配置UV使用阿里镜像
mkdir -p ~/.config/uv
cat > ~/.config/uv/uv.toml << 'EOF'
[pip]
index-url = "https://mirrors.aliyun.com/pypi/simple/"
trusted-host = ["mirrors.aliyun.com"]
EOF

echo "UV和阿里镜像配置完成！"
```

### 步骤3：克隆仓库

```bash
# 创建项目目录
mkdir -p ~/voice_study
cd ~/voice_study

# 克隆仓库（跳过ECAPA-TDNN）
echo "[1/3] 克隆 vosk-api..."
git clone https://github.com/alphacep/vosk-api.git --depth 1

echo "[2/3] 克隆 voice-pro..."
git clone https://github.com/abus-aikorea/voice-pro.git --depth 1

echo "[3/3] 克隆 TTS-WebUI..."
git clone https://github.com/rsxdalv/TTS-WebUI.git --depth 1

echo "所有仓库克隆完成！"
ls -la
```

### 步骤4：安装依赖（UV + 阿里镜像）

```bash
# 激活conda环境
conda activate xiaozhi

# 升级基础工具
uv pip install --upgrade pip setuptools wheel

echo "=========================================="
echo "安装 vosk-api 依赖"
echo "=========================================="
uv pip install vosk==0.3.45 librosa==0.10.1 soundfile==0.12.1 pyaudio==0.2.13

echo "=========================================="
echo "安装 voice-pro 依赖"
echo "=========================================="
uv pip install gradio==4.13.0 transformers==4.36.2 accelerate==0.25.0 \
    ffmpeg-python==0.2.0 sounddevice==0.4.6 fairseq==0.12.2

echo "=========================================="
echo "安装 TTS-WebUI 依赖"
echo "=========================================="
cd TTS-WebUI
if [ -f requirements.txt ]; then
    uv pip install -r requirements.txt
fi
uv pip install gradio==4.13.0 transformers==4.36.2 accelerate==0.25.0 \
    ffmpeg-python==0.2.0 sounddevice==0.4.6
cd ..

echo "=========================================="
echo "安装 PyTorch（CPU版本）"
echo "=========================================="
uv pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
    --index-url https://download.pytorch.org/whl/cpu

echo "=========================================="
echo "安装其他常用依赖"
echo "=========================================="
uv pip install numpy==1.26.2 pandas==2.1.4 matplotlib==3.8.2 \
    scikit-learn==1.3.2 scipy==1.11.4

echo "=========================================="
echo "安装 TTS（语音克隆）"
echo "=========================================="
uv pip install TTS==0.22.0

echo "=========================================="
echo "所有依赖安装完成！"
echo "=========================================="
uv pip list
```

---

## 第三部分：运行Demo

### Demo 1: Vosk 语音识别

```bash
# 下载中文模型
mkdir -p ~/voice_study/model
cd ~/voice_study/model
wget https://alphacephei.com/vosk/models/vosk-model-small-cn-0.22.zip
unzip vosk-model-small-cn-0.22.zip
rm vosk-model-small-cn-0.22.zip

# 运行Demo（需要一个WAV文件）
cd ~/voice_study
python demo1_vosk_asr.py --file your_audio.wav

# 或使用麦克风（WSL需要配置音频）
# python demo1_vosk_asr.py --mic
```

### Demo 2: 声纹识别

```bash
cd ~/voice_study

# 比较两个音频
python demo2_speaker_recognition.py --compare speaker1.wav speaker2.wav

# 注册说话人
python demo2_speaker_recognition.py --enroll ./speaker_audio/

# 验证说话人
python demo2_speaker_recognition.py --verify test.wav ./speaker_audio/speaker_embedding.npy
```

### Demo 3: 语音克隆

```bash
cd ~/voice_study

# 基本语音克隆
python demo3_voice_cloning.py --reference reference.wav --text "你好，这是克隆的声音" --output cloned.wav

# 提取参考音频片段
python demo3_voice_cloning.py --extract input.mp3 30 10

# 转换音频格式
python demo3_voice_cloning.py --convert input.mp3 output.wav
```

---

## 快捷命令（保存到 ~/.bashrc）

```bash
# 添加到 ~/.bashrc
cat >> ~/.bashrc << 'EOF'

# Voice Study 快捷命令
alias vs='cd ~/voice_study && conda activate xiaozhi'
alias vs-demo1='cd ~/voice_study && python demo1_vosk_asr.py'
alias vs-demo2='cd ~/voice_study && python demo2_speaker_recognition.py'
alias vs-demo3='cd ~/voice_study && python demo3_voice_cloning.py'
EOF

source ~/.bashrc
```

---

## 常见问题

### Q1: WSL音频问题
```bash
# 安装WSL音频支持
sudo apt install pulseaudio libpulse0
export PULSE_SERVER=/mnt/wslg/PulseServer
```

### Q2: 模型下载慢
```bash
# 使用国内镜像或提前下载
# Vosk模型：https://alphacephei.com/vosk/models
# 手动下载后放入 ~/voice_study/model/ 目录
```

### Q3: CUDA支持（如果需要GPU）
```bash
# 安装CUDA版本的PyTorch
uv pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 \
    --index-url https://download.pytorch.org/whl/cu118
```

### Q4: 内存不足
```bash
# 创建swap文件
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

---

## 文件说明

| 文件 | 说明 |
|------|------|
| `demo1_vosk_asr.py` | Vosk语音识别Demo |
| `demo2_speaker_recognition.py` | ECAPA-TDNN声纹识别Demo |
| `demo3_voice_cloning.py` | Coqui TTS语音克隆Demo |
| `voice_study/vosk-api/` | Vosk API仓库 |
| `voice_study/voice-pro/` | Voice Pro仓库 |
| `voice_study/TTS-WebUI/` | TTS WebUI仓库 |

---

## 开始运行

1. **复制第一部分**到管理员PowerShell → 安装WSL2
2. **复制第二部分**到VSCode终端 → 配置环境
3. **复制第三部分** → 运行Demo

祝你使用愉快！
