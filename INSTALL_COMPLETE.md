# 声纹学习环境 - 安装完成报告

##  安装状态

###  环境配置
| 项目 | 状态 | 详情 |
|------|------|------|
| conda环境 xiaozhi |  | Python 3.10.20 |
| UV包管理器 |  | v0.10.10 |
| 阿里PyPI镜像 |  | 已配置 |

###  已安装依赖（xiaozhi环境）
| 包名 | 版本 | 用途 |
|------|------|------|
| vosk | 0.3.45 | 语音识别 |
| torch | 2.1.0 | 深度学习框架 |
| torchaudio | 2.1.0 | 音频处理 |
| torchvision | 0.16.0 | 图像处理 |
| librosa | 0.10.1 | 音频特征提取 |
| soundfile | 0.12.1 | 音频读写 |
| numpy | 1.26.2 | 数值计算 |
| pandas | 2.0.3 | 数据处理 |
| scikit-learn | 1.7.2 | 机器学习 |
| matplotlib | 3.10.3 | 可视化 |
| gradio | 5.37.1 | Web界面 |
| transformers | 4.51.3 | NLP模型 |
| scipy | 1.15.3 | 科学计算 |
| uv | 0.10.10 | 包管理器 |

###  可用Demo文件
| 文件 | 功能 | 位置 |
|------|------|------|
| demo1_vosk_asr.py | Vosk语音识别 | voice_study/ |
| demo2_speaker_recognition.py | ECAPA-TDNN声纹识别 | voice_study/ |
| demo3_voice_cloning.py | Coqui TTS语音克隆 | voice_study/ |
| run_demo.bat | 图形化启动器 | voice_study/ |

---

##  快速开始

### 方式1：使用启动器（推荐新手）
```cmd
cd d:\wawa\clonevoice\voice_study
run_demo.bat
```
然后按提示选择Demo运行。

### 方式2：命令行运行
```cmd
:: 激活环境并进入目录
conda activate xiaozhi
cd d:\wawa\clonevoice\voice_study

:: Demo1: 语音识别（需要WAV文件和模型）
python demo1_vosk_asr.py --file your_audio.wav

:: Demo2: 声纹识别（需要两个WAV文件）
python demo2_speaker_recognition.py --compare speaker1.wav speaker2.wav

:: Demo3: 语音克隆（需要参考音频）
python demo3_voice_cloning.py --reference ref.wav --text "你好，这是克隆的声音"
```

---

##  后续步骤

### 1. 下载Vosk中文模型（Demo1需要）
```cmd
cd d:\wawa\clonevoice\voice_study
mkdir model
cd model

:: 下载模型（约40MB）
powershell -Command "Invoke-WebRequest -Uri 'https://alphacephei.com/vosk/models/vosk-model-small-cn-0.22.zip' -OutFile 'vosk-model-small-cn-0.22.zip'"

:: 解压
powershell -Command "Expand-Archive -Path 'vosk-model-small-cn-0.22.zip' -DestinationPath '.'"
```

### 2. 安装可选依赖（如需完整功能）
```cmd
conda activate xiaozhi
uv pip install --system accelerate==0.25.0 ffmpeg-python==0.2.0 sounddevice==0.4.6
uv pip install --system TTS==0.22.0
```

### 3. 准备测试音频
- 录制或下载一些WAV格式的音频文件
- 放在 voice_study/ 目录下

---

##  文件位置总览

```
d:\wawa\clonevoice\
├── voice_study\                  # 项目目录
│   ├── demo1_vosk_asr.py        # 语音识别Demo
│   ├── demo2_speaker_recognition.py  # 声纹识别Demo
│   ├── demo3_voice_cloning.py   # 语音克隆Demo
│   ├── run_demo.bat             # 启动器
│   └── model\                   # 模型目录（需创建）
│
├── WSL2_INSTALL_GUIDE.md        # WSL2安装指南
├── README_RUN_IN_VSCODE.md      # VSCode执行文案
├── setup.bat                    # 自动安装脚本
├── demo1_vosk_asr.py            # Demo1原始文件
├── demo2_speaker_recognition.py # Demo2原始文件
└── demo3_voice_cloning.py       # Demo3原始文件
```

---

##  常见问题

### Q1: 提示缺少模型文件
**解决**：下载Vosk中文模型到 `voice_study/model/vosk-model-small-cn-0.22/`

### Q2: 音频格式错误
**解决**：确保使用单声道16位PCM WAV格式音频

### Q3: conda环境无法激活
**解决**：
```cmd
:: 查看所有环境
conda env list

:: 手动激活
conda activate xiaozhi

:: 如果失败，使用完整路径
call C:\Users\Administrator\miniconda3\Scripts\activate.bat xiaozhi
```

---

##  恭喜！

所有核心依赖已安装到 **conda xiaozhi** 环境！
现在你可以运行Demo开始学习声纹技术了。

**下一步**：双击运行 `voice_study/run_demo.bat` 开始体验！
