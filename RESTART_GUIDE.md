# 重启后操作指南

## 第一步：验证环境（打开CMD或PowerShell）

```cmd
:: 1. 检查conda环境
conda env list

:: 2. 激活xiaozhi环境
conda activate xiaozhi

:: 3. 检查Python版本
python --version
:: 应该显示: Python 3.10.x

:: 4. 检查关键依赖
uv pip list | findstr "vosk torch librosa"
```

## 第二步：运行Demo（3种方式）

### 方式1：双击运行（最简单）
```
打开文件夹: d:\wawa\clonevoice\voice_study\
双击运行: run_demo.bat
按提示选择 1/2/3 运行对应Demo
```

### 方式2：命令行运行
```cmd
:: 进入目录
cd d:\wawa\clonevoice\voice_study

:: 激活环境
conda activate xiaozhi

:: 运行Demo1 - 语音识别
python demo1_vosk_asr.py --file "你的音频文件.wav"

:: 运行Demo2 - 声纹识别
python demo2_speaker_recognition.py --compare "音频1.wav" "音频2.wav"

:: 运行Demo3 - 语音克隆
python demo3_voice_cloning.py --reference "参考音频.wav" --text "要合成的文本"
```

### 方式3：VSCode中运行
```
1. 打开VSCode
2. 打开文件夹: d:\wawa\clonevoice\voice_study\
3. 打开终端 (Ctrl + `)
4. 运行: conda activate xiaozhi
5. 运行: python demo1_vosk_asr.py --help
```

## 第三步：检查WSL（如果安装了）

```powershell
:: 检查WSL状态
wsl --status

:: 进入WSL
wsl

:: 在WSL中检查环境
which python
which uv
```

## 常见问题

### Q1: 提示"conda 不是内部命令"
**解决**: 添加conda到环境变量，或运行:
```
%USERPROFILE%\miniconda3\Scripts\conda.exe activate xiaozhi
```

### Q2: 提示缺少某个包
**解决**: 在xiaozhi环境中安装:
```cmd
conda activate xiaozhi
uv pip install 包名 --system
```

### Q3: 音频文件放哪里？
**建议**: 放到 `d:\wawa\clonevoice\voice_study\` 目录下，运行时直接写文件名即可。

## 快速测试命令

复制以下全部内容到CMD中执行:
```cmd
cd d:\wawa\clonevoice\voice_study
conda activate xiaozhi
python demo1_vosk_asr.py --help
echo "环境正常!"
```

## 文件位置速查

| 文件 | 路径 |
|------|------|
| Demo启动器 | `d:\wawa\clonevoice\voice_study\run_demo.bat` |
| 语音识别Demo | `d:\wawa\clonevoice\voice_study\demo1_vosk_asr.py` |
| 声纹识别Demo | `d:\wawa\clonevoice\voice_study\demo2_speaker_recognition.py` |
| 语音克隆Demo | `d:\wawa\clonevoice\voice_study\demo3_voice_cloning.py` |
| 完整报告 | `d:\wawa\clonevoice\INSTALL_COMPLETE.md` |

---
**需要帮助?** 直接运行 `run_demo.bat` 即可开始!
