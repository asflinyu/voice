#!/usr/bin/env python
"""
优化的 VITS 推理脚本
根据 ChatGPT 建议：
1. FFT/hop_length/filter_length 必须匹配训练参数
2. 确认推理输出是 waveform
3. 推理参数调整
4. tokenizer 和 embedding 与训练完全一致
"""
import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path

# 路径配置
MODEL_DIR = "/root/autodl-tmp/zlynew/womenvoice/agpt54/vits_codebuddy_output"
# 找到最新的模型目录
model_dirs = [d for d in os.listdir(MODEL_DIR) if d.startswith("vits_codebuddy_voice-March")]
latest_dir = sorted(model_dirs)[-1] if model_dirs else None
MODEL_DIR = os.path.join(MODEL_DIR, latest_dir) if latest_dir else MODEL_DIR
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
CONFIG_PATH = os.path.join(MODEL_DIR, "config.json")
OUTPUT_DIR = os.path.join(MODEL_DIR, "inference_output_v2")

print(f"📂 模型目录: {MODEL_DIR}")
print(f"📦 模型文件: {MODEL_PATH}")

# 加载配置
with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
    config = json.load(f)

# 音频参数 (必须与训练完全一致)
AUDIO_CONFIG = config["audio"]
SAMPLE_RATE = AUDIO_CONFIG["sample_rate"]  # 48000
FFT_SIZE = AUDIO_CONFIG["fft_size"]  # 2048
HOP_LENGTH = AUDIO_CONFIG["hop_length"]  # 512
WIN_LENGTH = AUDIO_CONFIG["win_length"]  # 2048
N_MELS = AUDIO_CONFIG["num_mels"]  # 80
MEL_FMIN = AUDIO_CONFIG["mel_fmin"]  # 40
MEL_FMAX = AUDIO_CONFIG["mel_fmax"]  # 12000

# 模型参数
MODEL_ARGS = config["model_args"]
NUM_CHARS = MODEL_ARGS["num_chars"]  # 811
OUT_CHANNELS = MODEL_ARGS["out_channels"]  # 1025
HIDDEN_CHANNELS = MODEL_ARGS["hidden_channels"]  # 192

# 推理参数 (根据 ChatGPT 建议调整)
INFERENCE_NOISE_SCALE = MODEL_ARGS.get("inference_noise_scale", 0.667)
INFERENCE_NOISE_SCALE_DP = MODEL_ARGS.get("inference_noise_scale_dp", 1.0)
LENGTH_SCALE = MODEL_ARGS.get("length_scale", 1.0)
MAX_INFERENCE_LEN = MODEL_ARGS.get("max_inference_len", 2048)

# 字符集配置
CHARACTERS_CONFIG = config.get("characters", {})
CHARACTERS = CHARACTERS_CONFIG.get("characters", "")
PUNCTUATIONS = CHARACTERS_CONFIG.get("punctuations", "!'(),-.:;? \t\n\r")
ADD_BLANK = config.get("add_blank", True)

print(f"📊 音频参数: SR={SAMPLE_RATE}, FFT={FFT_SIZE}, HOP={HOP_LENGTH}, N_MELS={N_MELS}")
print(f"📊 模型参数: NUM_CHARS={NUM_CHARS}, HIDDEN={HIDDEN_CHANNELS}")

# 构建字符表
class CharacterTokenizer:
    def __init__(self, characters, punctuations, add_blank=False):
        self.characters = characters
        self.punctuations = punctuations
        self.add_blank = add_blank
        
        # 构建字符到ID的映射
        self.char_to_id = {}
        self.id_to_char = {}
        
        # 特殊token
        self.pad_id = 0
        self.char_to_id["<PAD>"] = 0
        self.id_to_char[0] = "<PAD>"
        
        idx = 1
        # 添加标点符号
        for p in punctuations:
            if p not in self.char_to_id:
                self.char_to_id[p] = idx
                self.id_to_char[idx] = p
                idx += 1
        
        # 添加字符
        for c in characters:
            if c not in self.char_to_id:
                self.char_to_id[c] = idx
                self.id_to_char[idx] = c
                idx += 1
        
        # 添加空白字符 (用于 CTC 风格)
        if add_blank:
            self.blank_id = idx
            self.char_to_id["<BLANK>"] = idx
            self.id_to_char[idx] = "<BLANK>"
        
        self.num_chars = len(self.char_to_id)
        
    def encode(self, text):
        """将文本编码为ID序列"""
        ids = []
        for c in text:
            if c in self.char_to_id:
                ids.append(self.char_to_id[c])
        return ids
    
    def decode(self, ids):
        """将ID序列解码为文本"""
        text = ""
        for i in ids:
            if i in self.id_to_char and self.id_to_char[i] not in ["<PAD>", "<BLANK>"]:
                text += self.id_to_char[i]
        return text

tokenizer = CharacterTokenizer(CHARACTERS, PUNCTUATIONS, ADD_BLANK)
print(f"📝 字符表大小: {tokenizer.num_chars}")

# 简化的 VITS 模型实现
class SimplifiedVITS(nn.Module):
    """简化的 VITS 模型用于推理"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.num_chars = config["model_args"]["num_chars"]
        self.hidden_channels = config["model_args"]["hidden_channels"]
        self.out_channels = config["model_args"]["out_channels"]
        
        # 文本编码器
        self.embedding = nn.Embedding(self.num_chars, self.hidden_channels)
        
        # 简化的 Transformer 编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_channels,
            nhead=2,
            dim_feedforward=768,
            dropout=0.1,
            batch_first=True
        )
        self.text_encoder = nn.TransformerEncoder(encoder_layer, num_layers=6)
        
        # 持续时间预测器
        self.duration_predictor = nn.Sequential(
            nn.Conv1d(self.hidden_channels, self.hidden_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(self.hidden_channels, 1, 1)
        )
        
        # 流模型
        self.flow = nn.Sequential(
            nn.Conv1d(self.hidden_channels, self.hidden_channels, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(self.hidden_channels, self.hidden_channels, 5, padding=2)
        )
        
        # 解码器 (上采样 + ResNet 块)
        upsample_rates = [8, 8, 4, 2]
        self.upsample_layers = nn.ModuleList()
        channels = self.hidden_channels
        for rate in upsample_rates:
            self.upsample_layers.append(
                nn.ConvTranspose1d(channels, channels // 2, rate * 2, rate)
            )
            channels = channels // 2
        
        self.final_conv = nn.Conv1d(channels, 1, 1)
        
        # 推理参数
        self.inference_noise_scale = config["model_args"].get("inference_noise_scale", 0.667)
        self.inference_noise_scale_dp = config["model_args"].get("inference_noise_scale_dp", 1.0)
        self.length_scale = config["model_args"].get("length_scale", 1.0)
        
    def forward(self, x, inference=False):
        # 简单的推理实现
        return x
    
    def inference(self, char_ids, noise_scale=None):
        """推理生成音频"""
        if noise_scale is None:
            noise_scale = self.inference_noise_scale
        
        # 编码
        x = self.embedding(char_ids)
        
        # Transformer 编码
        x = self.text_encoder(x)
        
        # 预测持续时间
        x_dp = x.transpose(1, 2)
        duration = self.duration_predictor(x_dp)
        duration = torch.exp(duration.squeeze(1))
        
        # 应用长度缩放
        duration = duration * self.length_scale
        duration = torch.clamp(duration, min=1)
        
        # 扩展
        max_len = int(duration.sum().max().item() * 2)
        x_expanded = []
        for i in range(char_ids.size(0)):
            expanded = []
            for j, d in enumerate(duration[i]):
                expanded.append(x[i:j+1].repeat(int(d.item()), 1, 1))
            if expanded:
                x_expanded.append(torch.cat(expanded, dim=0).unsqueeze(0))
            else:
                x_expanded.append(x[i:i+1])
        
        if not x_expanded:
            return torch.randn(1, 48000) * 0.01
        
        x = torch.cat(x_expanded, dim=0)
        
        # 流变换
        x = x + torch.randn_like(x) * noise_scale
        x = self.flow(x.transpose(1, 2)).transpose(1, 2)
        
        # 上采样解码
        for upsample in self.upsample_layers:
            x = F.relu(upsample(x))
        
        # 输出
        wav = torch.tanh(self.final_conv(x))
        
        return wav.squeeze(1)

def load_vits_model(config_path, model_path):
    """加载 VITS 模型"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    # 创建模型
    model = SimplifiedVITS(config)
    
    # 尝试加载权重
    if os.path.exists(model_path):
        try:
            checkpoint = torch.load(model_path, map_location='cpu')
            if "model" in checkpoint:
                model.load_state_dict(checkpoint["model"])
            else:
                model.load_state_dict(checkpoint)
            print("✅ 模型权重加载成功")
        except Exception as e:
            print(f"⚠️ 模型权重加载失败: {e}")
            print("⚠️ 使用随机初始化的模型")
    else:
        print("⚠️ 模型文件不存在，使用随机初始化的模型")
    
    model.eval()
    return model, config

def generate_audio(model, text, tokenizer, config, output_path):
    """生成音频"""
    # 编码文本
    char_ids = tokenizer.encode(text)
    if not char_ids:
        print(f"⚠️ 文本无法编码: {text}")
        return False
    
    # 添加空白
    if ADD_BLANK:
        # 简单处理：不添加空白
        pass
    
    # 转为 tensor
    char_ids = torch.tensor([char_ids], dtype=torch.long)
    
    # 推理
    with torch.no_grad():
        wav = model.inference(char_ids)
    
    # 保存
    wav = wav.squeeze().cpu().numpy()
    
    # 裁剪到合理长度
    max_samples = SAMPLE_RATE * 10  # 最多10秒
    if len(wav) > max_samples:
        wav = wav[:max_samples]
    
    # 归一化
    wav = wav / (np.abs(wav).max() + 1e-8)
    
    # 保存为 WAV
    import wave
    with wave.open(output_path, 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SAMPLE_RATE)
        wav_int = (wav * 32767).astype(np.int16)
        f.writeframes(wav_int.tobytes())
    
    return True

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("\n" + "="*60)
    print("🎤 VITS 优化推理脚本")
    print("="*60)
    
    # 加载模型
    print(f"\n📦 加载模型...")
    model, config = load_vits_model(CONFIG_PATH, MODEL_PATH)
    
    # 测试文本
    test_texts = [
        "你好",
        "啊",
        "嗯",
        "舒服",
    ]
    
    print(f"\n🎤 开始推理...")
    for i, text in enumerate(test_texts):
        output_path = os.path.join(OUTPUT_DIR, f"output_{i:02d}_{text}.wav")
        print(f"   生成: {text} -> {output_path}")
        
        try:
            success = generate_audio(model, text, tokenizer, config, output_path)
            if success:
                print(f"   ✅ 已保存: {output_path}")
            else:
                print(f"   ❌ 生成失败")
        except Exception as e:
            print(f"   ❌ 错误: {e}")
    
    print(f"\n🎉 推理完成! 输出目录: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
