#!/usr/bin/env python3
"""
VITS 推理脚本 - 修正版
使用conda_tts环境
"""
import os
import re
from pathlib import Path

# 强制使用CPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TRAINER_TELEMETRY"] = "0"

import torch
from TTS.config import load_config
from TTS.tts.models.vits import Vits
from TTS.tts.utils.text.tokenizer import TTSTokenizer
from TTS.utils.audio import AudioProcessor
from TTS.utils.audio.numpy_transforms import save_wav
import numpy as np

# 配置路径
MODEL_DIR = Path("/root/autodl-tmp/zlynew/womenvoice/agpt54/vits_codebuddy_output/vits_codebuddy_voice-March-13-2026_09+29AM-1c93a8e")
CONFIG_PATH = MODEL_DIR / "config.json"
CHECKPOINT_PATH = MODEL_DIR / "best_model.pth"
OUTPUT_DIR = MODEL_DIR / "inference_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 测试文本 - 根据训练数据中的字符
TEXTS = [
    "你好",
    "今天天气真好",
    "嗯",
    "啊",
    "舒服",
    "嗯嗯",
    "啊,好爽",
    "不要停",
    "你好啊",
]


def main():
    print("=" * 60)
    print("VITS 语音合成推理")
    print("=" * 60)
    print(f"模型: {CHECKPOINT_PATH.name}")
    print(f"输出: {OUTPUT_DIR}")
    print("-" * 60)
    
    # 加载配置
    config = load_config(str(CONFIG_PATH))
    
    # 检查checkpoint中的字符数
    print("检查模型字符数...")
    ckpt = torch.load(str(CHECKPOINT_PATH), map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
    if isinstance(state_dict, dict) and any(k.startswith("_orig_mod.") for k in state_dict.keys()):
        state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    
    ckpt_num_chars = state_dict["text_encoder.emb.weight"].shape[0]
    print(f"Checkpoint 字符数: {ckpt_num_chars}")
    
    # 修改config中的字符数
    config.model_args.num_chars = ckpt_num_chars
    
    # 加载模型
    print("加载模型...")
    ap = AudioProcessor.init_from_config(config)
    tokenizer, config = TTSTokenizer.init_from_config(config)
    
    # 确保字符数匹配
    n_chars = tokenizer.characters.num_chars
    required_num_chars = n_chars + 1 if tokenizer.add_blank else n_chars
    config.model_args.num_chars = required_num_chars
    
    _saved_characters = getattr(config, "characters", None)
    if _saved_characters is not None and required_num_chars != n_chars:
        config.characters = None
    
    model = Vits(config, ap, tokenizer, speaker_manager=None)
    
    if _saved_characters is not None:
        config.characters = _saved_characters
    
    # 加载权重
    if model.args.num_chars < ckpt_num_chars:
        emb = model.text_encoder.emb
        new_emb = torch.nn.Embedding(ckpt_num_chars, emb.embedding_dim, padding_idx=getattr(emb, "padding_idx", None))
        with torch.no_grad():
            new_emb.weight[:model.args.num_chars].copy_(emb.weight)
        model.text_encoder.emb = new_emb
        model.args.num_chars = ckpt_num_chars
    
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    
    # 设置推理参数 - 根据训练日志中的配置
    model.inference_noise_scale = 0.335  # 训练日志中的值
    model.length_scale = 1.0
    model.noise_scale_dp = 1.0
    
    print("模型加载完成!\n")
    
    # 生成音频
    for idx, text in enumerate(TEXTS, 1):
        text_short = text[:8].replace("，", "").replace("。", "").replace("？", "").replace(",", "")
        output_file = OUTPUT_DIR / f"output_{idx:02d}_{text_short}.wav"
        
        print(f"[{idx}/{len(TEXTS)}] 生成: {text}")
        
        try:
            # 使用tokenizer将文本转为IDs
            text_ids = tokenizer.text_to_ids(text)
            input_tensor = torch.tensor([text_ids]).long()
            
            # 推理 - 传入aux_input
            with torch.no_grad():
                outputs = model.inference(input_tensor, aux_input={})
            
            # model_outputs应该是波形 [B, 1, T]
            if isinstance(outputs, dict):
                model_outputs = outputs.get('model_outputs')
            else:
                model_outputs = outputs
            
            if model_outputs is None:
                print("  ❌ 无法获取音频数据")
                continue
            
            print(f"  DEBUG: model_outputs shape = {model_outputs.shape}")
            
            # 转换为numpy
            wav_np = model_outputs.squeeze().cpu().numpy()
            
            # 后处理
            wav_np = np.clip(wav_np, -1.0, 1.0)
            peak = np.abs(wav_np).max()
            if peak > 1e-6:
                wav_np = wav_np * (0.9 / peak)
            
            # 保存
            save_wav(wav=wav_np, path=str(output_file), sample_rate=config.audio.sample_rate)
            size_kb = output_file.stat().st_size / 1024
            print(f"  ✅ -> {output_file.name} ({size_kb:.1f} KB)\n")
            
        except Exception as e:
            import traceback
            print(f"  ❌ 失败: {e}")
            traceback.print_exc()
            print()
    
    print("=" * 60)
    print(f"完成! 音频保存至: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
