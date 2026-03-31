#!/usr/bin/env python
"""
VITS 推理脚本 - 使用训练好的最优模型生成音频
"""
import os
import sys
import argparse
import torch
from TTS.tts.models.vits import VITS
from TTS.utils.audio import AudioProcessor

# 模型路径
MODEL_DIR = "/root/autodl-tmp/zlynew/womenvoice/agpt54/vits_codebuddy_output/vits_codebuddy_voice-March-13-2026_09+29AM-1c93a8e"
MODEL_PATH = os.path.join(MODEL_DIR, "best_model_4343.pth")
CONFIG_PATH = os.path.join(MODEL_DIR, "config.json")
OUTPUT_DIR = os.path.join(MODEL_DIR, "inference_output")

def load_model(config_path, model_path):
    """加载 VITS 模型"""
    from TTS.utils.io import load_config
    
    # 加载配置
    config = load_config(config_path)
    
    # 创建模型
    model = VITS(
        num_chars=config.model_args["num_chars"],
        num_nodes=config.model_args.get("num_nodes", 1),
        num_phonemes=config.model_args.get("num_phonemes", 0),
        phoneme_language=config.model_args.get("phoneme_language", "en"),
        enable_eos_bos_chars=config.get("enable_eos_bos_chars", False),
        use_phonemes=config.get("use_phonemes", False),
        characters=config.get("characters", None),
        use_noise_augment=False,
        max_inference_len=config.model_args.get("max_inference_len", 2048),
        inference_noise_scale=config.model_args.get("inference_noise_scale", 0.667),
        length_scale=config.model_args.get("length_scale", 1.0),
        noise_scale_dp=config.model_args.get("noise_scale_dp", 1.0),
        inference_noise_scale_dp=config.model_args.get("inference_noise_scale_dp", 1.0),
        spec_segment_size=config.model_args.get("spec_segment_size", 32),
        out_channels=config.model_args["out_channels"],
        hidden_channels=config.model_args["hidden_channels"],
        hidden_channels_ffn_text_encoder=config.model_args.get("hidden_channels_ffn_text_encoder", 768),
        num_heads_text_encoder=config.model_args.get("num_heads_text_encoder", 2),
        num_layers_text_encoder=config.model_args.get("num_layers_text_encoder", 6),
        kernel_size_text_encoder=config.model_args.get("kernel_size_text_encoder", 3),
        dropout_p_text_encoder=config.model_args.get("dropout_p_text_encoder", 0.1),
        dropout_p_duration_predictor=config.model_args.get("dropout_p_duration_predictor", 0.5),
        kernel_size_posterior_encoder=config.model_args.get("kernel_size_posterior_encoder", 5),
        dilation_rate_posterior_encoder=config.model_args.get("dilation_rate_posterior_encoder", 1),
        num_layers_posterior_encoder=config.model_args.get("num_layers_posterior_encoder", 16),
        kernel_size_flow=config.model_args.get("kernel_size_flow", 5),
        dilation_rate_flow=config.model_args.get("dilation_rate_flow", 1),
        num_layers_flow=config.model_args.get("num_layers_flow", 4),
        resblock_type_decoder=config.model_args.get("resblock_type_decoder", "1"),
        resblock_kernel_sizes_decoder=config.model_args.get("resblock_kernel_sizes_decoder", [3, 7, 11]),
        resblock_dilation_sizes_decoder=config.model_args.get("resblock_dilation_sizes_decoder", [[1, 3, 5], [1, 3, 5], [1, 3, 5]]),
        upsample_rates_decoder=config.model_args.get("upsample_rates_decoder", [8, 8, 4, 2]),
        upsample_initial_channel_decoder=config.model_args.get("upsample_initial_channel_decoder", 512),
        upsample_kernel_sizes_decoder=config.model_args.get("upsample_kernel_sizes_decoder", [16, 16, 8, 4]),
        periods_multi_period_discriminator=config.model_args.get("periods_multi_period_discriminator", [2, 3, 5, 7, 11]),
        use_sdp=config.model_args.get("use_sdp", True),
        r=config.model_args.get("r", 1),
    )
    
    # 加载权重
    checkpoint = torch.load(model_path, map_location="cpu")
    model.load_state_dict(checkpoint["model"])
    model.eval()
    
    return model, config

def text_to_id(text, config):
    """将文本转换为模型输入 ID"""
    from TTS.tts.utils.text.characters import Graphemes
    
    characters = Graphemes(
        vocab_dict=None,
        pad=config.get("characters", {}).get("pad", "<PAD>"),
        eos=config.get("characters", {}).get("eos", None),
        bos=config.get("characters", {}).get("bos", None),
        blank=config.get("characters", {}).get("blank", None),
        characters=config.get("characters", {}).get("characters", ""),
        punctuations=config.get("characters", {}).get("punctuations", "!'(),-.:;? \t\n\r"),
        phonemes="",
        is_unique=True,
        is_sorted=True,
    )
    
    # 添加空白字符
    text = "▁" + text if config.get("add_blank", True) else text
    
    # 转义
    text = text.replace(" ", "▁")
    
    # 转换
    char_ids = characters.encode(text)
    return char_ids

def infer(model, text, config):
    """推理生成音频"""
    # 简单处理：直接使用模型
    # 注意：实际推理需要根据具体模型结构调整
    
    # 临时方案：使用训练好的字符集
    from TTS.tts.utils.text.characters import Graphemes
    
    characters = Graphemes(
        vocab_dict=None,
        pad=config.get("characters", {}).get("pad", "<PAD>"),
        eos=config.get("characters", {}).get("eos", None),
        bos=config.get("characters", {}).get("bos", None),
        blank=config.get("characters", {}).get("blank", None),
        characters=config.get("characters", {}).get("characters", ""),
        punctuations=config.get("characters", {}).get("punctuations", "!'(),-.:;? \t\n\r"),
        phonemes="",
        is_unique=True,
        is_sorted=True,
    )
    
    # 清理文本
    text = text.strip()
    text = " " + text.replace("\n", " ") + " "
    
    # 编码
    if config.get("add_blank", True):
        text = "▁" + text.replace(" ", "▁")
    
    char_ids = characters.encode(text)
    
    # 转为 tensor
    char_ids = torch.tensor([char_ids], dtype=torch.long)
    
    # 推理
    with torch.no_grad():
        wav, _, _ = model.inference(
            char_ids,
            {"duration": None, "pitch": None, "energy": None}
        )
    
    return wav.squeeze().cpu().numpy()

def save_audio(wav, output_path, sample_rate=48000):
    """保存音频"""
    import scipy.io.wavfile as wavfile
    wav_int = (wav * 32767).astype(int)
    wavfile.write(output_path, sample_rate, wav_int)

def main():
    parser = argparse.ArgumentParser(description='VITS Inference')
    parser.add_argument('--text', type=str, default='你好世界', help='Text to synthesize')
    parser.add_argument('--model', type=str, default=MODEL_PATH, help='Model checkpoint path')
    parser.add_argument('--config', type=str, default=CONFIG_PATH, help='Model config path')
    parser.add_argument('--output', type=str, default=None, help='Output wav path')
    args = parser.parse_args()
    
    print(f"📦 加载模型: {args.model}")
    model, config = load_model(args.config, args.model)
    print("✅ 模型加载成功")
    
    # 测试文本
    test_texts = [
        "你好",
        "啊",
        "嗯",
        "舒服",
        "老公",
        "操我",
    ]
    
    if args.text:
        test_texts = [args.text]
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"\n🎤 开始推理...")
    for i, text in enumerate(test_texts):
        try:
            print(f"   生成: {text}")
            wav = infer(model, text, config)
            
            # 保存
            if args.output:
                output_path = args.output
            else:
                output_path = os.path.join(OUTPUT_DIR, f"output_{i:02d}_{text}.wav")
            
            save_audio(wav, output_path, config.audio["sample_rate"])
            print(f"   ✅ 已保存: {output_path}")
        except Exception as e:
            print(f"   ❌ 生成失败: {text}, 错误: {e}")
    
    print(f"\n🎉 推理完成!")

if __name__ == "__main__":
    main()
