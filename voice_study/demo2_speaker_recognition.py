#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Demo 2: 声纹识别（基于ECAPA-TDNN）
功能：提取声纹特征，计算相似度，识别说话人
"""

import os
import sys
import torch
import torchaudio
import numpy as np
from pathlib import Path

# 设置路径
ECAPA_PATH = Path(__file__).parent / "voice_study" / "ECAPA-TDNN"
sys.path.insert(0, str(ECAPA_PATH))


def load_ecapa_model():
    """加载ECAPA-TDNN模型"""
    try:
        # 尝试导入模型
        from model import ECAPA_TDNN
        
        # 创建模型实例
        model = ECAPA_TDNN(1024)  # 嵌入维度1024
        
        # 加载预训练权重（如果有）
        checkpoint_path = Path(__file__).parent / "model" / "ecapa_tdnn.pth"
        if checkpoint_path.exists():
            model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
            print(f"已加载模型: {checkpoint_path}")
        else:
            print("警告: 未找到预训练模型，使用随机初始化")
            print(f"请下载预训练模型放到: {checkpoint_path}")
        
        model.eval()
        return model
    except ImportError as e:
        print(f"导入错误: {e}")
        print("请确保ECAPA-TDNN仓库已克隆到 voice_study/ECAPA-TDNN")
        return None


def extract_embedding(model, audio_path):
    """提取音频的声纹嵌入向量"""
    if not Path(audio_path).exists():
        print(f"文件不存在: {audio_path}")
        return None
    
    # 加载音频
    waveform, sample_rate = torchaudio.load(audio_path)
    
    # 重采样到16kHz（ECAPA-TDNN标准输入）
    if sample_rate != 16000:
        resampler = torchaudio.transforms.Resample(sample_rate, 16000)
        waveform = resampler(waveform)
    
    # 转换为单声道
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    
    # 提取特征（FBank）
    fbank = torchaudio.compliance.kaldi.fbank(
        waveform,
        htk_compat=True,
        sample_frequency=16000,
        use_energy=False,
        window_type='hanning',
        num_mel_bins=80,
        dither=0.0,
        frame_shift=10
    )
    
    # 归一化
    fbank = (fbank - fbank.mean()) / (fbank.std() + 1e-5)
    
    # 增加batch维度
    fbank = fbank.unsqueeze(0)
    
    # 提取嵌入
    with torch.no_grad():
        embedding = model(fbank)
    
    return embedding.squeeze().numpy()


def cosine_similarity(embedding1, embedding2):
    """计算余弦相似度"""
    return np.dot(embedding1, embedding2) / (
        np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
    )


def compare_speakers(model, audio1, audio2):
    """比较两个音频是否为同一人"""
    print(f"\n提取声纹1: {audio1}")
    emb1 = extract_embedding(model, audio1)
    
    print(f"提取声纹2: {audio2}")
    emb2 = extract_embedding(model, audio2)
    
    if emb1 is None or emb2 is None:
        return
    
    # 计算相似度
    similarity = cosine_similarity(emb1, emb2)
    
    print("\n" + "=" * 50)
    print(f"声纹相似度: {similarity:.4f}")
    print("-" * 50)
    
    # 判断
    if similarity > 0.7:
        print("判断: 同一说话人 (高置信度)")
    elif similarity > 0.5:
        print("判断: 可能是同一说话人 (中置信度)")
    else:
        print("判断: 不同说话人")
    print("=" * 50)


def enroll_speaker(model, audio_dir):
    """注册说话人"""
    print(f"\n注册说话人，音频目录: {audio_dir}")
    
    audio_dir = Path(audio_dir)
    if not audio_dir.exists():
        print(f"目录不存在: {audio_dir}")
        return
    
    embeddings = []
    for wav_file in audio_dir.glob("*.wav"):
        print(f"  处理: {wav_file.name}")
        emb = extract_embedding(model, str(wav_file))
        if emb is not None:
            embeddings.append(emb)
    
    if not embeddings:
        print("没有找到有效的音频文件")
        return
    
    # 计算平均声纹
    avg_embedding = np.mean(embeddings, axis=0)
    
    # 保存声纹
    output_path = audio_dir / "speaker_embedding.npy"
    np.save(output_path, avg_embedding)
    print(f"声纹已保存: {output_path}")
    
    return avg_embedding


def verify_speaker(model, test_audio, speaker_embedding_path):
    """验证说话人"""
    if not Path(speaker_embedding_path).exists():
        print(f"声纹文件不存在: {speaker_embedding_path}")
        return
    
    # 加载注册声纹
    enrolled_emb = np.load(speaker_embedding_path)
    
    # 提取测试音频声纹
    test_emb = extract_embedding(model, test_audio)
    if test_emb is None:
        return
    
    # 计算相似度
    similarity = cosine_similarity(enrolled_emb, test_emb)
    
    print(f"\n验证结果:")
    print(f"  相似度: {similarity:.4f}")
    
    threshold = 0.6
    if similarity > threshold:
        print(f"  结果: 验证通过 (>{threshold})")
    else:
        print(f"  结果: 验证失败 (<{threshold})")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='声纹识别Demo (ECAPA-TDNN)')
    parser.add_argument('--compare', '-c', nargs=2, metavar=('AUDIO1', 'AUDIO2'),
                        help='比较两个音频文件')
    parser.add_argument('--enroll', '-e', metavar='DIR',
                        help='注册说话人（音频目录）')
    parser.add_argument('--verify', '-v', nargs=2, metavar=('TEST_AUDIO', 'EMBEDDING'),
                        help='验证说话人')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("声纹识别 Demo (ECAPA-TDNN)")
    print("=" * 60)
    
    # 加载模型
    model = load_ecapa_model()
    if model is None:
        return
    
    if args.compare:
        compare_speakers(model, args.compare[0], args.compare[1])
    elif args.enroll:
        enroll_speaker(model, args.enroll)
    elif args.verify:
        verify_speaker(model, args.verify[0], args.verify[1])
    else:
        print("\n用法:")
        print(f"  python {sys.argv[0]} --compare audio1.wav audio2.wav  # 比较两个音频")
        print(f"  python {sys.argv[0]} --enroll ./speaker_audio/        # 注册说话人")
        print(f"  python {sys.argv[0]} --verify test.wav embedding.npy  # 验证说话人")
        print("\n依赖:")
        print("  uv pip install torch==2.1.0 torchaudio==2.1.0")
        print("  uv pip install numpy scikit-learn")


if __name__ == "__main__":
    main()
