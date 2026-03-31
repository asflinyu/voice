#!/usr/bin/env python3
"""
CosyVoice 阿里语音克隆 Web 界面
"""

import os
import sys
import gradio as gr
import torch
import time
import numpy as np

# 获取脚本所在目录
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Linux 环境不需要设置 Windows ffmpeg 路径

print("[CosyVoice] Starting server...")
print(f"[CosyVoice] Python: {sys.executable}")
print(f"[CosyVoice] CUDA: {torch.cuda.is_available()}")

class CosyVoiceCloner:
    def __init__(self):
        self.model = None
        self.model_type = None
        self.cached_voices = {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
    def load_model(self):
        """预加载模型"""
        if self.model is None:
            try:
                # 先尝试 F5-TTS
                try:
                    from f5_tts.api import F5TTS
                    self.model = F5TTS(device=self.device)
                    self.model_type = "f5_tts"
                    print("[CosyVoice] Using F5-TTS model")
                    return True
                except ImportError:
                    pass
                
                # 再尝试 CosyVoice
                try:
                    cosyvoice_path = os.path.join(SCRIPT_DIR, 'CosyVoice')
                    if os.path.exists(cosyvoice_path):
                        sys.path.insert(0, cosyvoice_path)
                    from cosyvoice.cli.cosyvoice import CosyVoice
                    self.model = CosyVoice('pretrained', load_jit=True)
                    self.model_type = "cosyvoice"
                    print("[CosyVoice] Model loaded successfully")
                    return True
                except ImportError as e:
                    print(f"[CosyVoice] CosyVoice not found: {e}")
                    print("[CosyVoice] Using mock mode (model not installed)")
                    self.model = "mock"
                    self.model_type = "mock"
                    return True
            except Exception as e:
                print(f"[CosyVoice] Error: {e}")
                return False
        return True
    
    def preload_voice(self, voice_id, audio_path):
        """预处理音色"""
        if not self.load_model():
            return "[Error] Failed to load model"
            
        try:
            self.cached_voices[voice_id] = {
                'audio': audio_path,
                'processed': True
            }
            return f"[OK] Voice '{voice_id}' cached. Ready for synthesis."
        except Exception as e:
            return f"[Error] {e}"
    
    def synthesize(self, voice_id, text):
        """快速合成"""
        start = time.time()
        
        if voice_id not in self.cached_voices:
            return None, "Error: Please upload and cache voice first (Step 1)"
        
        try:
            ref_audio = self.cached_voices[voice_id]['audio']
            
            # Mock 模式
            if self.model == "mock":
                elapsed = time.time() - start
                import numpy as np
                sample_rate = 22050
                duration = 2
                t = np.linspace(0, duration, int(sample_rate * duration))
                audio = 0.3 * np.sin(2 * np.pi * 440 * t)
                output_path = os.path.join(OUTPUT_DIR, f"output_cosy_{int(time.time())}.wav")
                import soundfile as sf
                sf.write(output_path, audio, sample_rate)
                return output_path, f"[MOCK MODE] Generated in {elapsed:.2f}s\nInstall F5-TTS or CosyVoice model"
            
            # F5-TTS 推理
            if self.model_type == "f5_tts":
                output_path = os.path.join(OUTPUT_DIR, f"output_cosy_{int(time.time())}.wav")
                self.model.infer(
                    ref_file=ref_audio,
                    ref_text="",  # F5-TTS 会自动转录
                    gen_text=text,
                    file_wave=output_path
                )
                elapsed = time.time() - start
                return output_path, f"[F5-TTS] Generated in {elapsed:.2f}s"
            
            # CosyVoice 推理
            if self.model_type == "cosyvoice":
                output = self.model.inference_zero_shot(
                    tts_text=text,
                    prompt_text="",
                    prompt_wav=ref_audio
                )
                elapsed = time.time() - start
                output_path = os.path.join(OUTPUT_DIR, f"output_cosy_{int(time.time())}.wav")
                import torchaudio
                for item in output:
                    torchaudio.save(output_path, item['tts_speech'], 22050)
                return output_path, f"[CosyVoice] Generated in {elapsed:.2f}s"
            
            return None, "Error: Unknown model type"
            
        except Exception as e:
            return None, f"Error: {e}"

# 初始化
cloner = CosyVoiceCloner()

# Gradio 界面
with gr.Blocks(title="CosyVoice Alibaba Voice Cloning") as demo:
    gr.Markdown("""
    # 🎙️ CosyVoice 阿里语音克隆
    
    **速度**: <1秒 | **特点**: 音色复刻 | **支持**: 跨语言
    """)
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Step 1: Upload Voice (One-time)")
            
            voice_id = gr.Textbox(label="Voice ID", value="voice_1", placeholder="Enter voice name")
            ref_audio = gr.Audio(label="Reference Audio (3-10s)", type="filepath")
            
            cache_btn = gr.Button("💾 Cache Voice", variant="primary")
            cache_status = gr.Textbox(label="Status", interactive=False)
            
        with gr.Column():
            gr.Markdown("### Step 2: Synthesize (<1s)")
            
            input_text = gr.Textbox(label="Text to Speak", lines=3, placeholder="Enter text here...")
            synth_btn = gr.Button("🔊 Generate (Fast!)", variant="primary")
            
            output_audio = gr.Audio(label="Generated Voice")
            output_info = gr.Textbox(label="Info", interactive=False)
    
    # 事件绑定
    cache_btn.click(
        fn=lambda vid, aud: cloner.preload_voice(vid, aud),
        inputs=[voice_id, ref_audio],
        outputs=cache_status
    )
    
    synth_btn.click(
        fn=lambda vid, txt: cloner.synthesize(vid, txt),
        inputs=[voice_id, input_text],
        outputs=[output_audio, output_info]
    )
    
    gr.Markdown("""
    ### 💡 Features
    - Cross-lingual: Clone Chinese voice to speak English
    - Zero-shot: No training needed
    - Streaming: First packet in 300ms
    """)

if __name__ == "__main__":
    # 预加载模型
    print("[Startup] Loading CosyVoice model...")
    cloner.load_model()
    
    demo.launch(
        server_name="0.0.0.0",
        server_port=7866,
        share=False,
        quiet=False,
        show_error=True
    )
