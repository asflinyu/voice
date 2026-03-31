import whisperx
import torch
import os

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'Device: {device}')

audio_file = r'D:\wawa\clonevoice\dataset\downloads\shangzong.m4a'
print(f'Audio file exists: {os.path.exists(audio_file)}')

# Step 1: load model
print('Loading whisper model...')
compute = 'float16' if device == 'cuda' else 'int8'
model = whisperx.load_model('large-v2', device, compute_type=compute)
print('Model loaded')

# Step 2: transcribe
print('Transcribing...')
result = model.transcribe(audio_file, batch_size=4)
segs = result['segments']
print(f'Transcribed {len(segs)} segments')
print('SUCCESS')
