import os
import librosa
import numpy as np
import soundfile as sf

def extract_active_segment(y, sr, target_duration=1.2, threshold=0.01):
    """
    提取有声音的片段，并通过时间拉伸保证长度为 target_duration 秒。
    y: 音频数组
    sr: 采样率
    target_duration: 目标时长（秒）
    threshold: 短时能量阈值
    """
    # 计算短时能量
    frame_length = int(0.025 * sr)  # 25ms
    hop_length = int(0.010 * sr)    # 10ms
    energy = np.array([np.sum(np.abs(y[i:i+frame_length]**2)) for i in range(0, len(y), hop_length)])
    
    frames = np.where(energy > threshold)[0]
    if len(frames) == 0:
        # 没有检测到语音
        return np.zeros(int(target_duration * sr))
    
    # 提取有声音区间
    start = frames[0] * hop_length
    end = frames[-1] * hop_length
    segment = y[start:end]

    # 时间拉伸，使长度接近目标时长
    current_duration = len(segment) / sr
    if current_duration > 0:  # 避免除零
        stretch_rate = current_duration / target_duration
        segment = librosa.effects.time_stretch(segment, rate=stretch_rate)
    
    # 补零或截取精确长度
    target_len = int(target_duration * sr)
    if len(segment) > target_len:
        segment = segment[:target_len]
    else:
        segment = np.pad(segment, (0, target_len - len(segment)), mode='constant')
    
    return segment

# ------------------ 批量处理 ------------------
input_folder = r"C:\Users\20342\Desktop\alice\data\toma"
output_folder = r"C:\Users\20342\Desktop\alice\processed"
os.makedirs(output_folder, exist_ok=True)

for file in os.listdir(input_folder):
    if file.endswith((".m4a", ".qta", ".silk")):
        input_path = os.path.join(input_folder, file)
        
        # 读取音频，保留原始采样率
        y, sr = librosa.load(input_path, sr=None)
        if sr is None:
            print(f"⚠️ 读取失败: {file}")
            continue
        
        # 提取有声音片段并固定时长
        segment = extract_active_segment(y, sr, target_duration=1.2)
        
        # 保存音频，使用原始采样率
        output_path = os.path.join(output_folder, os.path.splitext(file)[0] + "_segment.wav")
        sf.write(output_path, segment, sr)
        print(f"✅ 已保存: {output_path}")
