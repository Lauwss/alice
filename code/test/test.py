import os
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False   # 解决负号显示问题

# 1. 获取所有 wav 文件
folder = r"C:\Users\20342\Desktop\alice\data\processed"
files = [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".wav")]

if not files:
    print("没有找到任何 .wav 文件")
    exit()

# 2. 设置画布 (每个文件 5 行子图: 波形 / 频谱 / 声谱图 / Mel谱 / MFCC)
n_files = len(files)
fig, axes = plt.subplots(n_files, 5, figsize=(18, 5*n_files))

if n_files == 1:
    axes = [axes]  # 保证索引一致

# 3. 遍历文件
for idx, file in enumerate(files):
    y, sr = librosa.load(file, sr=None)

    # (1) 时域波形
    librosa.display.waveshow(y, sr=sr, ax=axes[idx][0])
    axes[idx][0].set_title(f"时域波形 - {os.path.basename(file)}")
    axes[idx][0].set_xlabel("时间 (s)")
    axes[idx][0].set_ylabel("幅值")

    # (2) 频谱
    fft_result = np.fft.fft(y)
    freqs = np.fft.fftfreq(len(fft_result), 1/sr)
    magnitude = np.abs(fft_result)
    axes[idx][1].plot(freqs[:len(freqs)//2], magnitude[:len(magnitude)//2])
    axes[idx][1].set_title("频谱")
    axes[idx][1].set_xlabel("频率 (Hz)")
    axes[idx][1].set_ylabel("幅度")

    # (3) 声谱图 (STFT)
    D = librosa.stft(y, n_fft=1024, hop_length=256, win_length=1024)
    S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
    img1 = librosa.display.specshow(S_db, sr=sr, hop_length=256, x_axis="time", y_axis="hz", ax=axes[idx][2])
    axes[idx][2].set_title("声谱图 (STFT)")
    fig.colorbar(img1, ax=axes[idx][2], format="%+2.0f dB")

    # (4) Mel 频谱
    S_mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=256, n_mels=128)
    S_mel_db = librosa.amplitude_to_db(S_mel, ref=np.max)
    img2 = librosa.display.specshow(S_mel_db, sr=sr, hop_length=256, x_axis="time", y_axis="mel", ax=axes[idx][3])
    axes[idx][3].set_title("Mel 频谱")
    fig.colorbar(img2, ax=axes[idx][3], format="%+2.0f dB")

    # (5) MFCC (Mel 频率倒谱系数)
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)  # 常用取前13维
    img3 = librosa.display.specshow(mfccs, sr=sr, hop_length=256, x_axis="time", ax=axes[idx][4])
    axes[idx][4].set_title("MFCC (13维)")
    fig.colorbar(img3, ax=axes[idx][4])


plt.tight_layout()
plt.show()
