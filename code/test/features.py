import os
import librosa
import numpy as np

def extract_features(file, sr_target=16000, n_mfcc=13):
    # 1. 加载音频
    y, sr = librosa.load(file, sr=sr_target)

    # 2. 提取 Mel 频谱
    S_mel = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=1024, hop_length=256, n_mels=128)
    S_mel_db = librosa.amplitude_to_db(S_mel, ref=np.max)

    # 3. 提取 MFCC
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)

    # 4. 差分特征
    delta = librosa.feature.delta(mfccs)
    delta2 = librosa.feature.delta(mfccs, order=2)

    # 5. 拼接 (MFCC + Δ + ΔΔ)，形状大约 (39, T)
    mfcc_feature = np.vstack([mfccs, delta, delta2])

    # 6. 压缩成固定长度向量（均值 + 方差池化）
    mfcc_mean = np.mean(mfcc_feature, axis=1)
    mfcc_std = np.std(mfcc_feature, axis=1)
    mfcc_vector = np.hstack([mfcc_mean, mfcc_std])  # (78,)

    return S_mel_db, mfcc_vector


# ---------------- 批量处理 ----------------
input_folder = r"C:\Users\20342\Desktop\alice\data\processed"
output_folder = r"C:\Users\20342\Desktop\alice\data\features"
os.makedirs(output_folder, exist_ok=True)

X = []   # 特征
y = []   # 标签
label_dict = {}  # 类别 -> 数字映射
label_counter = 0

# 假设目录结构: processed/word1/*.wav, processed/word2/*.wav
# ---------------- 批量处理 ----------------
for file in os.listdir(input_folder):
    if file.endswith(".wav"):
        input_path = os.path.join(input_folder, file)
        print("正在处理文件:", input_path)

        # 提取特征
        S_mel_db, mfcc_vector = extract_features(input_path)

        # 保存 Mel 和 MFCC
        base = os.path.splitext(file)[0]
        np.save(os.path.join(output_folder, base + "_mel.npy"), S_mel_db)
        np.save(os.path.join(output_folder, base + "_mfcc.npy"), mfcc_vector)

        # 这里假设文件名格式是 label-xxx.wav，比如 alice-1.wav
        label_name = base.split("-")[0]

        if label_name not in label_dict:
            label_dict[label_name] = label_counter
            label_counter += 1

        # 加入训练数据
        X.append(mfcc_vector)
        y.append(label_dict[label_name])

        print(f"✅ 已保存特征: {base}_mel.npy, {base}_mfcc.npy, 类别={label_name}")


# 转为 numpy 数组
X = np.array(X)
y = np.array(y)

# 保存整体数据集
np.save(os.path.join(output_folder, "X.npy"), X)
np.save(os.path.join(output_folder, "y.npy"), y)
np.save(os.path.join(output_folder, "labels.npy"), label_dict)

print("🎉 特征提取完成!")
print("X shape:", X.shape, "y shape:", y.shape)
print("类别映射:", label_dict)
