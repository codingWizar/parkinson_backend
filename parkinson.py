"""
speech_parkinson_detection.py
----------------------------------
Comprehensive ML + DL pipeline for Parkinson’s Disease detection using speech features.

Before running:
    pip install librosa soundfile pandas scipy scikit-learn matplotlib tqdm torch torchvision transformers keras tensorflow pywavelets nolds kymatio joblib praat-parselmouth==0.4.3
"""

import os
import numpy as np
import pandas as pd
import librosa
import torch
import pywt
import nolds
import joblib
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
from transformers import Wav2Vec2Processor, Wav2Vec2Model
from kymatio import Scattering1D
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Conv1D, Flatten, Dropout, LSTM, MaxPooling1D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import parselmouth
from parselmouth.praat import call as praat_call
from collections import Counter


# ============================================
# DEVICE & WAV2VEC2 LOADING
# ============================================
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Running on:", DEVICE)
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base-960h")
wav2vec_model = Wav2Vec2Model.from_pretrained("facebook/wav2vec2-base-960h").to(DEVICE)


# ============================================
# FEATURE EXTRACTION FUNCTIONS
# ============================================
def load_trim(path, sr=16000):
    y, s = librosa.load(path, sr=sr)
    y, _ = librosa.effects.trim(y, top_db=30)
    return y, s


def classical_feats(path):
    try:
        snd = parselmouth.Sound(path)
        pp = praat_call(snd, "To PointProcess (periodic, cc)", 75, 500)
        jitter = praat_call(pp, "Get jitter (local)", 0, 0, 75, 500, 1.3)
        shimmer = praat_call([snd, pp], "Get shimmer (local)", 0, 0, 75, 500, 1.3, 1.6)
        hnr = praat_call(snd, "Get harmonics-to-noise ratio", 0, 0)
        return {"jitter": jitter, "shimmer": shimmer, "hnr": hnr}
    except Exception:
        return {"jitter": np.nan, "shimmer": np.nan, "hnr": np.nan}


def nonlinear_feats(y):
    def perm_entropy(sig):
        order, delay = 3, 1
        patterns, n = {}, len(sig)
        for i in range(n - (order - 1) * delay):
            ranks = tuple(np.argsort(sig[i:i + order * delay:delay]))
            patterns[ranks] = patterns.get(ranks, 0) + 1
        ps = np.array(list(patterns.values()), dtype=float)
        ps /= ps.sum() + 1e-12
        return -np.sum(ps * np.log2(ps + 1e-12))
    try:
        y_ds = librosa.resample(y, orig_sr=16000, target_sr=1000)
        return {
            "hurst": nolds.hurst_rs(y_ds),
            "lyapunov": nolds.lyap_r(y_ds),
            "perm_entropy": perm_entropy(y_ds)
        }
    except Exception:
        return {"hurst": np.nan, "lyapunov": np.nan, "perm_entropy": np.nan}


def wavelet_feats(y):
    try:
        coeffs = pywt.wavedec(y, 'db4', level=5)
        energy = [np.sum(c ** 2) for c in coeffs]
        total = sum(energy) + 1e-12
        return {f"wavelet_{i}_ratio": energy[i] / total for i in range(len(energy))}
    except Exception:
        return {f"wavelet_{i}_ratio": np.nan for i in range(6)}


def scattering_feats(y):
    try:
        N = 2 ** int(np.ceil(np.log2(len(y))))
        y_pad = np.zeros(N)
        y_pad[:len(y)] = y
        scatter = Scattering1D(J=6, shape=N, Q=8)
        Sx = scatter(torch.from_numpy(y_pad).unsqueeze(0).float())
        Sx = Sx.squeeze(0).numpy() if hasattr(Sx, "numpy") else np.squeeze(Sx, axis=0)
        return {f"scat_mean_{i}": float(np.mean(Sx[i])) for i in range(min(30, Sx.shape[0]))}
    except Exception:
        return {f"scat_mean_{i}": np.nan for i in range(30)}


def wav2vec2_feats(y, sr):
    try:
        inputs = processor(y, sampling_rate=sr, return_tensors="pt", padding=True)
        with torch.no_grad():
            emb = wav2vec_model(inputs.input_values.to(DEVICE)).last_hidden_state.squeeze(0).cpu().numpy()
        return {"wav2vec_mean": np.mean(emb), "wav2vec_std": np.std(emb)}
    except Exception:
        return {"wav2vec_mean": np.nan, "wav2vec_std": np.nan}


# ============================================
# MAIN PIPELINE
# ============================================
def main():
    DATASET_PATH = "dataset"  # 🔁 Change to your dataset folder path
    samples = [os.path.join(r, f) for r, _, fs in os.walk(DATASET_PATH) for f in fs if f.lower().endswith(".wav")]
    print(f"Found {len(samples)} .wav files\n")

    if not samples:
        raise FileNotFoundError("No .wav files found. Please check DATASET_PATH.")

    print("📂 First 10 files in dataset:")
    for f in samples[:10]:
        print(f)

    folder_names = [os.path.basename(os.path.dirname(f)).lower() for f in samples]
    print("\n📊 Folder distribution:")
    print(Counter(folder_names))

    rows = []
    for file in tqdm(samples, desc="Extracting features"):
        try:
            y, sr = load_trim(file)
            feats = {}
            feats.update(classical_feats(file))
            feats.update(nonlinear_feats(y))
            feats.update(wavelet_feats(y))
            feats.update(scattering_feats(y))
            feats.update(wav2vec2_feats(y, sr))

            folder = os.path.basename(os.path.dirname(file)).lower()
            if folder in ["wp1111", "ic1111"]:
                feats["label"] = "Parkinson"
            elif folder in ["dl", "lw", "tessi", "bg_au", "mj_au", "sk_au", "jc_au", "ts_au", "tp_au"]:
                feats["label"] = "Healthy"
            else:
                continue

            feats["filename"] = os.path.basename(file)
            rows.append(feats)
        except Exception as e:
            print("Error:", file, e)

    df = pd.DataFrame(rows)
    df.to_csv("full_features_combined.csv", index=False)
    print("\n✅ Feature extraction complete. Saved as full_features_combined.csv")

    X = df.drop(["filename", "label"], axis=1)
    y = df["label"]

    drop_cols = X.columns[X.isna().all()].tolist()
    if drop_cols:
        print(f"Dropping NaN columns: {drop_cols}")
        X = X.drop(columns=drop_cols)

    le = LabelEncoder()
    y = le.fit_transform(y)
    print("Label mapping:", dict(zip(le.transform(le.classes_), le.classes_)))

    pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='mean')),
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=0.95))
    ])
    X_pca = pipeline.fit_transform(X)
    joblib.dump(pipeline, "preprocessing_pipeline.joblib")

    X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.2, stratify=y, random_state=42)
    models = {
        "Logistic": LogisticRegression(max_iter=1000),
        "SVM": SVC(kernel='rbf', probability=True),
        "RandomForest": RandomForestClassifier(200),
        "GradientBoosting": GradientBoostingClassifier(),
        "ExtraTrees": ExtraTreesClassifier()
    }

    best_model_name, best_model, best_acc = None, None, 0.0
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"\n{name} Accuracy: {acc:.4f}")
        print(classification_report(y_test, preds, target_names=le.classes_))
        if acc > best_acc:
            best_acc, best_model_name, best_model = acc, name, model

    joblib.dump(best_model, f"best_ML_model_{best_model_name}.joblib")
    print(f"🏆 Best ML Model: {best_model_name} ({best_acc:.4f})")

    # Deep Learning
    X_dl = np.expand_dims(X_pca, axis=2)
    y_dl = tf.keras.utils.to_categorical(y)
    X_train_dl, X_test_dl, y_train_dl, y_test_dl = train_test_split(X_dl, y_dl, test_size=0.2, random_state=42)
    early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

    def build_and_train(model, name):
        checkpoint = ModelCheckpoint(f"best_DL_model_{name}.h5", monitor='val_accuracy', save_best_only=True, mode='max')
        model.fit(X_train_dl, y_train_dl, epochs=30, batch_size=32, validation_split=0.2,
                  callbacks=[early_stop, checkpoint], verbose=1)
        _, acc = model.evaluate(X_test_dl, y_test_dl, verbose=0)
        print(f"{name} Test Accuracy: {acc:.4f}")
        return acc

    cnn = Sequential([
        Conv1D(64, 3, activation='relu', input_shape=(X_dl.shape[1], 1)),
        MaxPooling1D(2),
        Dropout(0.2),
        Flatten(),
        Dense(64, activation='relu'),
        Dense(y_dl.shape[1], activation='softmax')
    ])
    cnn.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    cnn_acc = build_and_train(cnn, "CNN")

    lstm = Sequential([
        LSTM(64, input_shape=(X_dl.shape[1], 1)),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(y_dl.shape[1], activation='softmax')
    ])
    lstm.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    lstm_acc = build_and_train(lstm, "LSTM")

    mlp = Sequential([
        Dense(256, activation='relu', input_shape=(X_dl.shape[1],)),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(y_dl.shape[1], activation='softmax')
    ])
    mlp.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    mlp_acc = build_and_train(mlp, "MLP")

    best_dl_acc = max(cnn_acc, lstm_acc, mlp_acc)
    print(f"\n🏆 Best Deep Learning Model Accuracy: {best_dl_acc:.4f}")

    print("✅ All models and preprocessing pipeline saved successfully.")


if __name__ == "__main__":
    main()
