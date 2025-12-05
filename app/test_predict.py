import os
import joblib
import numpy as np
import librosa

# -----------------------------
# 1. Detect absolute project root
# -----------------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))       # this = app/
ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))        # go up → project root

# -----------------------------
# 2. Correct model file paths
# -----------------------------
MODEL_PATH = os.path.join(ROOT, "model", "stress_model.pkl")
SCALER_PATH = os.path.join(ROOT, "model", "scaler.pkl")

print("MODEL PATH:", MODEL_PATH)
print("SCALER PATH:", SCALER_PATH)

# -----------------------------
# 3. Load model and scaler
# -----------------------------
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

print("\nModel and scaler loaded successfully!")

# -----------------------------
# 4. Test prediction on 1 file
# -----------------------------
def extract_features(path, n_mfcc=20, duration=3.0):
    y, sr = librosa.load(path, sr=None)
    desired_len = int(sr * duration)
    
    # trim/pad
    if len(y) > desired_len:
        y = y[:desired_len]
    else:
        y = np.pad(y, (0, desired_len - len(y)))

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    feat = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    return feat

# use ANY sample wav for testing
TEST_FILE = os.path.join(ROOT, "dataset", "Actor_01", "03-01-05-01-02-01-01.wav")  # change if needed

if os.path.exists(TEST_FILE):
    feats = extract_features(TEST_FILE)
    feats_scaled = scaler.transform(feats.reshape(1, -1))
    pred = model.predict(feats_scaled)[0]
    print("\nPrediction:", "STRESSED" if pred == 1 else "NOT STRESSED")
else:
    print("\nTest file not found. Change TEST_FILE path.")
