import os
import numpy as np
import librosa
import joblib
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

DATASET_PATH = "dataset"

# -------------------------------
# 1. Label extraction from filename
# -------------------------------
def get_label(fname):
    """
    RAVDESS filename format:
    xx-xx-EMOTION-xx-xx-xx-xx.wav
    EMOTION code is third part.
    """
    emo = int(fname.split('-')[2])
    # stressed emotions
    if emo in [5, 6, 7, 8]:   # angry, fearful, disgust, surprised
        return 1
    else:
        return 0

# -------------------------------
# 2. Feature extraction (MFCC)
# -------------------------------
def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=None)
    desired_len = sr * 3   # fixed 3 sec

    # Trim / pad
    if len(y) > desired_len:
        y = y[:desired_len]
    else:
        y = np.pad(y, (0, desired_len - len(y)))

    # MFCC (20 coefficients)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    feat = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])
    return feat

# -------------------------------
# 3. Load dataset
# -------------------------------
X = []
y = []

for root, _, files in os.walk(DATASET_PATH):
    for f in files:
        if f.lower().endswith(".wav"):
            path = os.path.join(root, f)
            label = get_label(f)
            try:
                feats = extract_features(path)
                X.append(feats)
                y.append(label)
            except:
                pass

X = np.array(X)
y = np.array(y)

print("Dataset loaded:")
print("Total samples:", len(X))
print("Feature size:", X.shape)

# -------------------------------
# 4. Train-test split + scaling
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# 5. Train model (simple, reliable)
# -------------------------------
model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)

# -------------------------------
# 6. Evaluate
# -------------------------------
pred = model.predict(X_test)
acc = accuracy_score(y_test, pred)
print("Accuracy:", acc)

# -------------------------------
# 7. Save model + scaler
# -------------------------------
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/stress_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("Model saved in /model folder.")
