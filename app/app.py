# app/app.py
import os
import numpy as np
import streamlit as st
import librosa
import joblib

# -----------------------
# Paths (robust)
# -----------------------
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))   # app/
ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))    # project root
MODEL_PATH = os.path.join(ROOT, "model", "stress_model.pkl")
SCALER_PATH = os.path.join(ROOT, "model", "scaler.pkl")

# -----------------------
# Load model + scaler once (cached)
# -----------------------
@st.cache_resource
def load_model_and_scaler():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

def extract_features_from_bytes(audio_bytes, n_mfcc=20, duration=3.0):
    """
    Convert uploaded audio bytes to mfcc-based feature vector.
    Returns 1D numpy array (n_mfcc*2,)
    """
    tmp_path = os.path.join(CURRENT_DIR, "temp_upload.wav")
    with open(tmp_path, "wb") as f:
        f.write(audio_bytes)

    y, sr = librosa.load(tmp_path, sr=None)
    desired_len = int(sr * duration)

    # trim / pad to fixed duration
    if len(y) > desired_len:
        y = y[:desired_len]
    else:
        y = np.pad(y, (0, max(0, desired_len - len(y))))

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    feat = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])

    # cleanup temp file (best effort)
    try:
        os.remove(tmp_path)
    except:
        pass

    return feat

# -----------------------
# UI
# -----------------------
st.set_page_config(page_title="Voice Stress Detection", page_icon="🎙️")
st.title("Voice Stress Detection")
st.markdown("Upload a short voice clip (2–5s). The app predicts **stressed** vs **not stressed**.")

# load model
try:
    model, scaler = load_model_and_scaler()
except Exception as e:
    st.error("Could not load model. Ensure `model/stress_model.pkl` and `model/scaler.pkl` exist.")
    st.stop()

uploaded = st.file_uploader("Upload WAV file", type=["wav", "flac", "mp3"])
if uploaded is not None:
    st.audio(uploaded)                 # play uploaded audio
    bytes_data = uploaded.getvalue()
    with st.spinner("Processing..."):
        try:
            feat = extract_features_from_bytes(bytes_data, n_mfcc=20, duration=3.0)
            feat_scaled = scaler.transform(feat.reshape(1, -1))
            pred = model.predict(feat_scaled)[0]
            proba = None
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(feat_scaled)[0].max()

            if pred == 1:
                st.error("Prediction: **STRESSED**")
            else:
                st.success("Prediction: **NOT STRESSED**")

            if proba is not None:
                st.write(f"Confidence: {proba:.2f}")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
