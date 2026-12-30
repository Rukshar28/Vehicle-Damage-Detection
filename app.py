import json
from pathlib import Path
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(
    page_title="Vehicle Damage Detection",
    page_icon="🚗",
    layout="centered",
)
st.title("🚗 Vehicle Damage Detection")
st.write("Upload a car photo to classify damage severity using a fine-tuned MobileNetV2 CNN.")

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "vehicle_damage_types.keras"
LABELS_PATH = BASE_DIR / "damage_labels.json"

@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        st.error(f"Model file not found: {MODEL_PATH}")
        st.stop()
    if not LABELS_PATH.exists():
        st.error(f"Labels file not found: {LABELS_PATH}")
        st.stop()

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        idx_to_label = json.load(f)
    return model, idx_to_label

model, idx_to_label = load_artifacts()

PRETTY_NAMES = {
    "01-minor": "Minor Damage (Scratch / Light Dent)",
    "02-moderate": "Moderate Damage (Panel / Bumper Dent)",
    "03-severe": "Severe Damage (Major Structural / Wreck)",
}

uploaded_file = st.file_uploader("Upload a car image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Vehicle Image", use_container_width=True)

    # Resize to 224x224 and normalize to [0, 1] (matches rescale=1./255 training)
    img_resized = img.resize((224, 224))
    img_array = np.asarray(img_resized, dtype=np.float32) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    probs = model.predict(img_batch, verbose=0)[0]

    top_idx = int(np.argmax(probs))
    raw_label = idx_to_label.get(str(top_idx), f"Class {top_idx}")
    display_label = PRETTY_NAMES.get(raw_label, raw_label)
    confidence = float(probs[top_idx]) * 100

    st.subheader(f"Prediction: {display_label}")
    st.write(f"**Confidence:** {confidence:.2f}%")

    st.write("### Class Probabilities")
    for idx in np.argsort(probs)[::-1]:
        raw = idx_to_label.get(str(int(idx)), f"Class {idx}")
        name = PRETTY_NAMES.get(raw, raw)
        prob_val = float(np.clip(probs[idx], 0.0, 1.0))
        st.progress(prob_val, text=f"{name}: {prob_val * 100:.2f}%")