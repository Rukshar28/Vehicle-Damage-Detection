import base64
import io
import json
import os
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from dotenv import load_dotenv
from groq import Groq
from PIL import Image

load_dotenv()

st.set_page_config(
    page_title="Vehicle Damage Detection",
    page_icon="🚗",
    layout="centered",
)
st.title("🚗 Vehicle Damage Detection & Repair Assessment")
st.write(
    "Upload a car photo to classify damage severity with a fine-tuned MobileNetV2 CNN "
    "and get a detailed breakdown of damaged parts and recommended repairs."
)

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


def get_groq_api_key():
    # Works on Streamlit Cloud (st.secrets) and locally (.env)
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")


def encode_pil_image(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def analyze_damage_with_groq(image: Image.Image, cnn_severity: str, confidence: float) -> str:
    api_key = get_groq_api_key()
    if not api_key:
        raise ValueError(
            "GROQ_API_KEY not found. Add it to Streamlit Cloud Secrets or your local .env file."
        )

    client = Groq(api_key=api_key)
    base64_image = encode_pil_image(image)

    prompt = f"""You are an expert automotive damage assessor.
A MobileNetV2 CNN classifier initially rated this vehicle image as **{cnn_severity}** ({confidence:.1f}% confidence).

Inspect the image carefully and provide a clear, concise assessment using these exact headings:
### 1. Visible Damage Detected
- Bullet list of every visible damaged area (e.g., front bumper, left fender, headlight, hood, door panel, paint).

### 2. Recommended Repair Actions
- Bullet list of what needs to be done (e.g., dent pulling, repainting, panel realignment, full replacement, safety/frame inspection).

### 3. Parts Likely Needing Replacement
- Bullet list of specific parts that likely need to be replaced vs. repaired. If nothing needs full replacement, state "None — repair/repaint only."

### 4. Severity & Safety Note
- One short note confirming whether the damage looks minor, moderate, or severe (flag it if the visual damage looks worse than the CNN rating) and whether it appears safe to drive."""

    chat_completion = client.chat.completions.create(
        model="qwen/qwen3.8-27b",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}",
                        },
                    },
                ],
            }
        ],
    )
    return chat_completion.choices[0].message.content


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

    # Stage 1: MobileNetV2 severity classification
    img_resized = img.resize((224, 224))
    img_array = np.asarray(img_resized, dtype=np.float32) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    probs = model.predict(img_batch, verbose=0)[0]

    top_idx = int(np.argmax(probs))
    raw_label = idx_to_label.get(str(top_idx), f"Class {top_idx}")
    display_label = PRETTY_NAMES.get(raw_label, raw_label)
    confidence = float(probs[top_idx]) * 100

    st.subheader(f"CNN Severity Prediction: {display_label}")
    st.write(f"**Confidence:** {confidence:.2f}%")

    st.write("### Class Probabilities")
    for idx in np.argsort(probs)[::-1]:
        raw = idx_to_label.get(str(int(idx)), f"Class {idx}")
        name = PRETTY_NAMES.get(raw, raw)
        prob_val = float(np.clip(probs[idx], 0.0, 1.0))
        st.progress(prob_val, text=f"{name}: {prob_val * 100:.2f}%")

    # Stage 2: Detailed damage, repair actions & parts analysis via Groq Vision
    st.divider()
    st.subheader("Detailed Repair & Parts Assessment")

    with st.spinner("Analyzing damaged areas and parts to replace..."):
        try:
            report = analyze_damage_with_groq(img, display_label, confidence)
            st.markdown(report)
        except Exception as e:
            st.error(f"Could not generate detailed assessment: {e}")