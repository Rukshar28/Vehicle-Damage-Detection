import json
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

st.set_page_config(page_title="Vehicle Damage Detection", page_icon="🚗", layout="centered")
st.title("🚗 Vehicle Damage Detection")
st.write("Upload a car photo to classify damage severity using a fine-tuned MobileNetV2 CNN.")

@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("vehicle_damage_types.keras")
    with open("damage_labels.json", "r") as f:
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

    # Preprocess to match training (224x224, normalized 0-1)
    img_array = np.expand_dims(np.array(img.resize((224, 224))) / 255.0, axis=0)
    probs = model.predict(img_array, verbose=0)[0]

    top_idx = int(np.argmax(probs))
    raw_label = idx_to_label[str(top_idx)]
    display_label = PRETTY_NAMES.get(raw_label, raw_label)
    confidence = float(probs[top_idx]) * 100

    st.subheader(f"Prediction: {display_label}")
    st.write(f"**Confidence:** {confidence:.2f}%")

    st.write("### Class Probabilities")
    for idx in np.argsort(probs)[::-1]:
        name = PRETTY_NAMES.get(idx_to_label[str(idx)], idx_to_label[str(idx)])
        st.progress(float(probs[idx]), text=f"{name}: {probs[idx]*100:.2f}%")