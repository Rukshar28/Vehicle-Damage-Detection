# Vehicle-Damage-Detection

A Streamlit web application that analyzes uploaded car photos in two stages:

Severity Classification: Uses a fine-tuned MobileNetV2 CNN (vehicle_damage_types.keras) to classify damage into Minor, Moderate, or Severe, along with confidence scores and class probabilities.

Repair & Parts Assessment: Uses an open-weight vision LLM (qwen/qwen3.8-27b via Groq) to inspect the image alongside the CNN prediction and generate a structured report covering visible damage, recommended repair actions, parts likely needing replacement, and a brief safety note.

Live Demo

Vehicle Damage Detection App

Project Structure

├── app.py                        # Main Streamlit application
├── damage_labels.json            # Index-to-class mapping for the CNN
├── vehicle_damage_types.keras    # Fine-tuned MobileNetV2 model
└── requirements.txt              # Python dependencies


Tech Stack

Frontend / Hosting: Streamlit & Streamlit Community Cloud

Deep Learning: TensorFlow / Keras (MobileNetV2)

Vision LLM: Groq API (qwen/qwen3.8-27b)

Image Processing: Pillow & NumPy
