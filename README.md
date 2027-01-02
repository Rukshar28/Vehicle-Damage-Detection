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

Setup & Local Installation

Clone the repository:

git clone https://github.com/rukshar28/vehicle-damage-detection.git
cd vehicle-damage-detection


Install dependencies:

pip install -r requirements.txt


Configure your Groq API key:
Create a .env file in the root directory (do not commit this file to GitHub):

GROQ_API_KEY=gsk_your_api_key_here


Run the app:

streamlit run app.py


Streamlit Cloud Deployment

Push this repository to GitHub (making sure .env is ignored).

Deploy via share.streamlit.io with Python 3.11.

Add your API key under App settings → Secrets:

GROQ_API_KEY = "gsk_your_api_key_here"

