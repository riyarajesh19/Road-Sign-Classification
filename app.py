# -----------------------------
# 🚦 Road Sign Classifier - Premium Neon Version by RR
# -----------------------------
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
import os

# -----------------------------
# 🌙 Page Config & Global Style
# -----------------------------
st.set_page_config(page_title="Road Sign Classifier", page_icon="🚦", layout="wide")

# Custom CSS
st.markdown("""
    <style>
        /* === Global Base === */
        body {
            background-color: #0e1117;
            color: #d6e6ff;
            font-family: 'Poppins', sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at 30% 10%, #171c2e, #0e1117 85%);
            background-size: 200% 200%;
            animation: bgShift 18s ease-in-out infinite alternate;
        }

        @keyframes bgShift {
            0% { background-position: 0% 40%; }
            100% { background-position: 100% 60%; }
        }

        /* === Title === */
        h1 {
            font-size: 3.2rem !important;
            font-weight: 800;
            text-align: center;
            letter-spacing: 2px;
            background: linear-gradient(90deg, #58b8ff, #a98bff, #ff79c6, #a98bff, #58b8ff);
            background-size: 250%;
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            animation: moveGradient 8s linear infinite;
            text-shadow: 0 0 12px rgba(140,180,255,0.35), 0 0 35px rgba(255,150,255,0.25);
            position: relative;
            padding: 0.6em 0;
        }

        @keyframes moveGradient {
            0% { background-position: 0%; }
            100% { background-position: 250%; }
        }

        h1::before, h1::after {
            content: "";
            position: absolute;
            top: 50%;
            width: 24px;
            height: 70px;
            border-radius: 10px;
            background: radial-gradient(circle, rgba(140,180,255,0.6), transparent 70%);
            transform: translateY(-50%);
            filter: blur(5px);
        }
        h1::before { left: 10%; }
        h1::after { right: 10%; }

        /* === General Text === */
        p, div, span, label, .stMarkdown {
            color: #d0e4ff !important;
            font-size: 16px !important;
            line-height: 1.6;
        }

        /* === Subheaders === */
        h2, h3 {
            color: #90e8ff !important;
            text-align: center;
            text-shadow: 0 0 10px rgba(144,232,255,0.35);
        }

        /* === Info / Accuracy Section === */
        .infoBox {
            text-align: center;
            padding: 15px;
            border-radius: 12px;
            background: linear-gradient(90deg, rgba(25,35,60,0.8), rgba(40,55,90,0.8));
            box-shadow: 0 0 18px rgba(120,200,255,0.25);
            margin: 15px auto;
            width: 80%;
            color: #bde6ff;
        }

        .infoBox b {
            color: #8ae3ff;
        }

        /* === File Upload === */
        .stFileUploader {
            border: 1.5px dashed rgba(120,150,255,0.45);
            border-radius: 18px;
            background: rgba(25,30,50,0.75);
            padding: 1.3em;
            box-shadow: inset 0 0 12px rgba(100,150,255,0.1);
            transition: all 0.3s ease;
        }
        .stFileUploader:hover {
            border-color: #66e3ff;
            box-shadow: 0 0 20px rgba(100,200,255,0.3);
        }

        /* === Buttons === */
        .stButton>button {
            background: linear-gradient(90deg, #69d5ff, #b68cff);
            color: white;
            border: none;
            border-radius: 10px;
            padding: 0.7em 1.4em;
            font-weight: 600;
            box-shadow: 0 0 20px rgba(120,200,255,0.3);
            transition: 0.3s ease;
        }
        .stButton>button:hover {
            background: linear-gradient(90deg, #b68cff, #69d5ff);
            box-shadow: 0 0 25px rgba(140,200,255,0.5);
            transform: translateY(-2px);
        }

        /* === Prediction Box === */
        .predictionBox {
            background: rgba(20,28,44,0.9);
            border: 1px solid rgba(120,200,255,0.25);
            border-radius: 14px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 0 20px rgba(140,180,255,0.15);
            backdrop-filter: blur(6px);
            color: #d6f7ff;
        }

        .predictionBox h3 span {
            color: #78f7b8 !important;
            text-shadow: 0 0 10px rgba(140,255,200,0.4);
        }

        /* === Metric / Progress === */
        [data-testid="stProgressBar"] > div > div > div {
            background: linear-gradient(90deg, #68dfff, #b68cff);
            box-shadow: 0 0 10px rgba(140,180,255,0.3);
        }

        [data-testid="stMetricValue"] {
            color: #7ee7ff !important;
            text-shadow: 0 0 10px rgba(140,220,255,0.4);
        }
    </style>
""", unsafe_allow_html=True)

# -----------------------------
# 🧠 Load Model & Labels
# -----------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("roadsign_model1.h5")

@st.cache_data
def load_labels():
    df = pd.read_csv("labels.csv")
    return df.iloc[:, 1].tolist() if df.shape[1] > 1 else df.iloc[:, 0].tolist()

model = load_model()
class_labels = load_labels()

# -----------------------------
# 🧾 Title and Intro
# -----------------------------
st.title("🚦 ROAD SIGN CLASSIFIER 🚦")
st.markdown("""
<div style='text-align:center; color:#cde9ff; font-size:17px; margin-bottom:20px;'>
Welcome to the <b>Road Sign Classification System</b> 🌙<br>
Upload an image of a traffic sign — our trained CNN model will identify its category.
</div>
""", unsafe_allow_html=True)

# -----------------------------
# 📸 Upload Image & Prediction
# -----------------------------
st.subheader("📤 Upload a Road Sign Image")
uploaded_file = st.file_uploader("Choose an image (jpg/png)...", type=["jpg", "jpeg", "png"])

col1, col2 = st.columns([1, 2])

if uploaded_file:
    with col1:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True, output_format="PNG")

    with col2:
        st.subheader("🔍 Prediction Result")
        img = image.resize((64, 64))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        predictions = model.predict(img_array)
        predicted_class = np.argmax(predictions, axis=1)[0]
        confidence = np.max(predictions) * 100

        st.markdown(f"""
        <div class='predictionBox'>
            <h3>🛑 Predicted Sign: <span>{class_labels[predicted_class]}</span></h3>
            <p>Confidence: <b>{confidence:.2f}%</b></p>
        </div>
        """, unsafe_allow_html=True)

        st.progress(float(confidence) / 100)

        st.subheader("📊 Top 3 Predictions")
        top3_indices = predictions[0].argsort()[-3:][::-1]
        for idx in top3_indices:
            st.write(f"🔹 {class_labels[idx]} — {predictions[0][idx]*100:.2f}%")
