import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
import streamlit as st

# ------------------------------------------------------
# IMDb Word Index
# ------------------------------------------------------
word_index = imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}
max_features = 1000

model = load_model("imdb_rnn_model.keras")

# ------------------------------------------------------
# Helper Functions
# ------------------------------------------------------
   

def preprocess_text(text):
    words = text.lower().split()

    encoded_review = []
    for word in words:
        idx = word_index.get(word, 2)   # get word index or use UNK(2)
        if idx >= max_features:
            idx = max_features - 1      # clamp index to 0–999
        encoded_review.append(idx + 3)

    padded_review = sequence.pad_sequences([encoded_review], maxlen=500)
    return padded_review


def predict_sentiment(review):
    processed = preprocess_text(review)
    prediction = model.predict(processed)
    score = float(prediction[0][0])
    sentiment = "Positive" if score >= 0.5 else "Negative"
    return sentiment, score

# ------------------------------------------------------
# Streamlit UI
# ------------------------------------------------------
st.set_page_config(page_title="IMDb Sentiment Analyzer", page_icon="🎬", layout="wide")

# ------------------------------------------------------
# UPDATED PREMIUM NETFLIX-STYLE UI
# ------------------------------------------------------
st.markdown(
    """
    <style>

    /* Remove Streamlit default top space */
    .block-container {
        padding-top: 1rem !important;
    }

    header[data-testid="stHeader"] {
        display: none;
    }

    body, .stApp {
        background-color: #0d0d0d !important;
        font-family: 'Segoe UI', sans-serif;
    }

    /* ---- Hero Banner ---- */
    .hero-banner {
        width: 100%;
        padding: 40px 10px;
        background: linear-gradient(180deg, rgba(15,15,15,1), rgba(0,0,0,0.4));
        text-align: center;
        border-radius: 12px;
        margin-bottom: 30px;
        animation: fadeIn 1s ease-in-out;
    }

    /* Animated title */
    .main-title {
        font-size: 58px;
        font-weight: 900;
        letter-spacing: 2px;
        background: linear-gradient(90deg, #ff0000, #b30000);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        animation: zoomIn 1.1s ease;
    }

    .sub {
        color: #ccc;
        font-size: 20px;
        animation: fadeIn 1.4s ease;
    }

    h3, p, label {
        color: #ffffff !important;
    }

    /* Textarea */
    textarea {
        background-color: rgba(26, 26, 26, 0.8) !important;
        color: white !important;
        border: 1.5px solid #444 !important;
        border-radius: 12px !important;
        font-size: 17px !important;
        padding: 14px !important;
        backdrop-filter: blur(4px);
    }

    /* Netflix-style button */
    .stButton>button {
        background: #e50914;
        color: white;
        border: none;
        padding: 16px 32px;
        border-radius: 10px;
        font-size: 20px;
        font-weight: 700;
        transition: 0.25s;
        width: 100%;
        box-shadow: 0 0 10px rgba(229, 9, 20, 0.4);
    }

    .stButton>button:hover {
        background: #ff1a1a;
        transform: scale(1.05);
        box-shadow: 0 0 25px rgba(255,0,0,0.7);
    }

    /* Glassmorphism Result Boxes */
    .positive-box, .negative-box {
        padding: 25px;
        border-radius: 16px;
        font-size: 26px;
        font-weight: 700;
        text-align: center;
        backdrop-filter: blur(8px);
        animation: fadeInUp 0.8s ease;
        border: 1px solid rgba(255,255,255,0.15);
    }

    .positive-box {
        background: rgba(0, 120, 0, 0.25);
        color: #9dff9d;
        box-shadow: 0 0 25px rgba(0,255,0,0.2);
    }

    .negative-box {
        background: rgba(120, 0, 0, 0.25);
        color: #ff9d9d;
        box-shadow: 0 0 25px rgba(255,0,0,0.2);
    }

    .score-box {
        background: rgba(40, 40, 40, 0.55);
        padding: 20px;
        border-radius: 14px;
        border: 1px solid #333;
        font-size: 22px;
        color: white;
        backdrop-filter: blur(4px);
        animation: fadeInUp 1s ease;
        text-align: center;
    }

    hr { border: 1px solid #333 !important; }

    /* Animations */
    @keyframes fadeIn {
        0% { opacity:0; }
        100% { opacity:1; }
    }

    @keyframes fadeInUp {
        0% { opacity:0; transform:translateY(20px); }
        100% { opacity:1; transform:translateY(0); }
    }

    @keyframes zoomIn {
        0% { transform: scale(0.8); opacity:0; }
        100% { transform: scale(1); opacity:1; }
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------
# HERO BANNER + TITLE
# ------------------------------------------------------
st.markdown("""
<div class='hero-banner'>
    <h1 class='main-title'>🎬 IMDb Sentiment Analyzer</h1>
    <p class='sub'>AI-powered movie review sentiment prediction</p>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------
# Input Text Area
# ------------------------------------------------------
st.write("### ✍️ Write a movie review:")

review_text = st.text_area("", height=200, placeholder="Example: This movie had a very strong storyline...")

# ------------------------------------------------------
# Prediction Button
# ------------------------------------------------------
if st.button("Analyze Sentiment"):
    if review_text.strip() == "":
        st.warning("⚠ Please enter a review first!")
    else:
        with st.spinner("Analyzing..."):
            sentiment, score = predict_sentiment(review_text)

        st.write("### 📊 Result:")

        col1, col2 = st.columns(2)

        with col1:
            if sentiment == "Positive":
                st.markdown("<div class='positive-box'>😊 Positive Review</div>", unsafe_allow_html=True)
            else:
                st.markdown("<div class='negative-box'>😞 Negative Review</div>", unsafe_allow_html=True)

        with col2:
            st.markdown(f"<div class='score-box'>Confidence: <b>{score:.4f}</b></div>", unsafe_allow_html=True)
            st.progress(score if score >= 0.5 else 1 - score)

# Footer
st.markdown("---")
st.caption("Built with Streamlit + TensorFlow")

