
import streamlit as st
import tensorflow as tf
import numpy as np
import json
import re
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(
    page_title="RNN vs LSTM Sentiment Analysis",
    page_icon="🎬",
    layout="wide"
)

@st.cache_resource
def load_models():
    rnn = tf.keras.models.load_model("basic_rnn.keras")
    lstm = tf.keras.models.load_model("lstm_model.keras")

    with open("word_index.json", "r") as f:
        word_index = json.load(f)

    return rnn, lstm, word_index

rnn_model, lstm_model, word_index = load_models()

def preprocess_review(review):
    words = re.findall(r"\b[\w']+\b", review.lower())

    sequence = [1]

    for word in words:
        index = word_index.get(word, 2)

        if index >= 20000:
            index = 2

        sequence.append(index)

    return pad_sequences(
        [sequence],
        maxlen=200,
        padding="post",
        truncating="post"
    )

st.title("🎬 Movie Review Sentiment Analysis")
st.subheader("Comparative Analysis of Basic RNN and LSTM")

st.write(
    "Enter a movie review below and compare predictions "
    "from both deep learning models."
)

review = st.text_area(
    "Enter your movie review:",
    placeholder="Example: This movie was amazing and the acting was excellent...",
    height=150
)

if st.button("Analyze Sentiment", type="primary"):
    if not review.strip():
        st.warning("Please enter a movie review first.")

    else:
        processed_review = preprocess_review(review)

        rnn_score = float(
            rnn_model.predict(processed_review, verbose=0)[0][0]
        )

        lstm_score = float(
            lstm_model.predict(processed_review, verbose=0)[0][0]
        )

        def get_result(score):
            sentiment = "Positive" if score >= 0.5 else "Negative"
            confidence = max(score, 1 - score) * 100
            return sentiment, confidence

        rnn_sentiment, rnn_confidence = get_result(rnn_score)
        lstm_sentiment, lstm_confidence = get_result(lstm_score)

        st.markdown("---")
        st.header("Prediction Results")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Basic RNN")
            st.metric("Sentiment", rnn_sentiment)
            st.metric("Confidence", f"{rnn_confidence:.2f}%")

        with col2:
            st.subheader("LSTM")
            st.metric("Sentiment", lstm_sentiment)
            st.metric("Confidence", f"{lstm_confidence:.2f}%")

        st.markdown("---")
        st.subheader("Model Comparison")

        st.write(f"**RNN Prediction:** {rnn_sentiment}")
        st.write(f"**LSTM Prediction:** {lstm_sentiment}")

        if lstm_confidence > rnn_confidence:
            st.success("LSTM showed higher confidence for this review.")
        elif rnn_confidence > lstm_confidence:
            st.success("Basic RNN showed higher confidence for this review.")
        else:
            st.info("Both models showed equal confidence.")

st.markdown("---")
st.subheader("Model Test Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric("Basic RNN Test Accuracy", "78.06%")

with col2:
    st.metric("LSTM Test Accuracy", "84.14%")

st.caption(
    "Academic Deep Learning Project | IMDb Movie Reviews Dataset | TensorFlow & Keras"
)

