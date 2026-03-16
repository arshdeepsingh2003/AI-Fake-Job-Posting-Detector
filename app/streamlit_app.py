"""Streamlit app for interactive fake job posting detection."""

import streamlit as st

from src.predict import load_model, predict


@st.cache_resource
def load_artifact(path: str):
    return load_model(path)


def main():
    st.title("AI Fake Job Posting Detector")
    st.write("Enter a job posting description and the model will predict if it is likely fake.")

    model_path = st.text_input("Model path", value="models/model.joblib")
    text = st.text_area("Job description")

    if st.button("Predict") and text:
        model = load_artifact(model_path)
        label = predict(model, [text])[0]
        st.write(f"**Prediction:** {label}")


if __name__ == "__main__":
    main()
