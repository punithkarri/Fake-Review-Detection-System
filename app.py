import html
import os
import re
from typing import List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

from predict import predict_review


st.set_page_config(page_title="Fake Review Detection", page_icon="🔎", layout="centered")


def _style_word(token: str) -> str:
    safe = html.escape(token)
    return f"<span style='background-color:#ffd6d6;color:#991b1b;border-radius:4px;padding:1px 4px;margin:0 1px'>{safe}</span>"


def highlight_suspicious_words(text: str, top_tokens: List[Tuple[str, float]]) -> str:
    if not text:
        return ""
    safe_text = html.escape(text)
    tokens_sorted = [t for t, c in top_tokens if c > 0]
    if not tokens_sorted:
        return safe_text

    highlighted = safe_text
    for tok in tokens_sorted[:10]:
        safe_tok = html.escape(tok)
        if not safe_tok:
            continue
        pattern = re.compile(rf"\b{re.escape(safe_tok)}\b", re.IGNORECASE)
        highlighted = pattern.sub(lambda m: _style_word(m.group(0)), highlighted)
    return highlighted


def render_feature_importance_chart(top_tokens: List[Tuple[str, float]]):

    if not top_tokens:
        st.info("No strong token contributions found for this review.")
        return
    df = pd.DataFrame(top_tokens, columns=["token", "contribution"]).head(10)
    chart = (
        alt.Chart(df)
        .mark_bar(color="#ff4b4b")
        .encode(x=alt.X("contribution:Q", title="Contribution to Fake"), y=alt.Y("token:N", sort="-x", title="Token"))
        .properties(height=300)
    )
    st.altair_chart(chart, use_container_width=True)


def main():

    st.title("🔎 Fake Review Detection System")
    st.write("Enter a review and get a prediction with explanations.")

    with st.expander("How it works", expanded=False):
        st.write(
            "The model uses TF-IDF features with Logistic Regression. It analyzes token contributions, sentiment, repetition, punctuation, and uppercase usage to explain predictions."
        )

    review = st.text_area("Enter your review", height=150, placeholder="Type or paste a product/service review here...")
    col1, col2 = st.columns([1, 1])
    with col1:
        predict_btn = st.button("Analyze Review", type="primary")
    with col2:
        st.caption("Need a model? Run: python train_model.py")

    if predict_btn and review.strip():
        try:
            result = predict_review(review)
        except FileNotFoundError:
            st.error("Model files not found. Please run 'python train_model.py' first.")
            return

        label = result["label_str"]
        confidence = result["confidence"]
        explanation = result["explanation"]

        if label == "Fake":
            st.error(f"Prediction: {label} • Confidence: {confidence}%")
        else:
            st.success(f"Prediction: {label} • Confidence: {confidence}%")

        with st.container(border=True):
            st.subheader("Explanation")
            reasons = explanation.get("reasons", [])
            if reasons:
                st.write("- " + "\n- ".join(reasons))
            else:
                st.write("No specific red flags detected.")

            cols = st.columns(3)
            with cols[0]:
                st.metric("Sentiment (compound)", f"{explanation['sentiment']:.2f}")
            with cols[1]:
                st.metric("Exclamation marks", explanation["patterns"]["num_exclamations"])
            with cols[2]:
                st.metric("Uppercase ratio", explanation["patterns"]["uppercase_ratio"])

            st.write("")
            st.caption("Top token contributions to 'Fake' class")
            render_feature_importance_chart(explanation.get("top_token_contributions", []))

            st.write("")
            st.caption("Suspicious words highlighted")
            highlighted = highlight_suspicious_words(review, explanation.get("top_token_contributions", []))
            st.markdown(highlighted, unsafe_allow_html=True)

    st.divider()
    st.subheader("Train or Retrain the Model")
    st.caption("Optionally upload a CSV with columns text,label (0=real,1=fake)")
    uploaded = st.file_uploader("Upload dataset CSV (optional)", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        if not {"text", "label"}.issubset(df.columns):
            st.warning("CSV must contain 'text' and 'label' columns.")
        else:
            data_path = os.path.join("data", "reviews.csv")
            os.makedirs("data", exist_ok=True)
            df.to_csv(data_path, index=False)
            st.success("Saved uploaded dataset. Run training below.")

    if st.button("Run Training", help="Uses uploaded CSV or synthetic data"):
        with st.spinner("Training model (this takes ~10-30s on first run)..."):
            import train_model as tm
            metrics = tm.train_and_save()
        st.success("Training finished and model saved.")
        st.json(metrics)


if __name__ == "__main__":
    main()


