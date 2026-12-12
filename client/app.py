"""Streamlit interface for routing biomedical research titles by topic."""
import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API = os.environ.get("RESEARCH_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Research Topic Classifier")
st.title("Research Topic Classifier")
st.write("Sort an English biomedical paper title into pulmonary fibrosis, heart failure, or type 2 diabetes.")
st.caption("Scope: three research topics. Use the suggested topic as a starting point for review.")

try:
    response = requests.get(f"{API}/examples", timeout=5)
    response.raise_for_status()
    examples = response.json()
except requests.RequestException:
    st.error("The prediction server is unavailable. Start FastAPI using the README instructions.")
    st.stop()

custom = "Enter my own title"
choice = st.selectbox("Start with a held-out paper or your own title", [*examples, custom])
selected = examples.get(choice)
default_title = selected["title"] if selected else ""
title = st.text_area("Paper title", value=default_title, key=f"title_{choice}", max_chars=350)
if selected and title.strip() == default_title:
    st.markdown(f"[Open this paper in PubMed](https://pubmed.ncbi.nlm.nih.gov/{selected['pmid']}/)")

if st.button("Classify title", type="primary"):
    if len(title.strip()) < 10:
        st.warning("Enter a title with at least 10 characters.")
        st.stop()
    try:
        response = requests.post(f"{API}/predict", json={"title": title.strip()}, timeout=5)
        response.raise_for_status()
        result = response.json()
    except requests.RequestException:
        st.error("The server could not classify this title. Check that FastAPI is running and try again.")
        st.stop()

    if result["prediction"] is None:
        st.warning("No title terms matched the model's vocabulary. Review the title manually.")
        st.stop()
    st.subheader(f"Top suggestion · {result['prediction']}")
    if result["limited_evidence"] or result["close_scores"]:
        st.warning("Review manually. The model recognized few terms or its top scores are close.")
    scores = pd.DataFrame(result["scores"])
    chart = alt.Chart(scores).mark_bar(color="#216E78").encode(
        x=alt.X("score:Q", title="Model score", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        y=alt.Y("topic:N", title=None, sort="-x"),
        tooltip=[alt.Tooltip("topic:N", title="Topic"), alt.Tooltip("score:Q", format=".1%")],
    )
    st.altair_chart(chart, width="stretch")
    st.caption(
        f"Top-two score gap: {result['gap']:.1%}. Scores are relative to the three categories. "
        "Their calibration was not verified. Unrelated topics can still receive high scores."
    )
    if selected and title.strip() == default_title:
        st.write(f"Dataset label · {selected['topic']}")
