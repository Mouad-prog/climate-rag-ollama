from __future__ import annotations

import os

import requests
import streamlit as st


API_ASK_URL = os.getenv("RAG_API_ASK_URL", "http://127.0.0.1:8000/ask")
API_HEALTH_URL = os.getenv("RAG_API_HEALTH_URL", "http://127.0.0.1:8000/health")


st.set_page_config(page_title="IPCC RAG Demo", layout="wide")
st.title("IPCC RAG Demo (Ollama + LangChain)")
st.caption("Pose une question sur les rapports IPCC AR6.")

with st.sidebar:
    st.subheader("Configuration")
    st.write(f"API ask endpoint: `{API_ASK_URL}`")
    st.write(f"API health endpoint: `{API_HEALTH_URL}`")
    if st.button("Verifier l'API"):
        try:
            health = requests.get(API_HEALTH_URL, timeout=20)
            health.raise_for_status()
            st.success(health.json())
        except Exception as exc:
            st.error(f"API health check failed: {exc}")

question = st.text_area(
    "Question",
    placeholder="Exemple: Quelles sont les principales causes du rechauffement observe selon l'IPCC ?",
    height=120,
)

if st.button("Envoyer"):
    if not question.strip():
        st.warning("Entre une question avant d'envoyer.")
    else:
        try:
            with st.spinner("Generation en cours..."):
                response = requests.post(
                    API_ASK_URL,
                    json={"question": question.strip()},
                    timeout=240,
                )
            response.raise_for_status()
            data = response.json()
            st.subheader("Reponse")
            st.write(data.get("answer", ""))
            st.subheader("Sources")
            sources = data.get("sources", [])
            if sources:
                st.dataframe(sources, use_container_width=True)
            else:
                st.info("Aucune source retournee.")
        except Exception as exc:
            st.error(f"Erreur API: {exc}")
