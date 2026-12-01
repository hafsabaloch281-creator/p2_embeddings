
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer, util

st.set_page_config(page_title="Semantic Search & Similarity (MiniLM-STSB)", layout="wide")
st.title("Help Article Semantic Search & Similarity")
st.caption("Loaded from Hugging Face Hub: `Ahm-d18/minilm-stsb`")

MODEL_ID = "Ahm-d18/minilm-stsb"


@st.cache_resource
def load_model():
    return SentenceTransformer(MODEL_ID)


with st.spinner("Loading model from Hugging Face Hub..."):
    model = load_model()

tab1, tab2 = st.tabs(["Tab 1: Similarity", "Tab 2: Search"])

# --- Tab 1: Pairwise Cosine Similarity ---
with tab1:
    st.subheader("Sentence Pair Cosine Similarity")
    col1, col2 = st.columns(2)
    with col1:
        sentence_a = st.text_area(
            "Sentence 1",
            value="",
            placeholder="Enter first sentence...",
            height=120,
        )
    with col2:
        sentence_b = st.text_area(
            "Sentence 2",
            value="",
            placeholder="Enter second sentence...",
            height=120,
        )

    if st.button("Calculate Similarity", type="primary"):
        if not sentence_a.strip() or not sentence_b.strip():
            st.warning("Please enter both sentences.")
        else:
            emb_a = model.encode(sentence_a.strip(), convert_to_tensor=True, normalize_embeddings=True)
            emb_b = model.encode(sentence_b.strip(), convert_to_tensor=True, normalize_embeddings=True)
            cos_score = float(util.cos_sim(emb_a, emb_b)[0][0].item())
            st.metric("Cosine Similarity Score", f"{cos_score:.4f}")

# --- Tab 2: Top-3 Semantic Search ---
with tab2:
    st.subheader("Top-3 Closest Sentences Search")
    corpus_input = st.text_area(
        "Paste sentences (one per line)",
        value="",
        placeholder="Paste ~10 sentences here, one per line...",
        height=220,
    )
    query_input = st.text_input(
        "Search Query",
        value="",
        placeholder="Enter your search query...",
    )

    if st.button("Find Top 3", type="primary"):
        sentences = [line.strip() for line in corpus_input.splitlines() if line.strip()]
        if not sentences:
            st.warning("Please paste at least one sentence.")
        elif not query_input.strip():
            st.warning("Please enter a search query.")
        else:
            corpus_embs = model.encode(sentences, convert_to_tensor=True, normalize_embeddings=True)
            query_emb = model.encode(query_input.strip(), convert_to_tensor=True, normalize_embeddings=True)
            scores = util.cos_sim(query_emb, corpus_embs)[0].cpu().numpy()

            top_k = min(3, len(sentences))
            top_idx = np.argsort(-scores)[:top_k]

            results = [
                {
                    "Rank": i + 1,
                    "Cosine Score": round(float(scores[idx]), 4),
                    "Sentence": sentences[idx],
                }
                for i, idx in enumerate(top_idx)
            ]
            st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)
