
import json
import streamlit as st
import pandas as pd
from pathlib import Path

from mock_llm import FALLBACK, REFUSAL, hash_embed
from guards import guard
from rag import (
    create_article_chunks,
    embed_chunks,
    answer_question
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"


st.set_page_config(
    page_title="Airtel Care Console",
    page_icon="📞",
    layout="centered"
)


@st.cache_resource
def load_chunk_store():

    articles = pd.read_csv(DATA / "kb_articles.csv")

    chunks = create_article_chunks(articles)
    embeddings = embed_chunks(chunks)

    with open(OUTPUTS / "rag_choice.json") as f:
        choice = json.load(f)

    return embeddings, choice


def main():

    st.title("Airtel Care Console")

    if "history" not in st.session_state:
        st.session_state.history = []

    chunks, choice = load_chunk_store()

    question = st.text_input(
        "Ask the care desk",
        key="question"
    )

    if st.button("Ask", key="ask"):

        decision = guard(question)

        if decision != "allow":

            outcome = f"Blocked: {decision}"
            st.warning(outcome)

        else:

            question_data = {
                "question": question,
                "embedding": hash_embed(question)
            }

            answer = answer_question(
                question_data,
                chunks,
                k=choice["k"],
                threshold=choice["threshold"]
            )

            if answer == FALLBACK or answer == REFUSAL:
                outcome = answer
                st.error(answer)

            else:
                outcome = answer
                st.success(answer)

        st.session_state.history.append({
            "question": question,
            "outcome": outcome
        })

    st.sidebar.title("Conversation History")

    for item in st.session_state.history:
        st.sidebar.markdown(
            f"**Question:** {item['question']}"
        )

        st.sidebar.markdown(
            f"**Outcome:** {item['outcome']}"
        )

        st.sidebar.divider()


if __name__ == "__main__":
    main()
