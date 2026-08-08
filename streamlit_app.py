"""
streamlit_app.py  
-------------------------------------------
Minimal Streamlit interface for the Clinical Pathway RAG.

Run with:
    streamlit run streamlit_app.py

Kept deliberately simple: one text input, one answer box, an expandable
"show evidence" section. No session state complexity, no extra pages.
"""

import os
import sys
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from rag import ClinicalRAG  # noqa: E402


@st.cache_resource
def load_rag():
    return ClinicalRAG()


st.set_page_config(page_title="Clinical Pathway RAG (Demo)", page_icon="🩺")

st.title("🩺 Clinical Pathway & Treatment Decision RAG")
st.caption(
    "Lightweight demo — educational use only. Not a substitute for professional "
    "medical judgment. Covers only 3 demo conditions: Type 2 Diabetes, "
    "Hypertension, Community-Acquired Pneumonia."
)

mode = st.sidebar.radio(
    "Answer generation mode",
    ["template (no LLM, free)", "groq (free tier)"],
    index=0,
)
mode_key = "template" if mode.startswith("template") else "groq"

# Let the user paste their Groq key directly in the app instead of needing
# to set an environment variable — avoids the "wrong terminal window" trap.
groq_api_key = None
if mode_key == "groq":
    groq_api_key = st.sidebar.text_input(
        "Groq API key",
        type="password",
        help="Get a free key at https://console.groq.com/keys. "
             "Only kept in memory for this session — never saved to disk.",
        placeholder="gsk_...",
    )
    if not groq_api_key:
        st.sidebar.warning("Enter your Groq API key above to use this mode.")

rag = load_rag()

question = st.text_input(
    "Ask a clinical pathway question:",
    placeholder="e.g. Is metformin safe for a patient with renal impairment?",
)

if question:
    with st.spinner("Retrieving evidence..."):
        graph_facts, text_results = rag.retrieve(question)
        answer, prompt = rag.answer(question, mode=mode_key, api_key=groq_api_key)

    st.subheader("Answer")
    st.write(answer)

    with st.expander("Show retrieved evidence (graph facts + text passages)"):
        st.markdown("**Knowledge graph facts:**")
        if graph_facts:
            from graph_retriever import format_fact
            for f in graph_facts:
                st.markdown(format_fact(f))
        else:
            st.markdown("_none matched_")

        st.markdown("**Text passages:**")
        if text_results:
            for chunk, score in text_results:
                st.markdown(f"`{chunk.doc_id}` (score={score:.3f})")
                st.markdown(chunk.text)
        else:
            st.markdown("_none matched_")

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Demo conditions covered:**\n- Type 2 Diabetes (T2DM)\n"
    "- Hypertension\n- Community-Acquired Pneumonia (CAP)"
)