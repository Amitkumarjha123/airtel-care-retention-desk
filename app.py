"""Part E4: the care console. Run it locally with: streamlit run app.py"""
import json

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import ROOT, answer, build_store


@st.cache_resource
def load_assistant():
    """Read the chosen configuration and build its chunk store once, not on every click."""
    choice = json.loads((ROOT / "outputs" / "rag_choice.json").read_text(encoding="utf-8"))
    return choice, build_store(choice["strategy"])


choice, store = load_assistant()
if "history" not in st.session_state:
    st.session_state.history = []

st.title("Airtel care desk")
question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = "Blocked: %s" % decision
        st.warning(outcome)
    else:
        outcome = answer(question, store, choice["k"], choice["threshold"])
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)
    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.markdown("### History")
for entry in reversed(st.session_state.history):
    st.sidebar.divider()
    st.sidebar.markdown("**%s**\n\n%s" % (entry["question"], entry["outcome"]))
