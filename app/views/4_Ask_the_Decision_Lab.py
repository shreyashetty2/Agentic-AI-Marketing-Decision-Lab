"""A marketer-facing chat over all three models. Gemini reads the question; tested code computes every number."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.chat import credentials_ok  # noqa: E402
from lib.chat_ui import _state, clear, deep_dive_links, submit  # noqa: E402
from lib.style import hero  # noqa: E402

hero("Ask the Decision Lab", "Ask in plain English. Gemini reads the question; the Lab's own tested calculations "
     "produce every number.", eyebrow="Chat", chips=("Who to mail", "Sure things", "New campaigns", "Products"))
col_title, col_clear = st.columns([5, 1])

st.caption(
    "Ask who to mail, what a group of households would do, which products a group redeems coupons on, about one "
    "household or campaign, or how to plan a new campaign by comparing it to similar past ones. Every number is "
    "worked out by the Lab's own tested calculations on the three tools' scores -- Redemption Likelihood, Spend "
    "Forecast and Campaign Uplift -- or comes from the team's own results. If a question is unclear it asks; if the "
    "data can't answer it, it says so instead of guessing. (This data has no real calendar dates, so it can't say "
    "which month or season is best to mail.)"
)

if not credentials_ok():
    st.warning(
        "No Google Cloud credentials found. Run `gcloud auth application-default login` once "
        "(same login used to deploy this project to Cloud Run) and reload this page. Answers run "
        "on Vertex AI (Gemini), billed to this project's own GCP credits."
    )
    st.stop()

_state()
if col_clear.button("Clear", use_container_width=True, disabled=not st.session_state.chat_history):
    clear()
    st.rerun()

for i, turn in enumerate(st.session_state.chat_history):
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn["role"] == "assistant":
            deep_dive_links(i, "full")
            if i in st.session_state.chat_work:
                how, households = st.session_state.chat_work[i]
                if households is not None:
                    st.download_button(f"Download this list ({len(households):,} households)",
                                       households.to_csv(index=False), file_name="decision_lab_list.csv",
                                       mime="text/csv", key=f"download_{i}")
                with st.expander("How this was worked out"):
                    st.text(how)

examples = [
    "Which 50 households are most likely to use the coupon in campaign 16?",
    "What percent of coupons actually get redeemed?",
    "Which products do people buy without using the coupon?",
    "What does campaign Type A mean?",
    "Which households would buy anyway in campaign 17?",
    "We are planning a new Type B campaign, who should we target and who should we avoid?",
]
if not st.session_state.chat_history:
    st.caption("Try asking:")
    for row in (examples[:3], examples[3:]):
        for col, ex in zip(st.columns(3), row):
            if col.button(ex, use_container_width=True):
                st.session_state.pending = ex
                st.rerun()

question = st.chat_input("Ask about who to mail, a group of households, or a product...") \
    or st.session_state.pop("pending", None)
if question:
    with st.spinner("Working it out..."):
        submit(question)
    # A fresh rerun, not just appending in place: the Clear button's `disabled` state and the examples'
    # visibility above are already drawn by the time this runs, so without it they would show stale state.
    st.rerun()
