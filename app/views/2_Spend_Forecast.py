"""Spend Forecast: how much a mailed household is forecast to spend on the campaign's products."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.charts import population_breakdown, score_histogram  # noqa: E402
from lib.data import load_predictions, load_run_summary, step, with_demographics  # noqa: E402
from lib.style import explainer, hero  # noqa: E402

hero("Spend Forecast", "What is a mailed household worth? Forecast the dollars a household spends on the campaign's "
     "products, and see who spends most.", eyebrow="Tool 2 of 3", chips=("Dollar forecast", "By segment"))
explainer(2)

summary = load_run_summary()
modeling, evaluation = step(summary, "modeling", 2), step(summary, "evaluation", 2)
facts = evaluation["facts"]

st.write(f"**{modeling['current_model']}**, trained on {modeling['trained_on']['campaigns']} finished "
         f"campaigns. Score: {facts['current_score']}. Vs. the simple rule of guessing the household's "
         f"usual spend: {facts['vs_simple_rule']}.")

preds = with_demographics(load_predictions(2))
campaign = st.selectbox("Campaign", ["All campaigns"] + sorted(preds["campaign"].unique().tolist()))
view = preds if campaign == "All campaigns" else preds[preds["campaign"] == campaign]

with st.container(border=True):
    st.subheader(f"{len(view):,} mailed households in view")
    col1, col2 = st.columns([1, 2])
    with col1:
        st.caption("Forecast spend ($)")
        score_histogram(view, "score")
    with col2:
        st.caption("Highest forecast spend")
        top = view.nlargest(20, "score")[["household_key", "campaign", "score"]]
        top["score"] = top["score"].round(2)
        st.dataframe(top, hide_index=True, use_container_width=True)

with st.container(border=True):
    st.subheader("By population segment")
    population_breakdown(view, "score", "forecast spend ($)")
