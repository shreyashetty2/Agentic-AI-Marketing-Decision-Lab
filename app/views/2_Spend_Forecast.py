"""Spend Forecast: how much a household that uses the coupon is forecast to spend on the campaign's products."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.charts import population_breakdown, score_histogram  # noqa: E402
from lib.data import (headline, load_campaign_names, load_predictions, load_run_summary, step, verdict,  # noqa: E402
                      with_demographics, with_profiles)
from lib.style import explainer, hero  # noqa: E402

hero("Spend Forecast", "What will a household spend if it uses the coupon? Forecast the dollars it spends on the campaign's "
     "products, and see who spends most.", eyebrow="Tool 2 of 3", chips=("Dollar forecast", "By segment"))
explainer(2)

summary = load_run_summary()
modeling, evaluation = step(summary, "modeling", 2), step(summary, "evaluation", 2)
facts = evaluation["facts"]

gain = headline(facts["vs_simple_rule"])
st.write(f"**How far to trust it:** the forecast is off by about {headline(facts['current_score'])} per household, "
         f"{gain.lstrip('+-')} {'worse' if gain.startswith('-') else 'better'} than assuming each household spends "
         f"its usual amount on these products ({verdict(facts['vs_simple_rule'])}).")
with st.expander("Under the hood"):
    st.caption(f"Model in use: {modeling['current_model']}, trained on {modeling['trained_on']['campaigns']} finished "
               f"campaigns. Score: {facts['current_score']}. Vs. the simple rule of guessing the household's "
               f"usual spend: {facts['vs_simple_rule']}.")

preds = with_demographics(load_predictions(2))
names = load_campaign_names()
campaign = st.selectbox("Campaign", ["All campaigns"] + sorted(preds["campaign"].unique().tolist()),
                        format_func=lambda c: names.get(c, c))
view = preds if campaign == "All campaigns" else preds[preds["campaign"] == campaign]

with st.container(border=True):
    st.subheader(f"{len(view):,} households that used the coupon, in view")
    col1, col2 = st.columns([1, 2])
    with col1:
        st.caption("Forecast spend ($)")
        score_histogram(view, "score")
    with col2:
        st.caption("Highest forecast spend")
        top = with_profiles(view.nlargest(20, "score")[["household_key", "campaign", "score"]])
        st.dataframe(pd.DataFrame({"Who": top["profile"], "Campaign": top["campaign"].map(lambda c: names.get(c, c)),
                                   "Forecast spend if they redeem ($)": top["score"].round(2),
                                   "Household": top["household_key"]}), hide_index=True, use_container_width=True)

with st.container(border=True):
    st.subheader("By population segment")
    population_breakdown(view, "score", "forecast spend ($)")
