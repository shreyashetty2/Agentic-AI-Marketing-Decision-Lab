"""Compare Campaigns: the three tools together, one row per campaign. Mail the top share of each campaign's list
and see the expected redemptions, expected revenue and extra buyers, next to what really happened."""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.charts import AXIS  # noqa: E402
from lib.data import load_campaign_names, load_lab_table, load_run_summary, step  # noqa: E402
from decision.uplift_view import campaign_summary  # noqa: E402  (lib.data puts src on the path)
from lib.style import ACCENT, AMBER, BLUE, INK_MUTED, bars, hero, kpis, note, section  # noqa: E402

TYPE_COLORS = {"A": BLUE, "B": ACCENT, "C": AMBER}
METRICS = {
    "Expected revenue ($)": ("expected_revenue", "${:,.0f}", "Chance of redeeming x forecast spend, added up over the list. Before mailing costs, and includes people "
                         "who would have bought anyway"),
    "Expected redemptions": ("expected_redemptions", "{:,.0f}", "Households expected to use the coupon"),
    "Average chance of redeeming": ("avg_redeem_chance", "{:.1%}", "How likely the average household on the list is to redeem"),
    "Expected extra buyers": ("expected_extra_buyers", "{:,.1f}", "Buyers the mailing is estimated to add (uplift); a rough guide"),
}

hero("Compare Campaigns", "The three tools side by side. Pick how deep to mail and see what each past campaign "
     "would have been worth, next to what really happened.", eyebrow="All three tools",
     chips=("Expected revenue", "Redemptions", "Extra buyers", "Type A, B and C"))

table = load_lab_table()
summary = load_run_summary()
verdicts = {m: (step(summary, "evaluation", m) or {}).get("verdict") for m in (1, 2, 3)}

c1, c2, c3 = st.columns([1.2, 1.2, 1.4])
types = c1.multiselect("Campaign type", sorted(table["campaign_type"].unique()), placeholder="All types", key="cmp_type")
metric_label = c2.selectbox("Compare campaigns by", list(METRICS), key="cmp_metric")
share = c3.slider("Mail the top (%) of each list, by chance of redeeming", 5, 100, 100, step=5, key="cmp_share") / 100

view = campaign_summary(table, share)
if types:
    view = view[view["campaign_type"].isin(types)]
if view.empty:
    st.warning("No campaigns match. Widen the filter.")
    st.stop()
col, fmt, blurb = METRICS[metric_label]

has_spend = view["expected_revenue"].notna().any()
kpis([("Campaigns", f"{len(view)}", "with scores from the latest run"),
      ("Households mailed", f"{int(view['mailed'].sum()):,}", f"top {share:.0%} of each list"),
      ("Expected redemptions", f"{view['expected_redemptions'].sum():,.0f}", f"{view['actual_redemptions'].sum():,.0f} really happened"),
      ("Expected revenue", f"${view['expected_revenue'].sum():,.0f}" if has_spend else "n/a", "Types B and C only; Spend Forecast skips Type A")])
if verdicts.get(2) != "approve" or verdicts.get(3) != "approve":
    note("Spend Forecast and Campaign Uplift are rough guides the automatic checks could not sign off. Treat dollar and "
         "extra-buyer figures as a way to <b>compare</b> campaigns, not as a forecast to budget against.", warn=True)

section(metric_label, blurb)
names = load_campaign_names()
chart_df = view.dropna(subset=[col]).assign(Campaign=lambda x: x["campaign"].astype(str), Type=lambda x: "Type " + x["campaign_type"],
                                            Name=lambda x: x["campaign"].map(names))
if chart_df.empty:
    st.info("This measure is not available for the campaigns in view (Spend Forecast skips Type A).")
else:
    pct = col == "avg_redeem_chance"
    chart = alt.Chart(chart_df).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
        x=alt.X("Campaign:N", sort=[str(c) for c in sorted(chart_df["campaign"])], title="Campaign", axis=alt.Axis(labelAngle=0, domain=False, labelColor=INK_MUTED)),
        y=alt.Y(f"{col}:Q", title=None, axis=alt.Axis(domain=False, gridColor="#e1e0d9", labelColor=INK_MUTED, format=".0%" if pct else ",.0f")),
        color=alt.Color("Type:N", scale=alt.Scale(domain=[f"Type {t}" for t in TYPE_COLORS], range=list(TYPE_COLORS.values())),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("Name:N", title="Campaign"), alt.Tooltip(f"{col}:Q", title=metric_label, format=".1%" if pct else ",.1f"),
                 alt.Tooltip("mailed:Q", title="Households mailed")]).properties(height=320)
    st.altair_chart(chart.configure_view(strokeWidth=0), use_container_width=True)

left, right = st.columns([1.15, 1])
with left:
    with st.container(border=True):
        st.markdown("**Did the forecast match what happened?**")
        st.caption("Expected vs actual redemptions, whole list, finished campaigns. Close bars mean a trustworthy forecast.")
        full = campaign_summary(table, 1.0)
        full = full[full["campaign_type"].isin(types)] if types else full
        long = pd.concat([full[["campaign", "expected_redemptions"]].rename(columns={"expected_redemptions": "n"}).assign(Kind="Expected"),
                          full[["campaign", "actual_redemptions"]].rename(columns={"actual_redemptions": "n"}).assign(Kind="Actual")])
        long["Campaign"], long["Name"] = long["campaign"].astype(str), long["campaign"].map(names)
        calib = alt.Chart(long.dropna(subset=["n"])).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Campaign:N", sort=[str(c) for c in sorted(full["campaign"])], axis=alt.Axis(labelAngle=0, domain=False, labelColor=INK_MUTED), title=None),
            xOffset="Kind:N", y=alt.Y("n:Q", title=None, axis=AXIS),
            color=alt.Color("Kind:N", scale=alt.Scale(range=[ACCENT, "#b7c2bb"]), legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip("Name:N", title="Campaign"), "Kind", alt.Tooltip("n:Q", format=",.0f")]).properties(height=260)
        st.altair_chart(calib.configure_view(strokeWidth=0), use_container_width=True)
with right:
    with st.container(border=True):
        st.markdown("**Which campaign type gets redeemed most**")
        st.caption("Average chance of redeeming for the list, by campaign Type.")
        by_type = view.groupby("campaign_type").apply(lambda g: (g["avg_redeem_chance"] * g["mailed"]).sum() / g["mailed"].sum(), include_groups=False)
        bars([(f"Type {t}", v * 100, f"{v:.1%}") for t, v in by_type.items()])
        st.caption("Type A mails a large pool of coupons; B and C are small fixed sets. Type A lists are much bigger, "
                   "which is why their expected redemptions look large.")

section("All the numbers", "One row per campaign. Download it for your own analysis.")
show = view.assign(campaign=view["campaign"].map(lambda c: names.get(c, c))).rename(columns={
    "campaign": "Campaign", "campaign_type": "Type", "length_days": "Days", "mailed": "Households", "avg_redeem_chance": "Chance of redeeming",
    "expected_redemptions": "Expected redemptions", "actual_redemptions": "Actual redemptions", "avg_spend_if_redeem": "Spend if redeems ($)",
    "expected_revenue": "Expected revenue ($)", "avg_uplift": "Uplift (per 100)", "expected_extra_buyers": "Expected extra buyers",
    "sure_thing_scored": "With sure-thing score", "avg_buy_anyway": "Chance of buying anyway"})
show["Uplift (per 100)"] = show["Uplift (per 100)"] * 100
st.dataframe(show, hide_index=True, use_container_width=True, column_config={
    "Chance of redeeming": st.column_config.ProgressColumn(min_value=0, max_value=0.5, format="percent"),
    "Chance of buying anyway": st.column_config.NumberColumn(format="percent"),
    "Expected redemptions": st.column_config.NumberColumn(format="%.0f"), "Actual redemptions": st.column_config.NumberColumn(format="%.0f"),
    "Spend if redeems ($)": st.column_config.NumberColumn(format="$%.2f"), "Expected revenue ($)": st.column_config.NumberColumn(format="$%.0f"),
    "Uplift (per 100)": st.column_config.NumberColumn(format="%.1f"), "Expected extra buyers": st.column_config.NumberColumn(format="%.1f")})
st.download_button("Download this table (CSV)", show.to_csv(index=False), file_name="campaign_comparison.csv", mime="text/csv")
st.caption("Only campaigns the tools scored in the latest run appear. Redemption Likelihood and Spend Forecast score mailed "
           "households only. Uplift and sure-thing scores exist for fewer campaigns, so blanks are expected.")
