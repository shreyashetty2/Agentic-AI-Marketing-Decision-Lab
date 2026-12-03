"""Campaign Uplift: who does mailing actually change? Filter the households the model scored, see who is worth
mailing and who is not, check whether the scores hold up against what really happened, and price a mailing.
Every number comes from the Lab's clean table (src/decision/table.py) or the agents' own outputs."""
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.charts import AXIS, _natural_key, bar, feature_importance_chart, heatmap  # noqa: E402
from lib.data import (load_campaign_names, load_campaign_products, load_lab_table, load_predictions, load_product_redemption_summary,  # noqa: E402
                      headline, load_run_summary, load_sure_things, load_sure_things_households, step, verdict)
from decision.uplift_view import SEGMENTS, accuracy_by_bin, observed_by_group, segment, what_if  # noqa: E402  (lib.data puts src on the path)
from lib.style import ACCENT, AMBER, BLUE, INK_MUTED, RED, bars, explainer, hero, kpis, note, section, status_badge, without_code  # noqa: E402

SEG_COLORS = {"Persuadable": ACCENT, "Sure thing": AMBER, "Sleeping dog": RED, "Low response": "#b7c2bb"}
SEG_HELP = {
    "Persuadable": "Most likely to respond to mailing. Worth testing first.",
    "Sure thing": "Likely to buy without the coupon. Mailing is probably wasted.",
    "Sleeping dog": "Mailing may do harm (the score is below zero). Leave alone.",
    "Low response": "Small effect either way. Mail only if it costs almost nothing.",
}
TRAITS = {"Homeowner status": "homeowner_desc", "Kids": "kid_category_desc", "Age group": "classification_1",
          "Group X/Y/Z": "classification_2", "Level (1-12)": "classification_3", "Count (1-5+)": "classification_4",
          "Group (1-6)": "classification_5", "Campaign type": "campaign_type", "Campaign": "campaign"}
NO_RECORD = "No record"
KEY = ["household_key", "campaign"]

hero("Campaign Uplift", "Who does a mailer actually change? Find the households worth mailing, the ones who would "
     "have bought anyway, and the ones better left alone.", eyebrow="Tool 3 of 3",
     chips=("Persuadables", "Sure things", "Filters", "Budget what-if"))
explainer(3)

summary = load_run_summary()
modeling, evaluation = step(summary, "modeling", 3), step(summary, "evaluation", 3)
facts = evaluation["facts"]


@st.cache_data(ttl=300)
def scored() -> pd.DataFrame:
    """Every household-campaign Model 3 scored, with the weights the honest check needs, blanks made readable."""
    t = load_lab_table()
    t = t[t["uplift"].notna()].copy()
    extra = load_predictions(3)[[*KEY, "ipw_weight", "in_overlap"]]
    t = t.merge(extra, on=KEY, how="left", validate="one_to_one")
    for col in ("homeowner_desc", "kid_category_desc", "classification_1", "classification_2", "classification_3",
                "classification_4", "classification_5"):
        t[col] = t[col].fillna(NO_RECORD)
    return t


data = scored()
u_default_high = round(float(data["uplift"].quantile(0.75)) * 100, 1)

with st.container(border=True):
    a, b = st.columns([4, 1])
    a.markdown(f"**In use:** a model that compares similar mailed and unmailed households, trained on "
               f"{modeling['trained_on']['campaigns']} finished campaigns. Checked against what really happened: "
               f"{headline(facts['current_score'])} extra buyers per 100 mailed compared with mailing at random "
               f"({verdict(facts['vs_simple_rule'])}).")
    with a.expander("Under the hood"):
        st.caption(f"Model in use: {modeling['current_model']}. Score: {facts['current_score']}. "
                   f"Vs. mailing at random: {facts['vs_simple_rule']}.")
    b.markdown(status_badge(evaluation["verdict"]), unsafe_allow_html=True)
    if evaluation["verdict"] != "approve":
        note("The automatic checks could not settle this one: mailed and unmailed households are not alike enough to "
             "be sure the scores reflect cause and effect. Use them to <b>rank and explore</b>, and let a person "
             "decide before spending money on them.", warn=True)

def _money(x: float) -> str:
    """Dollars with the minus sign first: -$782, not $-782."""
    return f"-${abs(x):,.0f}" if round(x) < 0 else f"${x:,.0f}"


def _share(n: int, total: int) -> str:
    """A share as a percent, but "<1%" rather than "0%" when some are there."""
    return "<1%" if 0 < n / total < 0.005 else f"{n / total:.0%}"


# ---------------------------------------------------------------- filters
section("Filter the households", "Everything below updates with these. Leave a box empty to include everyone.")


def reset_filters() -> None:
    for k in [k for k in st.session_state if k.startswith("u3_")]:
        del st.session_state[k]


with st.container(border=True):
    c1, c2, c3 = st.columns([2, 1, 1.4])
    names = load_campaign_names()
    campaigns = c1.multiselect("Campaign", sorted(data["campaign"].unique().tolist()), key="u3_campaign", placeholder="All campaigns",
                               format_func=lambda c: names.get(c, c))
    types = c2.multiselect("Campaign type", sorted(data["campaign_type"].unique()), key="u3_type", placeholder="All types")
    mailing = c3.radio("Was the household mailed?", ["Everyone", "Mailed", "Not mailed"], horizontal=True, key="u3_mail",
                       help="Uplift is scored for everyone: for unmailed households it is the effect mailing would have had.")
    d1, d2, d3 = st.columns(3)
    homeowner = d1.multiselect("Homeowner status", sorted(data["homeowner_desc"].unique()), key="u3_home", placeholder="Any")
    kids = d2.multiselect("Kids", sorted(data["kid_category_desc"].unique(), key=_natural_key), key="u3_kids", placeholder="Any")
    ages = d3.multiselect("Age group (real ages hidden in the data)", sorted(data["classification_1"].unique(), key=_natural_key),
                          key="u3_age", placeholder="Any")
    e1, e2, e3 = st.columns(3)
    lo, hi = float(np.floor(data["uplift"].min() * 100)), float(np.ceil(data["uplift"].max() * 100))
    u_range = e1.slider("Uplift (extra buyers per 100 mailed)", lo, hi, (lo, hi), step=0.5, key="u3_uplift",
                        help="Positive: mailing helps. Negative: mailing may backfire.")
    s_range = e2.slider("Chance they would buy anyway (%)", 0, 100, (0, 100), key="u3_sure",
                        help="From the sure-things classifier, scored only for mailed households in the latest campaigns. "
                             "Moving this hides households with no score.")
    ids_text = e3.text_input("Household numbers (comma separated)", key="u3_ids", placeholder="e.g. 323, 1042")
    with st.expander("More filters and what counts as a persuadable or sure thing"):
        f1, f2, f3, f4 = st.columns(4)
        c2v = f1.multiselect("Group X/Y/Z", sorted(data["classification_2"].unique()), key="u3_c2", placeholder="Any")
        c3v = f2.multiselect("Level (1-12)", sorted(data["classification_3"].unique(), key=_natural_key), key="u3_c3", placeholder="Any")
        c4v = f3.multiselect("Count (1-5+)", sorted(data["classification_4"].unique(), key=_natural_key), key="u3_c4", placeholder="Any")
        c5v = f4.multiselect("Group (1-6)", sorted(data["classification_5"].unique(), key=_natural_key), key="u3_c5", placeholder="Any")
        g1, g2, g3, g4 = st.columns(4)
        bought = g1.radio("Bought the campaign's products?", ["Any", "Yes", "No"], horizontal=True, key="u3_bought",
                          help="What really happened in that campaign.")
        redeemed = g2.radio("Redeemed the coupon?", ["Any", "Yes", "No"], horizontal=True, key="u3_redeemed",
                            help="Only known for mailed households.")
        u_high = g3.slider("Persuadable if uplift is at least (per 100)", 0.0, 30.0, min(30.0, u_default_high), step=0.5,
                           key="u3_uhigh", help="Starts at the top quarter of all scored households.")
        s_high = g4.slider("Sure thing if chance is at least (%)", 30, 95, 55, key="u3_shigh",
                           help="Sure things are households likely to buy without the coupon.")
        segs = st.multiselect("Show only these segments", list(SEGMENTS), key="u3_segs", placeholder="All segments")
    st.button("Reset all filters", on_click=reset_filters)

d = data.copy()
d["segment"] = segment(d, u_high / 100, s_high / 100)
if campaigns:
    d = d[d["campaign"].isin(campaigns)]
if types:
    d = d[d["campaign_type"].isin(types)]
if mailing != "Everyone":
    d = d[d["mailed"] == (mailing == "Mailed")]
for col, chosen in (("homeowner_desc", homeowner), ("kid_category_desc", kids), ("classification_1", ages),
                    ("classification_2", c2v), ("classification_3", c3v), ("classification_4", c4v), ("classification_5", c5v),
                    ("segment", segs)):
    if chosen:
        d = d[d[col].isin(chosen)]
d = d[(d["uplift"] * 100).between(*u_range)]
if s_range != (0, 100):
    d = d[(d["buy_anyway"] * 100).between(*s_range)]
for flag, col in ((bought, "bought"), (redeemed, "redeemed")):
    if flag != "Any":
        d = d[d[col] == (1.0 if flag == "Yes" else 0.0)]
if ids_text.strip():
    wanted = {int(x) for x in ids_text.replace(" ", "").split(",") if x.isdigit()}
    d = d[d["household_key"].isin(wanted)]

if d.empty:
    st.warning("No households match all of these filters. Widen one of them, or reset.")
    st.stop()
st.caption(f"**{len(d):,}** household-campaign rows in view, out of {len(data):,} scored "
           f"({d['household_key'].nunique():,} different households, {d['campaign'].nunique()} campaigns).")

tab_who, tab_works, tab_seg, tab_sure, tab_budget, tab_prod = st.tabs(
    ["Who to mail", "Does it work?", "Segments", "Sure things", "Budget what-if", "Products"])

# ---------------------------------------------------------------- who to mail
with tab_who:
    counts = d["segment"].value_counts()
    scored_sure = int(d["buy_anyway"].notna().sum())
    kpis([("In view", f"{len(d):,}", "household-campaign rows"),
          ("Average uplift", f"{d['uplift'].mean() * 100:+.1f}", "extra buyers per 100: the model's own estimate, not the checked score above"),
          ("Persuadables", f"{counts.get('Persuadable', 0):,}", f"{counts.get('Persuadable', 0) / len(d):.0%} of the view: worth testing first"),
          ("Sure things", f"{counts.get('Sure thing', 0):,}", f"of {scored_sure:,} with a score: likely wasted sends"),
          ("Sleeping dogs", f"{counts.get('Sleeping dog', 0):,}", "mailing may backfire: leave out")])
    left, right = st.columns([1, 1.2])
    with left:
        with st.container(border=True):
            st.markdown("**Who is in the view**")
            bars([(s, 100 * counts.get(s, 0) / len(d), _share(counts.get(s, 0), len(d))) for s in SEGMENTS])
            for s in SEGMENTS:
                st.caption(f"**{s}:** {SEG_HELP[s]}")
    with right:
        with st.container(border=True):
            st.markdown("**How uplift is spread**")
            hist = pd.DataFrame({"uplift": d["uplift"] * 100})
            chart = alt.Chart(hist).mark_bar(color=ACCENT, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                x=alt.X("uplift:Q", bin=alt.Bin(maxbins=30), title="Uplift (extra buyers per 100 mailed)", axis=AXIS),
                y=alt.Y("count()", title=None, axis=AXIS), tooltip=[alt.Tooltip("count()", title="Households")]).properties(height=250)
            st.altair_chart(chart.configure_view(strokeWidth=0), use_container_width=True)
            st.caption("Right of zero: mailing helps. Left of zero: mailing may backfire.")
    st.subheader("The households, best first")
    ranked = d.sort_values("uplift", ascending=False)
    show = ranked.assign(**{"Uplift (per 100)": (ranked["uplift"] * 100).round(1),
                            "Would buy anyway (%)": (ranked["buy_anyway"] * 100).round(0),
                            "Mailed": np.where(ranked["mailed"], "Yes", "No")}).rename(columns={
        "household_key": "Household", "campaign": "Campaign", "campaign_type": "Type", "segment": "Segment",
        "profile": "Who", "homeowner_desc": "Homeowner", "kid_category_desc": "Kids", "classification_1": "Age group"})
    show["Campaign"] = show["Campaign"].map(lambda c: names.get(c, c))
    cols = ["Who", "Campaign", "Type", "Segment", "Uplift (per 100)", "Would buy anyway (%)", "Mailed", "Homeowner", "Kids", "Age group",
            "Household"]
    top_n = st.slider("How many to show", 10, 200, 25, step=5, key="u3_topn")
    st.dataframe(show[cols].head(top_n), hide_index=True, use_container_width=True, column_config={
        "Uplift (per 100)": st.column_config.NumberColumn(format="%.1f"),
        "Would buy anyway (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%")})
    st.download_button(f"Download all {len(show):,} rows (CSV)", show[cols].to_csv(index=False),
                       file_name="campaign_uplift_households.csv", mime="text/csv")

# ---------------------------------------------------------------- does it work
with tab_works:
    st.markdown("**Does a higher score really mean mailing helped more?** Households are split into five equal groups by "
                "predicted uplift. In each group we compare how often mailed and unmailed households really bought, "
                "weighting both so they are comparable.")
    check = observed_by_group(d, groups=5)
    if check.empty:
        st.info("Not enough households in this view to check against what happened. Widen the filters.")
    else:
        long = pd.DataFrame({"Group": [f"{g}" for g in check["group"]] * 2,
                             "Kind": ["What really happened"] * len(check) + ["What the model predicted"] * len(check),
                             "Extra buyers per 100": list(check["observed"] * 100) + list(check["predicted"] * 100)})
        base = alt.Chart(long).encode(x=alt.X("Group:N", title="Predicted uplift group (1 = lowest, 5 = highest)", axis=alt.Axis(labelAngle=0, domain=False, labelColor=INK_MUTED)))
        bars_ = base.transform_filter(alt.datum.Kind == "What really happened").mark_bar(color=ACCENT, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=42).encode(
            y=alt.Y("Extra buyers per 100:Q", axis=AXIS), tooltip=["Group", "Extra buyers per 100"])
        line = base.transform_filter(alt.datum.Kind == "What the model predicted").mark_line(color=BLUE, point=alt.OverlayMarkDef(color=BLUE, size=70), strokeWidth=3).encode(
            y="Extra buyers per 100:Q", tooltip=["Group", "Extra buyers per 100"])
        st.altair_chart(alt.layer(bars_, line).properties(height=300).configure_view(strokeWidth=0), use_container_width=True)
        st.caption("Green bars: how much more often mailed households bought, per 100, in each group. Blue line: what the model predicted. "
                   "If the model works, the bars climb from left to right and sit near the line.")
        low, high = check.iloc[0]["observed"] * 100, check.iloc[-1]["observed"] * 100
        small = (check[["mailed_n", "unmailed_n"]].min().min() < 30)
        gap = high - low
        if gap >= 3:
            note(f"The highest-scored group did clearly better than the lowest ({high:+.1f} vs {low:+.1f} per 100), the right direction. "
                 + ("Some groups here are small, so each bar is noisy." if small else ""), warn=small)
        elif gap <= -3:
            note(f"The highest-scored group did <b>worse</b> than the lowest ({high:+.1f} vs {low:+.1f} per 100). In this view the scores "
                 "rank households the wrong way round.", warn=True)
        else:
            note(f"The highest- and lowest-scored groups look about the same ({high:+.1f} vs {low:+.1f} per 100). In this view the scores "
                 "do not separate who mailing helps from who it does not, which fits the checks asking a person to judge.", warn=True)
        with st.expander("The numbers behind each group"):
            st.dataframe(check.assign(predicted=(check["predicted"] * 100).round(1), observed=(check["observed"] * 100).round(1),
                                      mailed_buy_rate=(check["mailed_buy_rate"] * 100).round(1),
                                      unmailed_buy_rate=(check["unmailed_buy_rate"] * 100).round(1)).rename(columns={
                "group": "Group", "predicted": "Predicted (per 100)", "observed": "Observed (per 100)", "mailed_buy_rate": "Mailed bought (%)",
                "unmailed_buy_rate": "Unmailed bought (%)", "mailed_n": "Mailed households", "unmailed_n": "Unmailed households"}),
                hide_index=True, use_container_width=True)
    st.markdown("**The team's official check** (all campaigns, not just this view)")
    st.markdown(f"Score: {facts['current_score']}  \nVs. mailing at random: {facts['vs_simple_rule']}")
    st.caption(without_code(evaluation.get("handled")))

# ---------------------------------------------------------------- segments
with tab_seg:
    st.markdown("**Which kinds of households respond?** Pick a trait and a measure.")
    s1, s2, s3 = st.columns([1.3, 1.3, 1])
    trait_label = s1.selectbox("Group households by", list(TRAITS), key="u3_trait")
    measure = s2.selectbox("Show", ["Average uplift (per 100)", "Share who are persuadable", "Share who are sure things",
                                    "Average chance of buying anyway (%)"], key="u3_measure")
    min_n = s3.number_input("Smallest group to show", 5, 500, 30, step=5, key="u3_minn")
    col = TRAITS[trait_label]
    g = d.groupby(col).agg(rows=("uplift", "size"), uplift=("uplift", "mean"), persuadable=("segment", lambda s: (s == "Persuadable").mean()),
                           sure=("segment", lambda s: (s == "Sure thing").mean()), anyway=("buy_anyway", "mean")).reset_index()
    g = g[g["rows"] >= min_n]
    value = {"Average uplift (per 100)": ("uplift", 100, ".1f"), "Share who are persuadable": ("persuadable", 100, ".0f"),
             "Share who are sure things": ("sure", 100, ".0f"), "Average chance of buying anyway (%)": ("anyway", 100, ".0f")}[measure]
    g["value"] = g[value[0]] * value[1]
    g = g.dropna(subset=["value"])
    if g.empty:
        st.info("No group is big enough with a score here. Lower the smallest group, or widen the filters.")
    else:
        g[col] = g[col].astype(str)
        order = sorted(g[col].unique(), key=_natural_key)
        bar(g.rename(columns={col: trait_label}), trait_label, "value", sort=order, y_title=measure, height=300,
            tooltip=[trait_label, alt.Tooltip("value:Q", title=measure, format=value[2]), alt.Tooltip("rows:Q", title="Rows")])
        st.caption("Each bar is the average over the households in that group, with at least "
                   f"{min_n} rows. Households with no demographic record sit in their own bar.")
    st.markdown("**Two traits together** (average uplift per 100)")
    h1, h2 = st.columns(2)
    ycol = TRAITS[h1.selectbox("Rows", list(TRAITS), index=2, key="u3_hy")]
    xcol = TRAITS[h2.selectbox("Columns", list(TRAITS), index=1, key="u3_hx")]
    if xcol != ycol:
        cell = d.groupby([ycol, xcol]).agg(rows=("uplift", "size"), uplift=("uplift", "mean")).reset_index()
        cell = cell[cell["rows"] >= 20].assign(uplift=lambda x: x["uplift"] * 100)
        cell[[xcol, ycol]] = cell[[xcol, ycol]].astype(str)
        if cell.empty:
            st.info("No combination has 20 or more rows. Widen the filters.")
        else:
            heatmap(cell, xcol, ycol, "uplift", x_order=sorted(cell[xcol].unique(), key=_natural_key),
                    y_order=sorted(cell[ycol].unique(), key=_natural_key), height=40 * cell[ycol].nunique() + 70,
                    tooltip=[xcol, ycol, alt.Tooltip("uplift:Q", format=".1f", title="Uplift per 100"), alt.Tooltip("rows:Q", title="Rows")], value_format=".1f")
            st.caption("Darker green: higher average uplift. Combinations with fewer than 20 rows are left out.")

# ---------------------------------------------------------------- sure things
with tab_sure:
    sure = load_sure_things()
    st.markdown("**Sure things** are mailed households likely to buy the campaign's products without the coupon. Mailing them is "
                "probably a wasted send. A separate classifier scores them, trained only on households that were mailed.")
    kpis([("Accuracy score (AUC)", f"{sure['auc']:.2f}", "0.5 is a coin flip, 1.0 is perfect"),
          ("Top fifth is right", f"{sure['top_fifth_rate']:.1%}", "of the households it is surest about"),
          ("Base rate", f"{sure['base_rate']:.1%}", "of all mailed households buy anyway"),
          ("Households scored", f"{sure['n_test']:,}", "held-out, latest campaigns")])
    hh = load_sure_things_households()
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Does a higher score mean they really buy anyway?**")
            acc = accuracy_by_bin(hh, 5)
            if acc.empty:
                st.caption("The per-household file is not available.")
            else:
                long = pd.DataFrame({"Fifth": acc["bin"].astype(str).tolist() * 2, "Kind": ["Actually bought anyway"] * len(acc) + ["Predicted"] * len(acc),
                                     "Share": list(acc["actual"] * 100) + list(acc["predicted"] * 100)})
                chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
                    x=alt.X("Fifth:N", title="Predicted chance, lowest fifth to highest", axis=AXIS),
                    xOffset="Kind:N", y=alt.Y("Share:Q", title="%", axis=AXIS),
                    color=alt.Color("Kind:N", scale=alt.Scale(range=[ACCENT, BLUE]), legend=alt.Legend(orient="bottom", title=None)),
                    tooltip=["Fifth", "Kind", alt.Tooltip("Share:Q", format=".0f")]).properties(height=270)
                st.altair_chart(chart.configure_view(strokeWidth=0), use_container_width=True)
                st.caption("Bars should climb left to right, and the two colours should sit close together.")
    with right:
        with st.container(border=True):
            st.markdown("**What it relies on most**")
            feature_importance_chart(sure["top_features"])
    both = d.dropna(subset=["buy_anyway"])
    st.markdown("**Persuadable or sure thing?** Each dot is a mailed household with both scores.")
    if both.empty:
        st.info("None of the households in this view have a sure-thing score. That score exists for mailed households in "
                "campaigns 17, 19, 20 and 21. Loosen the campaign or mailing filters.")
    else:
        sample = both.sample(min(len(both), 2500), random_state=0).assign(uplift_100=lambda x: x["uplift"] * 100, anyway=lambda x: x["buy_anyway"] * 100)
        pts = alt.Chart(sample).mark_circle(size=55, opacity=0.65).encode(
            x=alt.X("uplift_100:Q", title="Uplift (extra buyers per 100 mailed)", axis=AXIS),
            y=alt.Y("anyway:Q", title="Chance they buy anyway (%)", axis=AXIS),
            color=alt.Color("segment:N", scale=alt.Scale(domain=list(SEG_COLORS), range=list(SEG_COLORS.values())),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["household_key", "campaign", "segment", alt.Tooltip("uplift_100:Q", format=".1f"), alt.Tooltip("anyway:Q", format=".0f")])
        rules = alt.Chart(pd.DataFrame({"y": [s_high], "x": [u_high]}))
        layer = alt.layer(pts, rules.mark_rule(color=INK_MUTED, strokeDash=[5, 5]).encode(y="y:Q"),
                          rules.mark_rule(color=INK_MUTED, strokeDash=[5, 5]).encode(x="x:Q")).properties(height=360)
        st.altair_chart(layer.configure_view(strokeWidth=0), use_container_width=True)
        st.caption("Top left: high chance of buying anyway but little uplift (sure things). Bottom right: low chance of buying "
                   "anyway and high uplift (persuadables). The dashed lines are the thresholds in 'More filters'.")
        st.markdown("**Households to take off the mailing list** (most likely to buy anyway)")
        drop = both.sort_values("buy_anyway", ascending=False).assign(**{"Would buy anyway (%)": lambda x: (x["buy_anyway"] * 100).round(0),
                                                                        "Uplift (per 100)": lambda x: (x["uplift"] * 100).round(1)})
        drop = drop.assign(campaign=drop["campaign"].map(lambda c: names.get(c, c)))
        st.dataframe(drop[["profile", "campaign", "Would buy anyway (%)", "Uplift (per 100)", "segment", "household_key"]].rename(columns={
            "profile": "Who", "household_key": "Household", "campaign": "Campaign", "segment": "Segment"}).head(25), hide_index=True, use_container_width=True,
            column_config={"Would buy anyway (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%")})
        st.download_button(f"Download all {len(drop):,} (CSV)", drop[["household_key", "profile", "campaign", "Would buy anyway (%)", "Uplift (per 100)"]].to_csv(index=False),
                           file_name="sure_things.csv", mime="text/csv")

# ---------------------------------------------------------------- budget
with tab_budget:
    st.markdown("**What if we mailed the best households only?** Set your own costs. Money figures are your assumptions, "
                "not something the data knows.")
    b1, b2, b3, b4 = st.columns(4)
    cost = b1.number_input("Cost to mail one household ($)", 0.0, 50.0, 0.75, step=0.05, key="u3_cost")
    profit = b2.number_input("Profit from one extra buyer ($)", 0.0, 500.0, 10.0, step=1.0, key="u3_profit")
    share = b3.slider("Mail the top (%) by uplift", 5, 100, 30, step=5, key="u3_share") / 100
    skip = b4.checkbox("Leave out sure things", value=True, key="u3_skip", help="Drops households at or above the sure-thing threshold first.")
    r = what_if(d, share, cost, profit, skip, s_high / 100)
    kpis([("Households to mail", f"{r['mailed']:,}", f"top {share:.0%} of the view" + (", sure things left out" if skip else "")),
          ("Extra buyers expected", f"{r['extra_buyers']:.0f}", f"vs {r['random_extra_buyers']:.0f} mailing the same number at random"),
          ("Mailing cost", f"${r['cost']:,.0f}", f"${cost:.2f} each"),
          ("Net result", _money(r["net"]), f"vs {_money(r['random_net'])} at random")])
    grid = pd.DataFrame([{"Share mailed (%)": s * 100, **what_if(d, s, cost, profit, skip, s_high / 100)} for s in np.arange(0.05, 1.0001, 0.05)])
    line = alt.Chart(grid).mark_line(color=ACCENT, strokeWidth=3, point=alt.OverlayMarkDef(color=ACCENT)).encode(
        x=alt.X("Share mailed (%):Q", axis=AXIS), y=alt.Y("net:Q", title="Net result ($)", axis=AXIS),
        tooltip=["Share mailed (%)", alt.Tooltip("net:Q", format=",.0f"), alt.Tooltip("extra_buyers:Q", format=".0f")])
    rnd = alt.Chart(grid).mark_line(color=INK_MUTED, strokeDash=[6, 4]).encode(x="Share mailed (%):Q", y="random_net:Q")
    st.altair_chart(alt.layer(line, rnd).properties(height=300).configure_view(strokeWidth=0), use_container_width=True)
    st.caption("Green: mail the best households first. Dashed grey: mail the same number at random. Where green peaks is the "
               "best share to mail under your costs. Extra buyers are the model's estimate and carry the caution at the top of the page.")

# ---------------------------------------------------------------- products
with tab_prod:
    st.markdown("**What the campaigns in view offer, and what people buy without the coupon.**")
    in_view = sorted(d["campaign"].unique().tolist())
    cp = load_campaign_products()
    cp = cp[cp["campaign"].isin(in_view)]
    p1, p2 = st.columns(2)
    with p1:
        with st.container(border=True):
            st.markdown("**Coupon categories on offer** (products per category)")
            if cp.empty:
                st.caption("No product list for these campaigns.")
            else:
                top = cp.groupby("commodity").size().rename("products").reset_index().nlargest(12, "products")
                bar(top, "commodity", "products", horizontal=True, height=330, tooltip=["commodity", "products"], y_format=",d")
    with p2:
        with st.container(border=True):
            st.markdown("**Products bought without the coupon**")
            ps = load_product_redemption_summary()
            min_buy = st.slider("At least this many mailed buyers", 5, 100, 15, key="u3_minbuy")
            ps = ps[ps["n_treated_bought"] >= min_buy].nlargest(15, "pct_without_redemption")
            st.dataframe(ps.rename(columns={"commodity_desc": "Category", "sub_commodity_desc": "Product", "brand": "Brand",
                                            "n_treated_bought": "Mailed buyers", "pct_without_redemption": "Bought without coupon (%)"})[
                ["Category", "Product", "Brand", "Mailed buyers", "Bought without coupon (%)"]], hide_index=True, use_container_width=True,
                column_config={"Bought without coupon (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%")})
            st.caption("Across all campaigns, not just the ones in view. Type A product results are illustrations, not individually reliable.")
