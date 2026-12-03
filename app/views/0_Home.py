"""Overview: what the Decision Lab is, what the data looks like, and how each of the three tools did, in plain words.
Reads only the Lead Agent's run summary and the team's own data files; nothing here is calculated by the page."""
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.data import MODEL_BLURBS, MODEL_NAMES, load_dataset_facts, load_run_summary, step, verdict  # noqa: E402
from lib.nav import PAGES  # noqa: E402
from lib.style import bars, explainer, flow, hero, kpis, note, section, status_badge, without_code  # noqa: E402

QUESTIONS = {1: "Who will use the coupon?", 2: "What will a household spend if it uses the coupon?", 3: "Does mailing change anything?"}
PLAIN = {
    1: "Ranks households by their chance of redeeming, so you can mail the likeliest first.",
    2: "Forecasts the dollars a household spends on the campaign's products if it uses the coupon.",
    3: "Estimates who the mailer persuades, and who would have bought anyway.",
}
# Each model's score line, as the Evaluation Agent words it, and what better means.
SCORE_UNITS = {1: ("% of redeemers caught", "higher is better", "{:.1f}%"),
               2: ("$ average error per household", "lower is better", "${:.2f}"),
               3: ("extra buyers per 100 mailed", "higher is better", "{:+.1f}")}
# What each card's bars compare. Uplift is already measured against mailing at random, so its "simple rule" and
# "guessing" rows are both that same zero; one row says it once.
BASELINES = {1: [("This tool", "current_score"), ("Simple rule", "simple_rule_score"), ("Guessing", "no_model_score")],
             2: [("This tool", "current_score"), ("Simple rule", "simple_rule_score"), ("Guessing", "no_model_score")],
             3: [("This tool", "current_score"), ("Mailing at random", "no_model_score")]}


def number(text: str) -> float:
    return float(re.search(r"[-+]?\d+(?:\.\d+)?", text.replace(",", "")).group())


summary = load_run_summary()
facts = load_dataset_facts()
run_at = datetime.fromisoformat(summary["run_at"])
age = (datetime.now(timezone.utc) - run_at).days

hero("Know who to mail, what it is worth, and whether it matters",
     "A marketing decision lab for coupon campaigns. Three tools answer three questions about every household, "
     "and a chat on the left turns plain questions into tested numbers.",
     chips=(f"{facts['campaigns']} past campaigns", f"{facts['households_mailed']:,} households", "3 tools", "Ask in plain English"))
explainer("overview")

section("The data at a glance", "Real mailings from a grocery retailer's coupon campaigns.")
rate = facts["redeemed"] / facts["mailings"] * 100
kpis([("Households mailed", f"{facts['households_mailed']:,}", "Different households that ever got a coupon mailer"),
      ("Mailings", f"{facts['mailings']:,}", "Household x campaign pairs"),
      ("Campaigns", f"{facts['campaigns']}", "Three kinds: Type A, B and C"),
      ("Mailings redeemed", f"{rate:.1f}%", f"{facts['redeemed']:,} of {facts['mailings']:,}: about 1 in 8")])

left, right = st.columns([1.1, 1])
with left:
    with st.container(border=True):
        st.markdown("**How often a mailing is redeemed, by campaign Type**")
        rows = []
        for t, (hit, n) in sorted(facts["by_type"].items()):
            rows.append((f"Type {t}", hit / n * 100, f"{hit / n * 100:.1f}%"))
        bars(rows)
        st.caption("Type A mails a big pool of coupons (16 per household). Types B and C are small fixed sets that "
                   "every household gets, so the same coupons reach everyone.")
with right:
    with st.container(border=True):
        st.markdown("**What this means for you**")
        st.markdown("Most mailings do nothing: about 7 in 8 are never redeemed, and most buyers of the coupon products "
                    "would have bought without the coupon. The Lab helps you find the few mailings that matter.")
        st.page_link(PAGES["revenue"]["path"], label="Compare campaigns side by side", icon=PAGES["revenue"]["icon"])

section("Three questions, three tools", "Pick a tool to dig into who is on the list and why.")
cols = st.columns(3)
for i, model in enumerate((1, 2, 3)):
    modeling, evaluation = step(summary, "modeling", model), step(summary, "evaluation", model)
    with cols[i]:
        if modeling is None or evaluation is None:
            st.info(f"{MODEL_NAMES[model]} has no finished run yet.")
            continue
        f = evaluation["facts"]
        unit, better, fmt = SCORE_UNITS[model]
        vals = [(label, number(f[key]), fmt.format(number(f[key]))) for label, key in BASELINES[model]]
        top = max(abs(v) for _, v, _ in vals) or 1
        bar_html = "".join(
            f'<div class="dl-bar" style="--i:{j}"><span>{lab}</span><div class="track"><i style="width:{max(2, 100 * abs(v) / top):.0f}%"></i></div>'
            f'<span class="v">{txt}</span></div>' for j, (lab, v, txt) in enumerate(vals))
        st.markdown(
            f'<div class="dl-model" style="--i:{i}"><div class="step">{model}</div><h3>{MODEL_NAMES[model]}</h3>'
            f'<div class="q">{QUESTIONS[model]}</div><div class="txt" style="margin-bottom:.8rem">{PLAIN[model]}</div>'
            f'<div class="dl-bars">{bar_html}</div><div class="txt" style="margin:.5rem 0 .8rem">{unit} ({better})'
            f'{". " + verdict(f["vs_simple_rule"]).capitalize() + "." if verdict(f["vs_simple_rule"]) else ""}</div>'
            f'{status_badge(evaluation["verdict"])}</div>', unsafe_allow_html=True)
        st.page_link(PAGES[model]["path"], label=f"Open {MODEL_NAMES[model]}", icon=PAGES[model]["icon"])

if evaluation_verdicts := [step(summary, "evaluation", m) for m in (1, 2, 3)]:
    pending = [MODEL_NAMES[m] for m, e in zip((1, 2, 3), evaluation_verdicts) if e and e["verdict"] != "approve"]
    if pending:
        note(f"<b>{' and '.join(pending)}</b> could not be signed off by the automatic checks, so treat "
             "them as a rough guide and let a person judge before acting on them.", warn=True)

section("How to use the Lab", "Four steps, no data knowledge needed.")
flow([("1. Start with a question", "Use the chat on the left, or pick a tool above."),
      ("2. Narrow it down", "Each tool has filters: campaign, type, household traits and more."),
      ("3. Check the verdict", "A green tick means the checks passed. Amber means a person should decide."),
      ("4. Take the list", "Download the households to mail, or the ones to leave out.")])

with st.expander("Under the hood: what each tool is and how it was checked"):
    for model in (1, 2, 3):
        modeling, evaluation = step(summary, "modeling", model), step(summary, "evaluation", model)
        if modeling is None or evaluation is None:
            continue
        st.markdown(f"**{MODEL_NAMES[model]}.** {MODEL_BLURBS[model]}")
        st.caption(f"{modeling['current_model']}, trained on {modeling['trained_on']['campaigns']} finished campaigns "
                   f"({modeling['trained_on']['rows']:,} rows).")
        if modeling.get("leans_on"):
            st.caption("Relies most on: " + "; ".join(f"{c['meaning'].rstrip('.')} ({c['share']:.0%})" for c in modeling["leans_on"]))
        st.caption(f"Score: {evaluation['facts']['current_score']}. Vs. the simple rule: {evaluation['facts']['vs_simple_rule']}.")
        st.caption(evaluation["facts"]["forecast_check"].split(". An unmeasured")[0])
        if evaluation.get("handled"):
            st.caption(without_code(evaluation["handled"]))
        st.divider()

st.caption(f"Scores come from the Lead Agent's run on {run_at:%d %b %Y}" + (f" ({age} days ago)" if age > 0 else "")
           + f", status: {summary['status']}. Re-run it after any data refresh.")
