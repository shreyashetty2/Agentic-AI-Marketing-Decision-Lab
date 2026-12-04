"""The chat's shared state and the side dock: one conversation, shown in the sidebar on every page and in full
on the Ask the Lab page. The model call itself stays in lib/chat.py; this only draws it."""
import random

import streamlit as st

from lib.chat import ask, credentials_ok
from lib.data import load_dataset_facts
from lib.nav import PAGES, pages_for

# Starter questions. Each answers in one go, with no follow-up question; the live eval's "starters" set
# (tests/decision/questions.yaml) checks that, and tests/app/test_starters.py keeps the two lists in step.
DOCK_EXAMPLES = [
    "Which homeowner groups are most likely to use the coupon in campaign 18?",
    "How many mailed households in campaign 17 would have bought anyway?",
    "Which products do people buy without using the coupon?",
    "We are planning a new Type B campaign, who should we target?",
]
ASK_EXAMPLES = DOCK_EXAMPLES + [
    "What percent of coupons actually get redeemed?",
    "Give me the 50 households most likely to use the coupon in campaign 16.",
]


def _state() -> None:
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("chat_work", {})     # answer index -> (how it was worked out, downloadable list)
    st.session_state.setdefault("chat_routes", {})   # answer index -> pages worth a deeper look


def worked_out(turn) -> str:
    lines = []
    for name, form, result in turn.calls:
        lines.append(f"{name}({', '.join(f'{k}={v}' for k, v in form.items())}) -> {result.status}")
        lines += [f"  step: {s}" for s in result.steps]
        lines += [f"  assumed: {a}" for a in result.assumptions]
        lines += [f"  warning: {w}" for w in result.warnings]
        if result.message:
            lines.append(f"  said: {result.message}")
    return "\n".join(lines) or "Answered from the team's background facts; no calculation was needed."


def clear() -> None:
    st.session_state.chat_history, st.session_state.chat_work, st.session_state.chat_routes = [], {}, {}


def submit(question: str) -> None:
    """Ask the model, store the answer, the working and the pages worth opening next."""
    _state()
    st.session_state.chat_history.append({"role": "user", "content": question})
    try:
        turn = ask(st.session_state.chat_history[:-1], question)
        answer, work, routes = turn.answer, (worked_out(turn), turn.households), pages_for(turn.calls, question)
    except Exception as e:   # the model or its credentials; the person should see why, not a stack trace
        answer, work, routes = f"Couldn't reach the model ({type(e).__name__}: {e}).", None, []
    i = len(st.session_state.chat_history)
    st.session_state.chat_history.append({"role": "assistant", "content": answer})
    if work:
        st.session_state.chat_work[i] = work
    if routes:
        st.session_state.chat_routes[i] = routes


def deep_dive_links(i: int, key_prefix: str) -> None:
    for page in st.session_state.chat_routes.get(i, []):
        p = PAGES[page]
        st.page_link(p["path"], label=f"Dig deeper: {p['title']}", icon=p["icon"])


def dock() -> None:
    """The side chatbot. Same conversation as the full Ask the Lab page."""
    _state()
    with st.sidebar:
        st.markdown('<div style="display:flex;align-items:center;gap:.6rem;margin:.2rem 0 .2rem;">'
                    '<span style="font-size:1.5rem;">\U0001F4AC</span><div><div style="font-weight:800;font-size:1.15rem;">Ask the Lab</div>'
                    '<div style="font-size:.8rem;opacity:.8;">Plain questions, tested numbers. It points you to the right page.</div></div></div>',
                    unsafe_allow_html=True)
        if not credentials_ok():
            st.caption("The chat needs Google Cloud sign-in (gcloud auth application-default login). The pages work without it.")
            return
        history = st.session_state.chat_history
        box = st.container(height=420, border=False)
        with box:
            if not history:
                st.caption("Try one:")
                for n, ex in enumerate(DOCK_EXAMPLES):
                    if st.button(ex, key=f"dock_ex_{n}", use_container_width=True):
                        st.session_state.dock_pending = ex
                        st.rerun()
            for i, turn in enumerate(history):
                with st.chat_message(turn["role"]):
                    st.markdown(turn["content"])
                    if turn["role"] == "assistant":
                        deep_dive_links(i, "dock")
        question = st.chat_input("Ask about who to mail...", key="dock_input") or st.session_state.pop("dock_pending", None)
        if history:
            c1, c2 = st.columns(2)
            c1.page_link(PAGES["chat"]["path"], label="Open full chat", icon=PAGES["chat"]["icon"])
            if c2.button("Clear chat", key="dock_clear", use_container_width=True):
                clear()
                st.rerun()
        if question:
            with st.spinner("Working it out..."):
                submit(question)
            st.rerun()


def side_guide() -> None:
    """The sidebar on the full chat page, where the dock would repeat the chat: facts from the data that rotate by
    themselves, how a question gets answered, a way to jump to a tool, and a "surprise me" question."""
    facts = load_dataset_facts()
    rate = facts["redeemed"] / facts["mailings"] * 100
    types = facts["by_type"]
    by_type = ", ".join(f"Type {t} {hit / n:.1%}" for t, (hit, n) in sorted(types.items()))
    cards = [
        ("Did you know?", f"Only <b>{rate:.1f}%</b> of {facts['mailings']:,} mailings were redeemed. Most households ignore the mailer."),
        ("Where coupons work best", f"Redemption by campaign Type: <b>{by_type}</b>. Bigger coupon pools do better."),
        ("A big question", "Some households would have bought anyway. Mailing them is a wasted send. Ask the Lab who they are."),
        ("Why trust it?", "The chat only picks the calculation. <b>Tested code</b> works out every number."),
        ("Real data", f"<b>{facts['households_mailed']:,}</b> households across <b>{facts['campaigns']}</b> past campaigns."),
    ]
    ticker = "".join(f'<div style="--i:{i};--n:{len(cards)}"><small>{t}</small>{body}</div>' for i, (t, body) in enumerate(cards))
    steps = [("You ask", "in plain English"), ("Gemini picks", "the right calculation"), ("Tested code", "works out the numbers")]
    flow = "".join(f'<div class="s" style="--i:{i}"><span>{i + 1}</span><div><b>{a}</b> {b}</div></div>' for i, (a, b) in enumerate(steps))
    with st.sidebar:
        st.markdown('<div class="dl-side-title"><span>\U0001F9ED</span><div><b>Your guide</b><small>Things worth knowing while you ask</small></div></div>'
                    f'<div class="dl-ticker" style="--n:{len(cards)}">{ticker}</div>'
                    '<div class="dl-side-h">How a question gets answered</div>'
                    f'<div class="dl-side-steps">{flow}</div>'
                    '<div class="dl-side-h">Or dig into a tool</div>', unsafe_allow_html=True)
        for key in (1, 2, 3, "revenue"):
            p = PAGES[key]
            st.page_link(p["path"], label=p["title"], icon=p["icon"], use_container_width=True)
        if st.button("Surprise me with a question", key="side_surprise", use_container_width=True, icon=":material/casino:"):
            st.session_state.pending = random.choice(ASK_EXAMPLES)
            st.rerun()
