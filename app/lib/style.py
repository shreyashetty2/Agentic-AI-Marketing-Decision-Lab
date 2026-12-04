"""The Decision Lab's own look: a deep-green banking theme with animated hero, count-up numbers, rings and bars.
Pure CSS (no scripts), so it works inside Streamlit and respects "reduce motion". Greens are in the spirit of
the project's sponsor, not a claim to match TD's exact brand hex, and there is no TD logo or wordmark anywhere
in this app. Status colours (good / warning / critical) are fixed and never themed."""
import re

import streamlit as st

INK = "#0b1f14"
INK_SECONDARY = "#4a5a50"
INK_MUTED = "#7b8a80"
ACCENT = "#118a43"          # primary green
ACCENT_DARK = "#0b4a29"
ACCENT_DEEP = "#05301a"
ACCENT_SOFT = "#ddf3e4"
ACCENT_LIGHT = "#8fd3a6"
LIME = "#b6e35a"
BLUE = "#2a78d6"            # the one contrast hue for charts (validated against the green, CVD-safe)
AMBER = "#f2a516"
RED = "#d03b3b"
SURFACE = "#ffffff"
PAGE = "#f4f8f5"
BORDER = "rgba(11,74,41,0.12)"

# Status palette (fixed, never themed): good / warning / critical.
STATUS = {
    "approve": {"color": "#0ca30c", "icon": "\u2713", "label": "Approved"},
    "human_needed": {"color": "#fab219", "icon": "\u26a0", "label": "Needs a person"},
    "fail": {"color": "#d03b3b", "icon": "\u2717", "label": "Failing"},
}

_CSS = """
@property --n { syntax: '<integer>'; initial-value: 0; inherits: false; }
@property --p { syntax: '<number>'; initial-value: 0; inherits: true; }
@keyframes roll { from { --n: 0; } }
@keyframes ring { from { --p: 0; } }
@keyframes grow { from { width: 0; } }
@keyframes fadeUp { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes drift { 0% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } 100% { background-position: 0% 50%; } }
@keyframes floaty { 0%,100% { transform: translateY(0) scale(1); } 50% { transform: translateY(-14px) scale(1.04); } }
@keyframes pulse { 0% { box-shadow: 0 0 0 0 rgba(182,227,90,.7); } 70% { box-shadow: 0 0 0 10px rgba(182,227,90,0); } 100% { box-shadow: 0 0 0 0 rgba(182,227,90,0); } }
@keyframes shimmer { 0% { background-position: -200% 0; } 100% { background-position: 200% 0; } }

[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"], [data-testid="stMainMenu"], [data-testid="stDecoration"], footer, #MainMenu, .stDeployButton { display: none !important; }
html, body, [class*="css"], .stApp { font-family: "Inter", system-ui, -apple-system, "Segoe UI", sans-serif; }
.stApp { background: radial-gradient(1200px 500px at 85% -10%, #e3f5e9 0%, rgba(244,248,245,0) 60%), #f4f8f5; }
.block-container { padding-top: 1.2rem; padding-bottom: 4rem; max-width: 1240px; }

/* top bar */
[data-testid="stHeader"] { background: linear-gradient(90deg, #05301a, #0b4a29 55%, #0f6b36); border-bottom: 3px solid #b6e35a; height: 3.4rem; }
[data-testid="stHeader"] a, [data-testid="stHeader"] button, [data-testid="stHeader"] span, [data-testid="stHeader"] p { color: #e9f7ee !important; }
[data-testid="stTopNav"] a, [data-testid="stTopNav"] button, [data-testid="stTopNav"] p, [data-testid="stTopNav"] span { color: #e9f7ee !important; font-weight: 600; }
[data-testid="stTopNav"] a:hover { background: rgba(255,255,255,.14) !important; border-radius: 8px; }
[data-testid="stHeader"] a:hover { color: #ffffff !important; background: rgba(255,255,255,.12) !important; border-radius: 8px; }
[data-testid="stHeader"] a[aria-current="page"], [data-testid="stHeader"] a[data-active="true"] { background: rgba(182,227,90,.22) !important; border-radius: 8px; }

/* headings */
h1, h2, h3 { color: #0b1f14; letter-spacing: -0.02em; }
h1 { font-weight: 800; }
h2 { font-weight: 750; margin-top: 1.4rem; }
h3 { font-weight: 700; }
[data-testid="stCaptionContainer"] { color: #4a5a50; }

/* the guide that fills the sidebar on the chat page */
.dl-side-title { display: flex; align-items: center; gap: .6rem; margin: .2rem 0 .8rem; }
.dl-side-title span { font-size: 1.6rem; display: inline-block; animation: floaty 4s ease-in-out infinite; }
.dl-side-title b { display: block; font-size: 1.15rem; font-weight: 800; }
.dl-side-title small { display: block; font-size: .8rem; opacity: .8; }
.dl-ticker { position: relative; height: 8.2rem; margin-bottom: 1rem; }
.dl-ticker > div { position: absolute; inset: 0; background: rgba(255,255,255,.09); border: 1px solid rgba(182,227,90,.45); border-radius: 16px; padding: .8rem .95rem; font-size: .92rem; line-height: 1.4; opacity: 0; animation: tick calc(var(--n) * 5s) ease-in-out infinite; animation-delay: calc(var(--i) * 5s); }
.dl-ticker small { display: block; color: #b6e35a; font-weight: 800; letter-spacing: .06em; text-transform: uppercase; font-size: .68rem; margin-bottom: .3rem; }
@keyframes tick { 0% { opacity: 0; transform: translateY(12px); } 3%, 18% { opacity: 1; transform: none; } 21%, 100% { opacity: 0; transform: translateY(-8px); } }
.dl-side-h { font-weight: 800; font-size: .85rem; margin: 1.1rem 0 .5rem; color: #b6e35a; }
.dl-side-steps { display: grid; gap: .55rem; position: relative; }
.dl-side-steps .s { display: flex; align-items: center; gap: .7rem; font-size: .88rem; animation: fadeUp .6s ease both; animation-delay: calc(var(--i) * 150ms); }
.dl-side-steps .s span { flex: 0 0 1.7rem; height: 1.7rem; border-radius: 50%; background: #b6e35a; color: #05301a; font-weight: 800; display: grid; place-items: center; animation: pulse 2.4s infinite; animation-delay: calc(var(--i) * 800ms); }
@media (prefers-reduced-motion: reduce) { .dl-ticker { height: auto; } .dl-ticker > div { position: static; opacity: 1 !important; margin-bottom: .5rem; } }
/* chat sidebar */
[data-testid="stSidebar"] { background: linear-gradient(180deg, #05301a 0%, #0b4a29 100%); min-width: 22rem; max-width: 30rem; border-right: 3px solid #b6e35a; }
/* when the chat is closed, give its space back to the page (no empty strip) */
.stApp:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebar"] { min-width: 0 !important; max-width: 0 !important; width: 0 !important; border-right: 0 !important; overflow: hidden !important; }
[data-testid="stSidebar"] * { color: #e9f7ee; }
[data-testid="stSidebar"] [data-testid="stChatMessage"] { background: rgba(255,255,255,.08); border-radius: 14px; padding: .55rem .7rem; }
[data-testid="stSidebar"] [data-testid="stChatInput"] { background: #ffffff; border-radius: 12px; }
[data-testid="stSidebar"] [data-testid="stChatInput"] * { color: #0b1f14 !important; }
[data-testid="stSidebar"] .stButton button { background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.25); color: #fff; border-radius: 999px; font-size: .82rem; text-align: left; }
[data-testid="stSidebar"] .stButton button:hover { background: rgba(182,227,90,.25); border-color: #b6e35a; }
[data-testid="stSidebar"] a { color: #b6e35a !important; }
[data-testid="stSidebar"] [data-testid="stExpander"] { background: rgba(255,255,255,.06); border-color: rgba(255,255,255,.2); }

/* cards */
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > div[data-testid="stVerticalBlock"]) { border-radius: 16px; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 16px; border-color: rgba(11,74,41,.12) !important; background: #fff;
  box-shadow: 0 1px 2px rgba(5,48,26,.04), 0 6px 20px rgba(5,48,26,.05); transition: box-shadow .25s ease, transform .25s ease; animation: fadeUp .35s ease both; }
div[data-testid="stVerticalBlockBorderWrapper"]:hover { box-shadow: 0 2px 4px rgba(5,48,26,.06), 0 12px 30px rgba(5,48,26,.10); }
[data-testid="stMetric"] { background: #fff; border: 1px solid rgba(11,74,41,.12); border-left: 5px solid #118a43; border-radius: 14px; padding: .8rem 1rem; box-shadow: 0 1px 3px rgba(5,48,26,.06); animation: fadeUp .6s ease both; }
[data-testid="stMetricLabel"] { color: #4a5a50; }
[data-testid="stMetricValue"] { color: #0b4a29; font-weight: 800; }

/* controls */
.stButton button, .stDownloadButton button { border-radius: 999px; border: 1px solid rgba(17,138,67,.45); background: #fff; color: #0b4a29; font-weight: 600; transition: all .2s ease; }
/* long button text wraps instead of being cut off with "..." */
.stButton button { height: auto; min-height: 2.5rem; padding-top: .4rem; padding-bottom: .4rem; }
.stButton button p { white-space: normal; overflow: visible; text-overflow: clip; line-height: 1.25; }
.stButton button:hover, .stDownloadButton button:hover { background: #118a43; color: #fff; border-color: #118a43; transform: translateY(-1px); box-shadow: 0 6px 16px rgba(17,138,67,.25); }
.stButton button[kind="primary"] { background: linear-gradient(90deg,#0f6b36,#118a43); color: #fff; border: none; }
[data-testid="stTabs"] [role="tablist"] { gap: .35rem; border-bottom: 2px solid rgba(11,74,41,.12); }
[data-testid="stTabs"] [role="tab"] { border-radius: 10px 10px 0 0; padding: .55rem 1rem; font-weight: 650; color: #4a5a50; transition: background .2s ease; }
[data-testid="stTabs"] [role="tab"]:hover { background: #ddf3e4; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { color: #0b4a29; background: #ddf3e4; }
[data-testid="stExpander"] { border-radius: 14px; border-color: rgba(11,74,41,.15); background: #fff; }
[data-testid="stExpander"] summary:hover { color: #118a43; }
[data-baseweb="tag"] { background: #ddf3e4 !important; color: #0b4a29 !important; border-radius: 999px !important; }
[data-testid="stSlider"] [role="slider"] { background: #118a43 !important; }
a { color: #0f6b36; }

/* hero */
.dl-hero { position: relative; overflow: hidden; border-radius: 22px; padding: 2.4rem 2.6rem 2.2rem; color: #fff; margin-bottom: 1.4rem;
  background: linear-gradient(120deg, #05301a, #0b4a29 35%, #118a43 70%, #05301a); background-size: 220% 220%; animation: drift 14s ease infinite, fadeUp .7s ease both;
  box-shadow: 0 18px 40px rgba(5,48,26,.28); }
.dl-hero .orb { position: absolute; border-radius: 50%; background: radial-gradient(circle at 30% 30%, rgba(182,227,90,.55), rgba(182,227,90,0) 70%); animation: floaty 9s ease-in-out infinite; }
.dl-hero .o1 { width: 280px; height: 280px; right: -60px; top: -90px; }
.dl-hero .o2 { width: 180px; height: 180px; right: 22%; bottom: -90px; animation-delay: -3s; opacity: .8; }
.dl-hero .o3 { width: 110px; height: 110px; left: 46%; top: -40px; animation-delay: -6s; opacity: .6; }
.dl-hero .eyebrow { display: inline-flex; align-items: center; gap: .5rem; font-size: .78rem; font-weight: 700; letter-spacing: .14em; text-transform: uppercase; color: #b6e35a; }
.dl-hero .dot { width: 9px; height: 9px; border-radius: 50%; background: #b6e35a; animation: pulse 2s infinite; }
.dl-hero h1 { color: #fff !important; border: 0 !important; font-size: 2.5rem; margin: .35rem 0 .5rem; padding: 0; line-height: 1.1; }
.dl-hero p { color: #d7f0df; font-size: 1.06rem; max-width: 46rem; margin: 0; line-height: 1.5; }
.dl-hero .chips { margin-top: 1.1rem; display: flex; flex-wrap: wrap; gap: .5rem; }
.dl-chip { background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.28); color: #fff; padding: .28rem .8rem; border-radius: 999px; font-size: .82rem; backdrop-filter: blur(4px); }

/* kpis */
.dl-kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: .9rem; margin: .4rem 0 1.2rem; }
.dl-kpi { background: #fff; border: 1px solid rgba(11,74,41,.12); border-radius: 18px; padding: 1rem 1.1rem; position: relative; overflow: hidden;
  box-shadow: 0 1px 2px rgba(5,48,26,.05), 0 8px 24px rgba(5,48,26,.06); animation: fadeUp .6s ease both; animation-delay: calc(var(--i, 0) * 90ms); transition: transform .25s ease, box-shadow .25s ease; }
.dl-kpi:hover { transform: translateY(-4px); box-shadow: 0 14px 34px rgba(5,48,26,.14); }
.dl-kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 5px; background: linear-gradient(180deg, #b6e35a, #118a43); }
.dl-kpi .lab { font-size: .78rem; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; color: #4a5a50; }
.dl-kpi .val { font-size: 2.15rem; font-weight: 800; color: #0b4a29; letter-spacing: -.02em; line-height: 1.15; margin: .2rem 0; font-variant-numeric: tabular-nums; }
.dl-kpi .sub { font-size: .84rem; color: #4a5a50; line-height: 1.35; }
.dg { --n: 0; animation: roll 1.7s cubic-bezier(.2,.7,.2,1) both; animation-delay: calc(var(--i, 0) * 90ms + 150ms); counter-reset: dg var(--n); }
.dg::after { content: counter(dg); }

/* ring gauge */
.dl-ring { --p: 0; width: 118px; height: 118px; border-radius: 50%; display: grid; place-items: center; flex: none;
  background: conic-gradient(var(--c, #118a43) calc(var(--p) * 1%), #e4efe8 0); animation: ring 1.6s cubic-bezier(.2,.7,.2,1) both; animation-delay: calc(var(--i, 0) * 120ms + 200ms); }
.dl-ring > div { width: 86px; height: 86px; border-radius: 50%; background: #fff; display: grid; place-items: center; text-align: center; font-weight: 800; font-size: 1.35rem; color: #0b4a29; line-height: 1.05; font-variant-numeric: tabular-nums; }
.dl-ring small { display: block; font-size: .6rem; font-weight: 700; letter-spacing: .08em; color: #4a5a50; text-transform: uppercase; }

/* model cards */
.dl-model { min-height: 330px; background: #fff; border: 1px solid rgba(11,74,41,.12); border-radius: 20px; padding: 1.25rem 1.3rem; height: 100%; position: relative; overflow: hidden;
  box-shadow: 0 1px 2px rgba(5,48,26,.05), 0 10px 28px rgba(5,48,26,.07); animation: fadeUp .65s ease both; animation-delay: calc(var(--i, 0) * 120ms); transition: transform .3s ease, box-shadow .3s ease; }
.dl-model:hover { transform: translateY(-6px); box-shadow: 0 18px 40px rgba(5,48,26,.16); }
.dl-model .step { position: absolute; right: 1rem; top: .2rem; font-size: 4.6rem; font-weight: 900; color: #ddf3e4; line-height: 1; }
.dl-model h3 { margin: 0 0 .15rem; position: relative; font-size: 1.2rem; }
.dl-model .q { color: #0f6b36; font-weight: 650; font-size: .93rem; margin-bottom: .8rem; position: relative; }
.dl-model .row { display: flex; gap: 1rem; align-items: center; position: relative; }
.dl-model .txt { font-size: .86rem; color: #4a5a50; line-height: 1.4; }
.dl-model .txt b { color: #0b1f14; }

/* bars */
.dl-bars { display: grid; gap: .55rem; margin-bottom: .9rem; }
.dl-bar { display: grid; grid-template-columns: 7.5rem 1fr 3.6rem; align-items: center; gap: .6rem; font-size: .88rem; }
.dl-bar .track { height: 14px; background: #e4efe8; border-radius: 999px; overflow: hidden; }
.dl-bar .track i { display: block; height: 100%; border-radius: 999px; background: linear-gradient(90deg, #118a43, #b6e35a); animation: grow 1.3s cubic-bezier(.2,.7,.2,1) both; animation-delay: calc(var(--i, 0) * 120ms + 200ms); }
.dl-bar .v { font-weight: 800; color: #0b4a29; text-align: right; font-variant-numeric: tabular-nums; }

/* steps / flow */
.dl-flow { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: .8rem; margin: .6rem 0 1.2rem; }
.dl-flow > div { background: #f1faf4; border: 1px dashed rgba(17,138,67,.45); border-radius: 16px; padding: .85rem 1rem; font-size: .88rem; color: #1f3a2a; animation: fadeUp .6s ease both; animation-delay: calc(var(--i, 0) * 110ms); }
.dl-flow b { display: block; color: #0b4a29; margin-bottom: .15rem; }

/* callouts + tags */
.dl-note { border-left: 5px solid #118a43; background: #f1faf4; border-radius: 0 14px 14px 0; padding: .75rem 1rem; color: #1f3a2a; font-size: .92rem; animation: fadeUp .5s ease both; }
.dl-note.warn { border-left-color: #f2a516; background: #fff8e8; }
.dl-tag { display: inline-block; padding: .18rem .65rem; border-radius: 999px; font-size: .76rem; font-weight: 700; margin-right: .3rem; }
.dl-tag.g { background: #ddf3e4; color: #0b4a29; } .dl-tag.a { background: #fff0cc; color: #7a4f00; } .dl-tag.r { background: #fde0e0; color: #8a1f1f; } .dl-tag.b { background: #dbe9fb; color: #1a4a8a; }
.dl-section { display: flex; align-items: center; gap: .7rem; margin: 1.6rem 0 .5rem; }
.dl-section .bar { width: 7px; height: 30px; border-radius: 6px; background: linear-gradient(180deg, #b6e35a, #118a43); }
.dl-section h2 { margin: 0; font-size: 1.45rem; } .dl-section p { margin: 0; color: #4a5a50; font-size: .92rem; }
.dl-skeleton { height: 14px; border-radius: 8px; background: linear-gradient(90deg, #e4efe8 25%, #f4f8f5 37%, #e4efe8 63%); background-size: 200% 100%; animation: shimmer 1.4s linear infinite; }

@media (prefers-reduced-motion: reduce) { * { animation: none !important; transition: none !important; } .dg, .dl-ring, .dl-bar .track i { animation: none !important; } }
"""


def inject() -> None:
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)


def _digits(text: str, index: int = 0) -> str:
    """Wrap each digit so it rolls up from 0; other characters stay as they are."""
    return "".join(f'<span class="dg" style="--n:{c};--i:{index}"></span>' if c.isdigit() else c for c in str(text))


def hero(title: str, subtitle: str, eyebrow: str = "Decision Lab", chips: tuple = ()) -> None:
    chip_html = "".join(f'<span class="dl-chip">{c}</span>' for c in chips)
    st.markdown(f'<div class="dl-hero"><span class="orb o1"></span><span class="orb o2"></span><span class="orb o3"></span>'
                f'<span class="eyebrow"><span class="dot"></span>{eyebrow}</span><h1>{title}</h1><p>{subtitle}</p>'
                f'<div class="chips">{chip_html}</div></div>', unsafe_allow_html=True)


def kpis(items: list) -> None:
    """items: (label, value text, small print). Digits in the value roll up from 0."""
    cards = "".join(f'<div class="dl-kpi" style="--i:{i}"><div class="lab">{label}</div>'
                    f'<div class="val">{_digits(value, i)}</div><div class="sub">{sub}</div></div>'
                    for i, (label, value, sub) in enumerate(items))
    st.markdown(f'<div class="dl-kpis">{cards}</div>', unsafe_allow_html=True)


def ring(percent: float, label: str, color: str = ACCENT, index: int = 0) -> str:
    """HTML for an animated progress ring (0 to 100) with a rolling number in the middle."""
    return (f'<div class="dl-ring" style="--p:{percent:.1f};--c:{color};--i:{index}"><div><span>'
            f'{_digits(f"{percent:.0f}%", index)}<small>{label}</small></span></div></div>')


def bars(rows: list) -> None:
    """rows: (label, value 0-100, text shown on the right). Bars grow in from the left."""
    top = max((v for _, v, _ in rows), default=1) or 1
    html = "".join(f'<div class="dl-bar" style="--i:{i}"><span>{label}</span><div class="track"><i style="width:{100 * v / top:.1f}%"></i></div>'
                   f'<span class="v">{text}</span></div>' for i, (label, v, text) in enumerate(rows))
    st.markdown(f'<div class="dl-bars">{html}</div>', unsafe_allow_html=True)


def without_code(text: str) -> str:
    """Drop a leading internal reason code such as "EVA-02: " before showing a sentence to a reader."""
    return re.sub(r"^[A-Z]{2,4}-\d+:\s*", "", text or "")


def section(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="dl-section"><div class="bar"></div><div><h2>{title}</h2>'
                + (f"<p>{sub}</p>" if sub else "") + "</div></div>", unsafe_allow_html=True)


def note(text: str, warn: bool = False) -> None:
    st.markdown(f'<div class="dl-note{" warn" if warn else ""}">{text}</div>', unsafe_allow_html=True)


def flow(steps: list) -> None:
    """steps: (bold line, small text) boxes shown side by side."""
    html = "".join(f'<div style="--i:{i}"><b>{a}</b>{b}</div>' for i, (a, b) in enumerate(steps))
    st.markdown(f'<div class="dl-flow">{html}</div>', unsafe_allow_html=True)


def tag(text: str, kind: str = "g") -> str:
    return f'<span class="dl-tag {kind}">{text}</span>'


def status_badge(verdict: str) -> str:
    """An HTML chip: icon + label + color, never color alone (status colors are sub-3:1 contrast
    on light surfaces by the palette's own design -- the icon and text carry the meaning)."""
    s = STATUS.get(verdict, {"color": INK_MUTED, "icon": "?", "label": verdict.replace("_", " ")})
    return (f'<span style="display:inline-flex;align-items:center;gap:0.4rem;'
            f'background:{s["color"]}1a;color:{INK};border:1px solid {s["color"]}55;'
            f'border-radius:999px;padding:0.3rem 0.9rem;font-weight:600;font-size:0.95rem;">'
            f'<span style="color:{s["color"]};font-weight:800;">{s["icon"]}</span> {s["label"]}</span>')


_EXPLAINERS = {
    "overview": (
        "**Three questions, one tool each.** Will a household use the coupon (Redemption Likelihood)? "
        "What is it worth (Spend Forecast)? Did the coupon make a difference, or would they have bought "
        "anyway (Campaign Uplift)?\n\n"
        "**The green, amber and red badge is the automatic check's verdict.** *Approve* means the tool "
        "passed. *Human needed* means the checks could not settle it, so a person should judge. A result "
        "whose range includes zero could be luck.\n\n"
        "**Where the numbers come from.** Everything here is read from the last run of the agents. This "
        "page never calculates anything itself."),
    1: (
        "**What this answers:** will a mailed household use the coupon?\n\n"
        "**How to read it:** every household gets a chance of redeeming, from 0% to 100%. Pick a campaign "
        "and how much of its list to mail. The page shows how many households that is, how many "
        "redemptions to expect (with a likely range), and who is on the list.\n\n"
        "**Did it work?** These campaigns are finished, so the page also shows how many of the real "
        "redeemers that list would have reached, next to the simple rule of mailing whoever redeemed "
        "before, and mailing at random.\n\n"
        "**Who the list leaves out:** compares each group's share of the list with its share of everyone "
        "mailed. Age Group runs 1 to 6 in order, but the real ages were removed from this anonymised "
        "data, so we cannot say which end is older.\n\n"
        "**What drives it:** past coupon use and shopping habits, not demographics."),
    2: (
        "**What this answers:** if a household uses the coupon, about how many dollars will it spend on the "
        "campaign's products?\n\n"
        "**How to read it:** each household gets a dollar forecast. These are averages, not guarantees. "
        "The simple rule to beat is a household's usual spend on those products.\n\n"
        "**Be careful:** there were only 254 redemptions to learn from, so treat the forecast as a rough "
        "guide. Segments with few households can swing a lot."),
    3: (
        "**What this answers:** who does mailing actually change? Uplift is the number of extra buyers a "
        "household adds if mailed, compared with not mailing it.\n\n"
        "**How it works:** mailed households are compared with households that were not mailed. The "
        "question is whether the mailing caused the buying, not just whether the two happened together.\n\n"
        "**Sure things:** households that would likely have bought anyway. Mailing them is a likely "
        "wasted send.\n\n"
        "**Be careful:** mailed households were not picked at random, so uplift scores are approximate "
        "and need a person's judgment."),
}


def explainer(key) -> None:
    """A collapsed plain-language guide for someone with no background in this project."""
    with st.expander("New here? What am I looking at?"):
        st.markdown(_EXPLAINERS[key])
