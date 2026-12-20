"""Rebuilds the report's data figures from the saved Modeling Agent predictions (open campaigns only).

  reports/figures/fig1_model1_capture.png   Model 1: redeemers caught vs. share of each list mailed
  reports/figures/fig4_model3_xlearner_qini.png   Model 3: Qini curve of the X-learner now in use

Run from the repo folder:  python scripts/make_report_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluation.metrics import _campaign_qini  # noqa: E402
from modeling.model1_evaluation import within_campaign_capture, within_campaign_capture_avg  # noqa: E402

OUT = ROOT / "reports" / "figures"
GREEN, GREY, ORANGE, BLUE = "#1B7A3E", "#888888", "#D9822B", "#2E6DA4"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def fig1() -> None:
    p = pd.read_parquet(ROOT / "data/processed/modeling_agent/model1/predictions.parquet")
    p = p[~p["locked"]]
    shares = np.round(np.arange(0.05, 0.501, 0.05), 2)
    series = {
        "Baseline forest (in use)": ("owner_forest", GREEN, "-"),
        "Lean log-scaled logistic": ("lean_logistic_log", BLUE, "--"),
        "'Redeemed before' rule": (None, ORANGE, "-"),
    }
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for name, (cid, colour, ls) in series.items():
        d = p[p["candidate_id"] == "owner_forest"] if cid is None else p[p["candidate_id"] == cid]
        score = d["baseline_score"] if cid is None else d["score"]
        ys = [100 * within_campaign_capture(d["campaign"], d["label"], score, s) for s in shares]
        avg = 100 * within_campaign_capture_avg(d["campaign"], d["label"], score)
        ax.plot(100 * shares, ys, ls, color=colour, marker="o", ms=3.5, lw=1.8, label=f"{name} (avg {avg:.1f}%)")
        print(f"{name}: average {avg:.1f}%  top20 {ys[3]:.1f}%")
    ax.plot([0, 50], [0, 50], ":", color=GREY, label="Random mailing (avg 27.5%)")
    ax.set_xlabel("Share of each campaign's list mailed (%)")
    ax.set_ylabel("Share of redeemers reached (%)")
    ax.set_xlim(0, 51); ax.set_ylim(0, 100); ax.grid(alpha=.25)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(OUT / "fig1_model1_capture.png", dpi=220); plt.close(fig)


def fig_qini() -> None:
    p = pd.read_parquet(ROOT / "data/processed/modeling_agent/model3/predictions.parquet")
    p = p[(~p["locked"]) & p["in_overlap"]]
    grid = np.linspace(0, 1, 101)

    def curve(d, score):
        tot, tt = np.zeros(len(grid)), 0.0
        for _, g in d.assign(_s=score).groupby("campaign"):
            c, n = _campaign_qini(g["label"].to_numpy(float), g["treatment"].to_numpy(float),
                                  g["_s"].to_numpy(float), g["ipw_weight"].to_numpy(float), grid)
            tot += c; tt += n
        return tot / tt

    x = p[p["candidate_id"] == "owner_x_learner"]
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    cx = curve(x, x["score"])
    t = p[p["candidate_id"] == "owner_t_forest"]
    ct = curve(t, t["score"])
    low = curve(x, x["baseline_score"])
    gain = lambda c: c - grid * c[-1]   # extra buyers over the random-mailing line, which is then flat at 0
    area = lambda c: float(np.trapezoid(gain(c), grid))
    ax.plot(100 * grid, 100 * gain(cx), color=GREEN, lw=2, label=f"X-learner, in use (area {100 * area(cx):+.2f})")
    ax.plot(100 * grid, 100 * gain(ct), "--", color=BLUE, lw=1.6, label=f"T-learner, original (area {100 * area(ct):+.2f})")
    ax.plot(100 * grid, 100 * gain(low), "-", color=ORANGE, lw=1.4, label=f"Lowest spenders first (area {100 * area(low):+.2f})")
    ax.axhline(0, ls=":", color=GREY, label="Random mailing (0)")
    ax.set_xlabel("Share of each campaign's list mailed (%)")
    ax.set_ylabel("Extra buyers per 100 mailed households\nabove random mailing (weighted)")
    ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig4_model3_xlearner_qini.png", dpi=220); plt.close(fig)
    for name, c in (("X-learner", cx), ("T-learner", ct), ("lowest spenders", low)):
        gain = c - grid * c[-1]
        print(f"{name}: area vs random {np.trapezoid(gain, grid):+.4f}")


if __name__ == "__main__":
    fig1(); fig_qini()


def fig2() -> None:
    """How the Decision Lab answers a question (docs/agent_design/decision_lab_design.md). Example numbers are
    campaign 18, model in use, top 20% of its list (checked against predictions.parquet)."""
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    ax.set_xlim(0, 10); ax.set_ylim(1.5, 12.2); ax.axis("off")

    def box(x, y, w, h, title, body, colour, tcolour="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=colour, ec="none"))
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="top", fontsize=8.5, weight="bold", color=tcolour)
        ax.text(x + w / 2, y + h - 0.85, body, ha="center", va="top", fontsize=7.2, color=tcolour, linespacing=1.3)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.3))

    LIGHT, LLM, CODE, DATA = "#EEF3EF", "#2E6DA4", GREEN, "#6B6B6B"
    W = 6.3
    box(0.2, 10.6, W, 1.4, "Marketer's question", '"Mail the top 20% of campaign 18:\nhow many redeem?"', LIGHT, "#222")
    box(0.2, 8.3, W, 1.9, "1. Understand  (Gemini)", "fills a short form:\nwho: campaign 18\nwhat: redemption chance\nhow: top 20%   output: answer", LLM)
    box(0.2, 6.2, W, 1.6, "2. Check  (tested code)", "campaign real? anything missing?\nMissing: it asks. Not answerable: it declines", CODE)
    box(0.2, 4.0, W, 1.7, "3. Calculate  (tested code)", "227 of 1,133 households; forecast 119\nredemptions (range 87 to 151); 127 of 214\nredeemers reached (59%). No language model.", CODE)
    box(0.2, 1.9, W, 1.6, "4. Explain  (Gemini)", "plain-English answer with the steps taken,\nand a warning if a person's judgment is needed", LLM)
    box(7.0, 3.6, 2.8, 2.5, "One clean table", "a row per household\nper campaign: scores\nfrom the model in use\nfor Models 1, 2 and 3,\nplus household and\ncampaign details", DATA)
    for y in (10.55, 8.25, 6.15):
        arrow(3.35, y, 3.35, y - 0.4)
    arrow(3.35, 3.95, 3.35, 3.55)
    ax.annotate("", xy=(6.55, 4.85), xytext=(7.0, 4.85), arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.3))
    ax.text(6.78, 5.1, "reads", fontsize=6.5, color="#444", ha="center")
    fig.tight_layout(pad=0.3); fig.savefig(OUT / "fig2_decision_lab_architecture.png", dpi=220); plt.close(fig)


if __name__ == "__main__":
    fig2()
