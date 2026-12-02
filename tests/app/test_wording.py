"""The plain-words layer over the Evaluation Agent's facts: headline() and verdict() pull the figure and the verdict
out of its sentences, so the pages can lead with them and keep the full text under the hood."""
import json
from pathlib import Path

import pytest

from lib.data import headline, verdict

SUMMARY = Path(__file__).resolve().parents[2] / "data/processed/lead_agent/run_summary.json"


@pytest.mark.parametrize("fact, figure", [
    ("$8.71 (average dollar error per household)", "$8.71"),
    ("61.3% (redeemers caught, averaged over mailing the top 5% to 50% of each campaign's list)", "61.3%"),
    ("+2.0 (extra buyers per 100 mailed households, compared with mailing at random)", "+2.0"),
    ("+$0.50 (likely range -$0.46 to +$1.62: could be luck)", "+$0.50"),
    ("-1.2 per 100", "-1.2 per 100"),     # no bracket: the whole text is the figure
    ("", ""),
])
def test_headline_is_the_figure_before_the_bracket(fact, figure):
    assert headline(fact) == figure


@pytest.mark.parametrize("comparison, said", [
    ("+$0.50 (likely range -$0.46 to +$1.62: could be luck)", "could be luck"),
    ("+11.1 points (likely range +8.8 points to +13.9 points: a real difference)", "a real difference"),
    ("+2.0 per 100 (likely range -0.6 per 100 to +4.5 per 100: could be luck)", "could be luck"),
    ("+0.50", ""),                        # no verdict given: say nothing rather than echo the number
    ("", ""),
])
def test_verdict_is_the_words_after_the_last_colon(comparison, said):
    assert verdict(comparison) == said


@pytest.mark.skipif(not SUMMARY.exists(), reason="no Lead Agent run in data/processed")
def test_every_real_comparison_has_a_figure_and_a_verdict():
    """The pages lead with these; if the Evaluation Agent changes its wording, this fails before a page goes blank."""
    steps = [s for s in json.loads(SUMMARY.read_text())["steps"] if s["step"].startswith("evaluation:")]
    assert steps
    for s in steps:
        facts = s["facts"]
        assert headline(facts["current_score"]) and headline(facts["vs_simple_rule"]), s["step"]
        assert verdict(facts["vs_simple_rule"]) in {"a real difference", "could be luck", "really worse"}, s["step"]  # src/lead/describe.py
