"""The chat's suggested questions are the ones the live eval checks answer in one go (tests/decision/questions.yaml
"starters"), in the same order, so a new starter can't be added without a check behind it."""
from pathlib import Path

import yaml

from lib.chat_ui import ASK_EXAMPLES, DOCK_EXAMPLES

QUESTIONS = Path(__file__).resolve().parents[2] / "tests/decision/questions.yaml"


def test_every_starter_question_is_in_the_live_eval_and_must_answer_in_one_go():
    starters = yaml.safe_load(QUESTIONS.read_text())["starters"]
    assert [c["q"] for c in starters] == ASK_EXAMPLES
    assert all(c.get("no_ask") for c in starters)
    assert ASK_EXAMPLES[:len(DOCK_EXAMPLES)] == DOCK_EXAMPLES
