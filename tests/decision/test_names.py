"""Readable names: every campaign gets one that says what its coupons were for, and every household one that says
what it does, so a marketer never has to work from a bare number."""
import pandas as pd
import pytest

from decision_helpers import PROCESSED, needs_data
from decision import table as T
from decision.names import campaign_names, household_profiles, profile, readable


@pytest.mark.parametrize("raw, plain", [
    ("FRZN MEAT/MEAT DINNERS", "frozen meat/meat dinners"),
    ("DRY BN/VEG/POTATO/RICE", "dry bean/vegetable/potato/rice"),
    ("PNT BTR/JELLY/JAMS", "peanut butter/jelly/jams"),
    ("BABY HBC", "baby health & beauty"),
    ("YOGURT", "yogurt"),
    ("BRANDY", "brandy"),            # only whole words are expanded: "bn" inside "brandy" stays
])
def test_readable_spells_out_whole_word_abbreviations(raw, plain):
    assert readable(raw) == plain


def campaigns(*rows):
    return pd.DataFrame(rows, columns=["campaign", "campaign_type", "length_days"])


def test_campaign_names_say_what_the_coupons_were_for():
    products = pd.DataFrame({"campaign": [1, 1, 1, 1, 2, 3, 3], "category": ["YOGURT", "CHEESE", "BEEF", "EGGS",
                                                                             "CAT FOOD", "A", "B"]})
    names = campaign_names(campaigns((1, "B", 33), (2, "C", 162), (3, "A", 48), (4, "B", 30)), products)
    assert names == {1: "Campaign 1 · Type B · 33 days · yogurt, cheese +2 more",
                     2: "Campaign 2 · Type C · 162 days · cat food",
                     3: "Campaign 3 · Type A · 48 days · storewide coupons",   # a pool: naming two would mislead
                     4: "Campaign 4 · Type B · 30 days · no product list"}


@pytest.mark.parametrize("args, text", [
    ((3 / 26, 1, 4, "Homeowner", "2"), "3 coupon buys in 6 months · redeemed 1 of 4 past mailers · Homeowner · 2 kids"),
    ((1 / 26, 0, 2, "Renter", "1"), "1 coupon buy in 6 months · redeemed 0 of 2 past mailers · Renter · 1 kid"),
    ((0.0, 0, 0, None, None), "no coupon buys in 6 months · no past mailers"),
    ((0.01, 0, 0, "Unknown", "None/Unknown"), "no coupon buys in 6 months · no past mailers"),  # unknowns left out
    ((float("nan"), 2, 3, "Probable Owner", "3+"),
     "coupon use not known · redeemed 2 of 3 past mailers · Probable Owner · 3+ kids"),
])
def test_profile_reads_like_a_marketer_would_describe_the_household(args, text):
    assert profile(*args) == text


@needs_data
def test_every_real_campaign_and_scored_household_gets_a_name():
    names = T.names(PROCESSED)
    assert set(names) == set(T.campaigns(PROCESSED)["campaign"])
    assert all(n.startswith(f"Campaign {c} · Type ") for c, n in names.items())
    table = T.build(PROCESSED)
    assert table["profile"].notna().all()
    assert len(household_profiles(PROCESSED).drop_duplicates(["household_key", "campaign"])) == \
        len(household_profiles(PROCESSED))
