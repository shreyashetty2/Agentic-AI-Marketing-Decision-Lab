import numpy as np
import pandas as pd
import pytest

from decision.uplift_view import accuracy_by_bin, observed_by_group, segment, what_if


def _df():
    return pd.DataFrame({"uplift": [0.2, 0.1, -0.05, 0.02, 0.3, 0.0], "buy_anyway": [0.1, 0.9, 0.2, np.nan, 0.8, 0.9]})


def test_segments_follow_the_two_scores():
    got = segment(_df(), uplift_high=0.15, sure_high=0.7).tolist()
    assert got == ["Persuadable", "Sure thing", "Sleeping dog", "Low response", "Persuadable", "Sure thing"]


def test_a_household_with_no_sure_thing_score_is_never_a_sure_thing():
    df = pd.DataFrame({"uplift": [0.01], "buy_anyway": [np.nan]})
    assert segment(df, 0.15, 0.5).tolist() == ["Low response"]
    assert segment(df[["uplift"]], 0.15, 0.5).tolist() == ["Low response"]   # no sure-thing column at all


def test_what_if_mails_the_highest_uplift_first_and_prices_it():
    df = pd.DataFrame({"uplift": [0.3, 0.1, 0.05, 0.05], "buy_anyway": [0.1, 0.2, 0.9, 0.1]})
    r = what_if(df, share=0.5, cost_per_mailer=1.0, profit_per_buyer=10.0)
    assert r["mailed"] == 2 and r["extra_buyers"] == pytest.approx(0.4)
    assert r["cost"] == 2.0 and r["net"] == pytest.approx(2.0)
    assert r["random_extra_buyers"] == pytest.approx(0.125 * 2)          # average uplift x households mailed


def test_what_if_can_leave_out_sure_things_first():
    df = pd.DataFrame({"uplift": [0.3, 0.1], "buy_anyway": [0.9, 0.1]})
    r = what_if(df, share=1.0, cost_per_mailer=1.0, profit_per_buyer=1.0, skip_sure_things=True, sure_high=0.5)
    assert r["mailed"] == 1 and r["extra_buyers"] == pytest.approx(0.1)


def test_observed_by_group_weights_and_ignores_households_outside_the_overlap():
    n = 40
    df = pd.DataFrame({"uplift": np.linspace(0, 1, n), "mailed": [i % 2 == 0 for i in range(n)],
                       "bought": [1.0 if i % 2 == 0 else 0.0 for i in range(n)], "ipw_weight": 2.0, "in_overlap": True})
    df.loc[0, "in_overlap"] = False
    out = observed_by_group(df, groups=2)
    assert out["mailed_n"].sum() + out["unmailed_n"].sum() == n - 1
    assert (out["observed"] == 1.0).all()                                   # mailed always bought, unmailed never


def test_observed_by_group_is_empty_when_there_is_too_little_to_split():
    df = pd.DataFrame({"uplift": [0.1], "mailed": [True], "bought": [1.0], "ipw_weight": 1.0, "in_overlap": True})
    assert observed_by_group(df).empty


def test_accuracy_by_bin_orders_bins_by_predicted_chance():
    sure = pd.DataFrame({"p_sure_thing": np.linspace(0.1, 0.9, 20), "actually_bought_without_redeeming": [0] * 10 + [1] * 10})
    out = accuracy_by_bin(sure, bins=2)
    assert out["actual"].tolist() == [0.0, 1.0] and out["n"].tolist() == [10, 10]


def test_campaign_summary_totals_the_top_share_of_each_campaign():
    from decision.uplift_view import campaign_summary
    t = pd.DataFrame({"campaign": [1, 1, 1, 1, 2, 2], "mailed": True, "campaign_type": ["B"] * 4 + ["A"] * 2, "length_days": [30] * 4 + [20] * 2,
                      "p_redeem": [0.4, 0.3, 0.2, 0.1, 0.5, 0.5], "redeemed": [1.0, 0, 0, 0, 1.0, 0],
                      "spend_if_redeem": [10.0, 10.0, 10.0, 10.0, np.nan, np.nan], "expected_revenue": [4.0, 3.0, 2.0, 1.0, np.nan, np.nan],
                      "uplift": [0.1] * 6, "buy_anyway": np.nan})
    full = campaign_summary(t).set_index("campaign")
    assert full.loc[1, "expected_redemptions"] == pytest.approx(1.0) and full.loc[1, "expected_revenue"] == pytest.approx(10.0)
    assert np.isnan(full.loc[2, "expected_revenue"])                          # Type A: Spend Forecast does not cover it
    half = campaign_summary(t, top_share=0.5).set_index("campaign")
    assert half.loc[1, "mailed"] == 2 and half.loc[1, "expected_revenue"] == pytest.approx(7.0)
    assert half.loc[1, "actual_redemptions"] == 1.0


def test_campaign_summary_leaves_out_unscored_and_unmailed_rows():
    from decision.uplift_view import campaign_summary
    t = pd.DataFrame({"campaign": [1, 1], "mailed": [True, False], "campaign_type": "B", "length_days": 30, "p_redeem": [0.4, np.nan],
                      "redeemed": [0.0, np.nan], "spend_if_redeem": 5.0, "expected_revenue": [2.0, np.nan], "uplift": 0.1, "buy_anyway": np.nan})
    assert campaign_summary(t)["mailed"].tolist() == [1]
