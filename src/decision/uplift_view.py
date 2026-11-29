"""The calculations behind the Campaign Uplift page's side analyses, kept out of the page so they are tested.
Pure pandas: every function takes the Lab's clean table (decision/table.py) or a slice of it and returns numbers."""
import numpy as np
import pandas as pd

SEGMENTS = ("Persuadable", "Sure thing", "Sleeping dog", "Low response")


def segment(df: pd.DataFrame, uplift_high: float, sure_high: float) -> pd.Series:
    """Label each household from its two scores.
    Persuadable: mailing adds a lot (uplift at or above `uplift_high`).
    Sure thing: likely to buy without the coupon (chance at or above `sure_high`), and not a persuadable.
    Sleeping dog: uplift below zero, i.e. mailing may do harm, and not a sure thing.
    Low response: everything else. A household with no sure-thing score is never called a sure thing."""
    out = pd.Series("Low response", index=df.index, dtype="object")
    sure = df["buy_anyway"] >= sure_high if "buy_anyway" in df else pd.Series(False, index=df.index)
    persuadable = df["uplift"] >= uplift_high
    out[(df["uplift"] < 0) & ~sure] = "Sleeping dog"
    out[sure & ~persuadable] = "Sure thing"
    out[persuadable] = "Persuadable"
    return out


def observed_by_group(df: pd.DataFrame, groups: int = 5) -> pd.DataFrame:
    """Does a higher predicted uplift really mean mailing helped more? Splits households into `groups` equal
    groups by predicted uplift and, in each, compares how often mailed and unmailed households bought.
    Mailed households were not picked at random, so each side is weighted by the Modeling Agent's own
    ipw_weight and only households where mailed and unmailed overlap are used (in_overlap), the same
    correction the team's official uplift score uses. Needs columns uplift, mailed, bought, ipw_weight, in_overlap."""
    d = df[df["in_overlap"].astype(bool)].dropna(subset=["uplift", "bought"]).copy()
    if len(d) < groups * 4:
        return pd.DataFrame(columns=["group", "predicted", "mailed_buy_rate", "unmailed_buy_rate", "observed",
                                     "mailed_n", "unmailed_n"])
    d["group"] = pd.qcut(d["uplift"].rank(method="first"), groups, labels=False) + 1

    def rate(g: pd.DataFrame) -> float:
        return float((g["ipw_weight"] * g["bought"]).sum() / g["ipw_weight"].sum()) if len(g) else np.nan

    rows = []
    for k, g in d.groupby("group"):
        m, u = g[g["mailed"]], g[~g["mailed"]]
        rows.append({"group": int(k), "predicted": g["uplift"].mean(), "mailed_buy_rate": rate(m),
                     "unmailed_buy_rate": rate(u), "mailed_n": len(m), "unmailed_n": len(u)})
    out = pd.DataFrame(rows)
    out["observed"] = out["mailed_buy_rate"] - out["unmailed_buy_rate"]
    return out


def what_if(df: pd.DataFrame, share: float, cost_per_mailer: float, profit_per_buyer: float,
            skip_sure_things: bool = False, sure_high: float = 1.0) -> dict:
    """Mail the top `share` of `df` by uplift. Extra buyers = the sum of their predicted uplift (an estimate, not
    a promise). With `skip_sure_things`, households at or above `sure_high` are left off before ranking. The
    comparison is mailing the same number of households at random, where the expected gain is the average uplift."""
    pool = df.dropna(subset=["uplift"])
    if skip_sure_things and "buy_anyway" in pool:
        pool = pool[~(pool["buy_anyway"] >= sure_high)]
    n = int(round(len(pool) * share))
    top = pool.nlargest(n, "uplift") if n else pool.head(0)
    extra = float(top["uplift"].sum())
    random_extra = float(pool["uplift"].mean() * n) if n else 0.0
    cost = n * cost_per_mailer
    return {"mailed": n, "extra_buyers": extra, "random_extra_buyers": random_extra, "cost": cost,
            "value": extra * profit_per_buyer, "net": extra * profit_per_buyer - cost,
            "random_net": random_extra * profit_per_buyer - cost,
            "cost_per_extra_buyer": cost / extra if extra > 0 else float("nan")}


def accuracy_by_bin(sure: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    """The sure-things classifier's accuracy: split held-out households into `bins` equal groups by predicted
    chance and show the share that really bought without redeeming in each. Needs p_sure_thing and
    actually_bought_without_redeeming."""
    if len(sure) < bins * 4:
        return pd.DataFrame(columns=["bin", "predicted", "actual", "n"])
    d = sure.copy()
    d["bin"] = pd.qcut(d["p_sure_thing"].rank(method="first"), bins, labels=False) + 1
    out = d.groupby("bin").agg(predicted=("p_sure_thing", "mean"), actual=("actually_bought_without_redeeming", "mean"),
                               n=("p_sure_thing", "size")).reset_index()
    return out


def campaign_summary(table: pd.DataFrame, top_share: float = 1.0) -> pd.DataFrame:
    """One row per campaign, from the Lab's clean table: mail the top `top_share` of each campaign's mailed
    households by chance of redeeming, and total what the three tools say about that list.
    expected_revenue is blank for campaigns Spend Forecast does not cover (Type A). Campaigns Redemption
    Likelihood did not score are left out."""
    mailed = table[table["mailed"] & table["p_redeem"].notna()]
    rows = []
    for campaign, g in mailed.groupby("campaign"):
        n = int(round(len(g) * top_share))
        top = g.nlargest(n, "p_redeem") if n else g.head(0)
        spend_rows = top["expected_revenue"].notna()
        scored_sure = top["buy_anyway"].dropna()
        rows.append({
            "campaign": int(campaign), "campaign_type": g["campaign_type"].iloc[0], "length_days": int(g["length_days"].iloc[0]),
            "mailed": len(top), "avg_redeem_chance": top["p_redeem"].mean() if len(top) else np.nan,
            "expected_redemptions": top["p_redeem"].sum(),
            "actual_redemptions": top["redeemed"].sum() if top["redeemed"].notna().any() else np.nan,
            "avg_spend_if_redeem": top["spend_if_redeem"].mean() if spend_rows.any() else np.nan,
            "expected_revenue": top["expected_revenue"].sum() if spend_rows.any() else np.nan,
            "avg_uplift": top["uplift"].mean() if top["uplift"].notna().any() else np.nan,
            "expected_extra_buyers": top["uplift"].sum() if top["uplift"].notna().any() else np.nan,
            "sure_thing_scored": len(scored_sure), "avg_buy_anyway": scored_sure.mean() if len(scored_sure) else np.nan})
    return pd.DataFrame(rows).sort_values("campaign", ignore_index=True)
