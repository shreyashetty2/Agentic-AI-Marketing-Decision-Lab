"""Names a marketer can read, in place of bare numbers: each campaign described by its type, length and what its
coupons were for, and each household described by its coupon habits and traits. The app's pages and the chat both
read these, so a campaign or household is called the same thing everywhere."""
import re
from pathlib import Path

import pandas as pd

KEY = ["household_key", "campaign"]
SHOWN_CATEGORIES = 2           # a campaign's name lists its biggest product categories, then "+N more"
WEEKS = 26                     # the coupon-use feature is a weekly rate over the last 26 weeks (about 6 months)
# The product file abbreviates category names; these spell out every abbreviation in a campaign name.
ABBREVIATIONS = {"frzn": "frozen", "pckgd": "packaged", "refrgratd": "refrigerated", "bn": "bean", "veg": "vegetable",
                 "sald": "salad", "drsng": "dressing", "sndwch": "sandwich", "sprd": "spread", "pnt": "peanut",
                 "btr": "butter", "sherbts": "sherbets", "drnks": "drinks", "sply": "supplies", "hbc": "health & beauty"}
# Demographic values that say nothing about the household; a profile leaves them out rather than print them.
UNKNOWN = {"Unknown", "None/Unknown"}


def readable(category: str) -> str:
    """'DRY BN/VEG/POTATO/RICE' -> 'dry bean/vegetable/potato/rice'."""
    return re.sub(r"[a-z]+", lambda m: ABBREVIATIONS.get(m.group(), m.group()), category.lower())


def campaign_names(campaigns: pd.DataFrame, products: pd.DataFrame) -> dict[int, str]:
    """Campaign number -> 'Campaign 17 · Type B · 33 days · frozen pizza, frozen meat/meat dinners +13 more'.
    Type A campaigns mail a storewide pool (each household gets 16 of about 200 coupons, which 16 isn't recorded),
    so naming two categories would mislead; they say 'storewide coupons' instead.
    campaigns, products: decision/table.py's campaigns() and campaign_products()."""
    names = {}
    for c in campaigns.itertuples():
        cats = products.loc[products["campaign"] == c.campaign, "category"].tolist()
        if c.campaign_type == "A":
            what = "storewide coupons"
        elif cats:
            what = ", ".join(readable(x) for x in cats[:SHOWN_CATEGORIES])
            what += f" +{len(cats) - SHOWN_CATEGORIES} more" if len(cats) > SHOWN_CATEGORIES else ""
        else:
            what = "no product list"
        names[int(c.campaign)] = f"Campaign {c.campaign} · Type {c.campaign_type} · {c.length_days} days · {what}"
    return names


def profile(coupon_lines_per_week: float, redeemed: int, received: int, homeowner, kids) -> str:
    """One household before one campaign, e.g. '3 coupon buys in 6 months · redeemed 1 of 4 past mailers ·
    Homeowner · 2 kids'. Coupon habits come first: they are what Redemption Likelihood leans on most."""
    if pd.isna(coupon_lines_per_week):
        parts = ["coupon use not known"]
    else:
        buys = round(coupon_lines_per_week * WEEKS)
        parts = ["no coupon buys in 6 months" if buys == 0 else f"{buys} coupon buy{'s' * (buys != 1)} in 6 months"]
    parts.append(f"redeemed {redeemed} of {received} past mailers" if received else "no past mailers")
    if pd.notna(homeowner) and homeowner not in UNKNOWN:
        parts.append(homeowner)
    if pd.notna(kids) and kids not in UNKNOWN:
        parts.append(f"{kids} kid{'' if kids == '1' else 's'}")
    return " · ".join(parts)


def household_profiles(processed: Path) -> pd.DataFrame:
    """One row per household per campaign: household_key, campaign, profile. Habits are as of that campaign's
    start (the Feature Agent's table), so the same household can read differently in different campaigns."""
    f = pd.read_parquet(processed / "features_household_campaign.parquet",
                        columns=[*KEY, "coupon_lines_per_week_26w", "past_campaigns_redeemed", "past_campaigns_received"])
    demo = pd.read_parquet(processed / "hh_demographic.parquet", columns=["household_key", "homeowner_desc",
                                                                          "kid_category_desc"])
    f = f.merge(demo, on="household_key", how="left", validate="many_to_one")
    f["profile"] = [profile(*r) for r in zip(f["coupon_lines_per_week_26w"], f["past_campaigns_redeemed"].astype(int),
                                             f["past_campaigns_received"].astype(int), f["homeowner_desc"],
                                             f["kid_category_desc"])]
    return f[[*KEY, "profile"]]
