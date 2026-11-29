"""The app's pages in one place: the router (Overview.py), the chat's "deep dive" links and the home cards all
read this, so a page is renamed or moved in one spot."""
PAGES = {
    "home": {"path": "views/0_Home.py", "title": "Overview", "short": "Overview", "icon": ":material/home:"},
    1: {"path": "views/1_Redemption_Likelihood.py", "title": "Redemption Likelihood", "short": "Redemption", "icon": ":material/how_to_reg:"},
    2: {"path": "views/2_Spend_Forecast.py", "title": "Spend Forecast", "short": "Spend", "icon": ":material/payments:"},
    3: {"path": "views/3_Campaign_Uplift.py", "title": "Campaign Uplift", "short": "Uplift", "icon": ":material/trending_up:"},
    "revenue": {"path": "views/5_Campaign_Revenue.py", "title": "Compare Campaigns", "short": "Compare", "icon": ":material/leaderboard:"},
    "chat": {"path": "views/4_Ask_the_Decision_Lab.py", "title": "Ask the Lab", "short": "Ask the Lab", "icon": ":material/forum:"},
}

# What each measure in the chat's calculations means for "where to dig deeper".
MEASURE_PAGE = {"redemption_chance": 1, "expected_spend": 2, "uplift": 3, "buy_anyway": 3, "expected_revenue": "revenue"}
KEYWORD_PAGE = (("uplift", 3), ("sure thing", 3), ("persuad", 3), ("buy anyway", 3), ("without redeem", 3),
                ("spend", 2), ("dollar", 2), ("revenue", "revenue"), ("compare campaign", "revenue"),
                ("redeem", 1), ("redemption", 1), ("likely to use", 1))


def pages_for(calls, question: str) -> list:
    """Which deep-dive pages are worth offering after an answer: the measures the calculations used, else
    whatever the question's words point at. Most relevant first, at most two."""
    found = []
    for _name, form, _result in calls:
        page = MEASURE_PAGE.get((form or {}).get("measure"))
        if page is not None and page not in found:
            found.append(page)
    if not found:
        text = question.lower()
        found = [page for word, page in KEYWORD_PAGE if word in text][:1]
    return found[:2]
