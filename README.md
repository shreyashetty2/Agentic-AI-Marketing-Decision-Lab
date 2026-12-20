# Agentic-AI-Marketing-Decision-Lab
Agentic AI Marketing Decision Lab capstone project with TD Bank

Columbia University · ENGI E4800 Data Science Capstone · Fall 2026

> **Status:** Draft. Structure, methods, and tooling will evolve as the project develops.

---

## Overview

Marketing teams rely on predictive models to decide who should receive a campaign, but building those models takes many steps, and their outputs are often hard for business users to act on.

This project builds an **Agentic AI Marketing Decision Lab**, an end-to-end decision-support prototype with three parts:

1. **Predict campaign response** using historical retail transaction and marketing data.
2. **Use specialized AI agents** to support the modeling lifecycle (data ingestion → feature engineering → model development → model evaluation).
3. **Deploy the model in an interactive Decision Lab**, where business users run what-if scenarios. An LLM-powered **Decision Support Agent** explains predictions, compares scenarios, and recommends actions.

## Research Questions

1. Can specialized AI agents improve the efficiency and quality of predictive model development?
2. How accurately can campaign response be predicted from historical retail and marketing data?
3. Which customer and campaign characteristics are most predictive of campaign response?
4. Can a generative-AI Decision Support Agent improve interpretation of model outputs?
5. Does an AI-assisted decision-support platform improve business users' ability to evaluate alternative marketing strategies?

---

## Data

We use **dunnhumby — The Complete Journey**: about 2 years (102 weeks) of household-level transactions for about 2,500 frequent-shopper households, plus demographics, campaigns, coupons, and promotions.

**The raw data is not stored in this repo.** Each team member must request access from [dunnhumby Source Files](https://www.dunnhumby.com/source-files/) and place the CSVs locally (see [Setup](#setup)).

| Table | Grain (one row =) | Role |
|---|---|---|
| `transaction_data` | product line on a receipt | Core purchase behavior |
| `hh_demographic` | household (subset only) | Customer attributes |
| `campaign_table` | household × campaign received | Marketing exposure |
| `campaign_desc` | campaign (30 total) | Campaign type & timing |
| `coupon` | coupon × eligible product | Campaign offer content |
| `coupon_redempt` | coupon redemption | Campaign response |
| `product` | product | Product hierarchy |
| `causal_data` | product × store × week on promo | In-store display / mailer |

**Main join keys:** `household_key`, `campaign`, `product_id`, `coupon_upc`, `(product_id, store_id, week_no)`.

### Known data caveats
- **Demographics are partial.** Demographics exist for only a subset of households (801 of 2,500, 32%), so any demographic analysis is a subsample analysis.
- **The user guide's `hh_demographic` variable table is incorrect.** Use the actual CSV headers.
- **Discount columns are stored as negative values.** `sales_value` is what the retailer receives, not what the customer paid, and already has the retailer's coupon-match discount reflected in it — subtracting `coupon_match_disc` again double-counts it. (Caught in the proposal's original net-revenue formula; Model 2 now uses `sales_value` directly.)
- **TypeA exposure is unobservable.** Each TypeA household receives only 16 coupons, personally selected from a pool of ~181–209 products (about 8% of the pool), and which 16 is not recorded. Model 2 and Model 3 scope their campaign-related/eligible-product targets to TypeB/TypeC campaigns for this reason; TypeA remains an open methodological question for both.
- **Campaigns overlap heavily and aren't in date order.** 74 of 435 campaign pairs overlap in time. Train/test splits must be built by date (`START_DAY`), not by campaign ID.
- **Campaigns are targeted, not randomized.** Response estimates are predictive, not causal. (Confirmed directly in the data for the uplift model: treated households spend ~4.6x more, pre-campaign, than control households.)
- **`day` and `week_no` are relative indices, not calendar dates.**

---

## ML Questions

### Prediction Question 1: Campaign Response Probability
For a given household level and campaign, what is the probability that the household will redeem at least one coupon from that campaign?
- Unit: one household and one campaign.
- Output: a probability from 0% to 100%.
- Example: Household 1234, TypeB campaign: 34% chance of redeeming.
- Training data: 7,208 past household-campaign mailings, of which 889 (12.33%) had at least one redemption — matches the original proposal exactly.
- Population: 2,500 households, 2 years (711 days) of history, demographics available for 801 (32%).

**Redemption rate by campaign type** (confirms why campaign type is a key feature):

| | TypeA | TypeB | TypeC |
|---|---|---|---|
| How coupons are assigned | Personalized — 16 coupons picked from a larger pool | Everyone in the campaign gets **all** of the campaign's coupons | Everyone in the campaign gets **all** of the campaign's coupons |
| Coupons per campaign | 181–209 in the pool (household sees 16, ~8%) | 2–33 | 1–34 |
| Number of campaigns | 5 | 19 | 6 |
| Typical length (days) | 41–56 (median 48) | 33–62 (median 33) | 33–162 (median 65) |
| Mailings (household × campaign) | 3,979 (55% of all) | 2,655 (37%) | 574 (8%) |
| Mailings per campaign (avg) | ~800 | ~140 | ~95 |
| Redemption rate | **16.0%** (635 of 3,979) | **7.9%** (210 of 2,655) | **7.7%** (44 of 574) |
| Share of all redeemers | 71% | 24% | 5% |

**Files needed (all verified against real row counts):**

| File | Rows | Role | Needed? |
|---|---|---|---|
| `campaign_table` | 7,208 | Defines rows: who was mailed which campaign | Required |
| `campaign_desc` | 30 | Campaign type, start/end day (the time cutoff) | Required |
| `coupon_redempt` | 2,318 | Defines label: did the household redeem? | Required |
| `transaction_data` | 2,595,732 | Purchase history, main source of features | Required |
| `product` | 92,353 | Product categories for category/brand features | Required |
| `coupon` | 124,548 | Which products each campaign's coupons cover | Required |
| `hh_demographic` | 801 | Demographic features for the 32% who have them | Optional |
| `causal_data` | 36,786,524 | In-store displays and weekly mailer features | Not for v1 |

### Prediction Question 2: Expected Financial Value
For a given household and campaign, what is the expected net revenue the household will generate from campaign-related products if they engage with the campaign?
- Unit: one household and one campaign.
- Output: a continuous dollar amount ($).
- Example: Household 1234, TypeB campaign: Expected net value of $42.50.
- **Target (corrected from the original proposal):** sum of `SALES_VALUE` for campaign-related products during `START_DAY`–`END_DAY`. `SALES_VALUE` is used **directly**, with no further subtraction — the original proposal's formula subtracted `COUPON_MATCH_DISC` again, but that discount is already reflected in `SALES_VALUE`, so subtracting it double-counts it (see [Known data caveats](#known-data-caveats)).
- **Predictive model:** regression on redeemed household × campaign pairs.
- **Defining campaign-related value:**
  - **TypeB/TypeC only:** 254 redeemed pairs with known coupon exposure — a clean, well-defined campaign-related-product target.
  - **TypeA:** the exact 16 coupons each household received are unobserved, so household-level product exposure is uncertain. Open methodological question: investigate alternative ways to operationalize the Model 2 target for TypeA.

**Finding: usual spend is hard to beat, so Model 2 stays a simple line on it.** On 254 rows, none of the larger models tried (more features, log target, tuned random forests, LightGBM, campaign-level and household-level columns) beat the "usual spend" benchmark reliably. Usual spend is the household's weekly spend on the campaign's products in the 26 weeks before cutoff × campaign weeks. The model in use (`src/modeling/model2_value.py`, final 11/5) is a one-feature least-squares line: **expected spend = $9.68 + 0.70 × usual spend**. Evaluated walk-forward (each campaign predicted only from earlier campaigns, 194 rows), it cuts mean absolute error from $10.40 to $9.81, and its predictions add up to 92–95% of actual spend. The earlier median line (0.79 × usual spend + $6) had a similar error but added up to only 78–80% of actual spend, which matters when the Decision Lab sums predictions. On the held-back campaigns 23–25 it beats usual spend by $1.24 per household (not reliably), and all models under-predict those later, higher-spending campaigns. Final report: `reports/model2_final_report.md`; every alternative: `docs/agent_design/modeling_agent_model2_design.md`.

### Prediction Question 3: True Incremental Uplift
For a given household and campaign, how much does receiving the campaign actually increase the household's likelihood of purchasing the targeted products, compared to their baseline behavior if we sent them nothing?
- Unit: one household and one campaign.
- Output: an incremental probability percentage (which can be positive, zero, or negative).
- Example: Household 1234, TypeB campaign: +12% incremental lift (meaning the household already had a 40% organic chance to buy the product, but the campaign pushes their total probability to 52%).

**Modeling objective:** estimate the *incremental* effect of mailing a campaign — how much more likely a household is to buy eligible products *because of the mailer*, beyond their organic baseline habit (what they'd buy anyway) or their response to in-store promotions.

**Observation level:** one household × one campaign — **scoped to TypeB/TypeC campaigns** (25 of 30 campaigns, 3,229 mailings, 45% of all mailings).
- *Scope rationale:* TypeB/TypeC households receive every coupon in the campaign, so we know exactly what they could redeem. TypeA households receive only 16 untracked coupons from a pool of 17,000–35,000 products — testing the full pool as "eligible" produced a 96% false-positive conversion rate in trial testing, since that's effectively measuring "did this household shop at all." TypeA is out of scope for v1.

**Target/outcome:** binary (1/0) — did the household purchase an eligible product (`PRODUCT_ID`s from `coupon`) during the active campaign window, **excluding** purchases that occurred while the product was concurrently featured on an in-store display or in a weekly mailer/circular (the `causal_data` confounder filter)?

**Data feasibility — treatment, control, and the confounder:**
- **Treatment group:** households mailed this campaign (verified against `campaign_table`).
- **Control group:** households not mailed this campaign, and not mailed any other campaign whose window overlaps it (verified against `campaign_table` + `campaign_desc`, since campaigns overlap heavily — see [Known data caveats](#known-data-caveats)).
- **Confounder filter:** `causal_data` joined to `transaction_data` on shared `PRODUCT_ID`/`STORE_ID`/`WEEK_NO` keys flags purchases driven by in-store displays or circulars, isolating direct-mail influence from baseline organic habit and store-level promotions.
- **Limitation:** campaign targeting is non-random — treated households spend ~4.6x more, pre-campaign, than control households. This is framed as **uplift modeling that adjusts for observed confounders**, not a randomized-experiment causal estimate.

**Methodology:** started as a T-Learner (two-learner) architecture — Model T (treated households) and Model C (control households) trained independently; `Uplift = P(buy | Treatment) − P(buy | Control)`. Preferred over a single (S-learner) model, which tends to ignore the treatment flag when it's dominated by strong baseline features like past spend. As of 10/21, the model in use is an **X-learner** built on top of the same idea: it corrects for the fact that treated and control households are mailed at a roughly 12:1 ratio, which the plain T-learner doesn't account for. 5 approaches were compared head to head (plain T-learner, a propensity-weighted T-learner, X-learner, a doubly-robust/AIPW learner, entropy balancing); the X-learner was the only one with a real, positive gain on test campaigns that also held up directionally on a genuinely held-out check. Full comparison: [`reports/model3_candidate_comparison.md`](reports/model3_candidate_comparison.md).

**Evaluation:** Qini Curve (uplift cumulative gain), propensity-weighted and computed within each campaign (`ipw_stratified_qini`) rather than pooled across the whole population — the pooled version mostly measures who the retailer chose to mail, not what the mailer did. Standard ROC-AUC is invalid here because real-world counterfactuals can't be observed directly (a household can't be simultaneously mailed and not mailed). An E-value sensitivity check (currently 1.35) is also reported alongside the Qini score, quantifying how strong an unmeasured confounder would need to be to fully explain the result away.

**Key business finding (the value-add over Model 1):** current campaigns disproportionately target the heaviest, most loyal spenders, who tend to buy the product anyway — a propensity model (Model 1) would misallocate budget to them because their overall purchase probability is high. Untargeted, moderate-spending households show the largest actual response gap between "mailed" and "not mailed." Uplift modeling isolates this true incremental impact to drive real incremental revenue, which Model 1 alone cannot surface.

**Does targeting add lift, and does it vary by household spend level?** Both tested directly on the full 43,396-row dataset (`src/modeling/model3_uplift.py`). A two-proportion z-test confirms the raw treated-vs-control gap isn't noise (49.4% vs. 13.8%, z=52.5, p≈0) — though that raw gap is still confounded by non-random targeting. Splitting households into thirds by historical spend (cutoffs from the treated group's own distribution, so each third has a comparable number of treated households) shows uplift falling monotonically as spend rises: ~26% incremental lift for low-spend households, ~14% for medium, down to ~9% for the heaviest spenders — and the trained T-learner reproduces the same ordering on held-out campaigns.

**Redemption-segmentation finding:** the main outcome above counts *any* qualifying purchase as a campaign success, including households who bought the product without ever using the coupon — direct evidence they'd have bought it anyway. `bought_campaign_product_without_redemption` (Feature Agent 2B, Model 3's second sensitivity label) isolates this directly: of the 1,596 treated TypeB/C households who bought an eligible product, only 189 (11.8%) did so via an actually-redeemed coupon — the other 1,407 (88.2%) bought it without ever touching the coupon. This is direct, observed confirmation of the spend-tier finding above, not an inference.

---

## System Flow & Architecture

One shared agent pipeline answers all three prediction questions — every agent does the same job, in the same way, for every model; only the instructions it receives (which campaigns, which rows, which target, which evaluation metric) change per model. Core computation stays in deterministic, tested Python functions; agents orchestrate those tools and produce reports, which keeps results reproducible and agent performance measurable.

```
Raw data (8 dunnhumby CSV files)
   │
   ▼
Step 1: Data Agent
   │
   ▼
Step 2: Feature Agent
   │
   ▼
Step 3: Modeling Agent
   │
   ▼
Step 4: Evaluation Agent  ──(feedback)──▶ back to Step 2 or Step 3
   │
   ▼
Step 5: Scoring
   │
   ▼
Step 6: Decision Lab (application)
   │
   ▼
Step 7: Decision Support Agent
```

**Step 1 — Data Agent.** Input: raw CSV files. Task: cleans and checks all 8 files against one shared rulebook (expected columns, checks, whether to fix/flag/stop) — for example, that every redemption matches a campaign the household was mailed, and that demographics exist for only 801 of the 2,500 households. Decides: which issues to fix automatically and which to flag for team review. Output: clean tables and a data quality report, sent to the Feature Agent. **Progress:** first-draft ingestion script built and run successfully on all 8 real files (2.6M transaction rows, 36.8M display/mailer rows).

**Step 2 — Feature Agent.** Input: clean tables. Task: builds one shared table of 75,000 rows (2,500 households × 30 campaigns), holding each household's pre-campaign behavior (spend, visits, past redemptions, category affinity) plus every model's target column. Decides: which household features to build. Output: training table, sent to the Modeling Agent. Each model's instructions pick which campaigns, rows, and target column to use:

| Model | Campaigns | Rows | Target column |
|---|---|---|---|
| 1. Response | All 30 | Mailed: 7,208 | Redeemed (yes/no) |
| 2. Expected value | All 30 (or TypeB/C) | Redeemed: 889 (TypeB/C: 254) | Spend on campaign products ($) |
| 3. Uplift | TypeB/C only (25) | Mailed and not mailed: 43,396 | Bought a campaign product (yes/no) |

**Step 3 — Modeling Agent.** Input: training table. Task: reshapes the table for the model type being trained (e.g. yes/no columns and similarly-scaled numbers for logistic regression; near-as-is for a boosting model — same information, different format), then trains and tunes on the earlier campaigns. Decides: which model(s) to try and how to tune them. Output: trained model(s), sent to the Evaluation Agent.

**Step 4 — Evaluation Agent.** Input: trained model(s). Task: tests on the later campaigns and compares against a baseline. Decides: approve, or send feedback back to Step 2 (features) or Step 3 (modeling). Output: feedback, or the final model and an evaluation report, sent to Step 5.

| Model | Modeling instructions | Evaluation instructions |
|---|---|---|
| 1. Response | Yes/no models (e.g. logistic regression, LightGBM) | Redeemers caught in the top 20%, vs. "redeemed before" |
| 2. Expected value | Dollar models (e.g. linear regression) | Average dollar error, vs. usual spend |
| 3. Uplift | Two models (mailed, not mailed); uplift = difference | Qini curve, vs. random targeting |

**Step 5 — Scoring.** Input: final model(s) and each household's latest data. Task: calculates each model's score for every household, for a new campaign of each type (TypeA, TypeB, TypeC). Output: household scores, used by the Decision Lab.

**Step 6 — Decision Lab (application).** Input: the marketer's choices (campaign type, number of households to target). Task: ranks households by score and selects the top households. Output: target list, expected number of redemptions, and expected cost of discounts.

**Step 7 — Decision Support Agent.** Input: the marketer's question in the Decision Lab, e.g. "How many more redemptions would we get by targeting 1,000 households instead of 500?" Task: retrieves the relevant results and explains them in plain language. Decides: which results answer the question. Output: answer shown in the Decision Lab.

**Why each agent is shared, not model-specific:**

| Agent | Shared because... |
|---|---|
| 1. Data | All three models use the same data files, so the cleaning rules are the same. |
| 2. Feature | One shared table of household features serves all three; each model keeps only its own campaigns, rows and target. |
| 3. Modeling | Same steps (reshape the data, train, tune); the instructions say which kind of model to build. |
| 4. Evaluation | Same steps (test on later campaigns, compare with a baseline); the instructions say how to measure success. |
| 5. Scoring | Runs any approved model the same way; each model adds one score column. |
| 6. Decision Lab | One application; each score is a column it can rank by or add up. |
| 7. Decision Support | Same tools to look up and explain results; it is told what each score means. |

Model 3 plugs its own method (two models: mailed and not mailed) and its own evaluation (Qini curve) into the same shared Modeling and Evaluation agents — no model-specific agent classes needed.

### Notes
- **Prediction timing:** if predictions are made immediately before a campaign starts, household features must use only data available before `START_DAY` (no leakage).
- **Evaluation benchmark:** compare each model's performance against random selection and a simple rule based on past redemptions.
- **Agent decisions:** which data issues can agents handle automatically, and which should be flagged for team review?
- **Potential ultimate business Qs answered (tentative):** once deployed, the Decision Lab should answer strategic questions in natural language, e.g.:
  - *Targeting strategy:* "Which demographic segment (e.g., Homeowners with Kids in Group 4) yields the highest response rate for TypeA campaigns?"
  - *Model explainability:* "Why did the model predict this customer has a 10% chance of redeeming the frozen pizza coupon?" (the agent explains the household has no purchases in that `COMMODITY_DESC` over the last year).
  - *Scenario trade-offs (what-if):* "If we target 5,000 extra households, how does that impact our overall campaign budget?" (the agent projects the increase in `COUPON_MATCH_DISC` payouts vs. the rise in `SALES_VALUE`).
  - *Omnichannel impact (tentative):* "Did featuring this product on a 'Front End Cap' in-store display increase coupon redemption compared to direct mail alone?"

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── .env.example                      # API keys / config template (never commit .env)
├── data/                             # gitignored — local raw & processed data (each member downloads their own)
│   ├── raw/
│   └── processed/
├── docs/                             # design docs, meeting notes, progress reports, presentations
│   ├── agent_design/                 # why each agent's choices were made, one doc per agent
│   │   ├── data_agent_design.md              # Step 1 — Data Agent
│   │   ├── data_agent_team_summary.md        # Step 1 — Data Agent, 5-minute team summary
│   │   ├── feature_agent_2a_design.md        # Step 2A — Feature Agent, shared-table design
│   │   └── feature_agent_2b_design.md        # Step 2B — Feature Agent, per-model table design
│   ├── weekly-meeting-notes/         # dated notes from mentor/team meetings
│   ├── weekly-progress-report/       # weekly progress write-ups
│   └── workflow-drafts-and-presentations/   # slide decks and drafts shown to mentors
├── notebooks/                        # EDA and experiments (for any trial and pre-final notebooks prefix with name + number, e.g. john_01_eda.ipynb and remaining ones name based on function)
├── reports/
│   └── figures/                      # charts used in the final report (see "Report figures" below)
├── validation/                       # Data Agent: standalone assumption-verification script + report
├── src/
│   ├── preprocessing/                # Step 1 — Data Agent: ingest.py, build_spine.py
│   ├── features/                     # Steps 2A/2B — Feature Agent: shared table + per-model tables
│   ├── modeling/                     # Step 3 — owners' models (model{1,2,3}_*.py) + Modeling Agent (agent.py, brain.py)
│   ├── evaluation/                   # Step 4 — Evaluation Agent (agent.py, metrics.py, rules.py)
│   ├── lead/                         # Lead (Data Scientist) Agent: runs the four agents in order, asks, replays past days
│   └── decision/                     # Decision Lab engine: clean table, tested menu of calculations, chat turn (assistant.py)
├── app/                              # Steps 6-7 — Decision Lab (Streamlit): views/ (pages) and lib/ (chat, charts, style)
├── scripts/                          # make_report_figures.py rebuilds the report's data figures from saved predictions
└── tests/                            # preprocessing, features, modeling, evaluation, lead, decision and app tests
```

---

## Tech Stack (proposed, TBD)

| Layer | Candidate |
|---|---|
| Language | Python 3.11+ |
| Data | DuckDB, Parquet, pandas / polars |
| Modeling | scikit-learn, LightGBM / XGBoost, SHAP |
| Experiment tracking | MLflow (optional) |
| API | FastAPI |
| UI | Streamlit (or React) |
| LLM / Agents | TBD (LLM provider and agent framework to be decided with mentors) |

---

## Setup

```bash
# 1. Clone
git clone https://github.com/shreyashetty2/Agentic-AI-Marketing-Decision-Lab.git
cd Agentic-AI-Marketing-Decision-Lab

# 2. Create environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Add data
mkdir -p data/raw
#    Download The Complete Journey CSVs and place them in data/raw/

# 4. Configure secrets
cp .env.example .env              # then fill in API keys
```

### Run the pipeline

```bash
python src/preprocessing/ingest.py       # Step 1, Data Agent: clean tables
python src/preprocessing/build_spine.py  # Step 1, Data Agent: household x campaign table
python src/features/build_2a.py          # Step 2A, Feature Agent: shared feature table + run report
python src/features/build_2b.py          # Step 2B, Feature Agent: one table per model + run report
python src/modeling/model1_baseline.py   # Step 3, Modeling Agent: Model 1 (response) classifier baseline
python src/modeling/model2_baseline.py   # Step 3, Modeling Agent: Model 2 (expected value) regressor baseline
python src/modeling/model2_value.py      # Step 3, Modeling Agent: Model 2 (expected value) line on usual spend, model in use
python src/modeling/model3_baseline.py   # Step 3, Modeling Agent: Model 3 (uplift) T-learner, quick sanity check
python src/modeling/model3_uplift.py     # Step 3, Modeling Agent: Model 3 (uplift) full model, primary build
python src/modeling/model3_redemption_analysis.py  # Model 3 redemption-segmentation analysis
python src/modeling/model3_product_lookup.py                 # Model 3: every eligible product, all campaigns, ranked + saved to CSV
python src/modeling/model3_product_lookup.py --campaign 29   # Model 3: product-level drill-down for one campaign (name, uplift, redemption use)
python src/modeling/model3_sure_things.py          # Model 3: classifier flagging likely-wasted sends among already-mailed households
python src/modeling/model1_evaluation.py           # Model 1: validate the baseline, feature importance, model x feature comparison (~4 min)
python src/modeling/model1_feature_search.py       # Model 1: which features add something beyond coupon use (~45 min; --quick ~15)
python src/modeling/model1_importance.py          # Model 1 wrap-up: which new columns matter, other kinds of model, robustness (~20 min)
python src/modeling/model1_importance.py --beyond-coupons   # Model 1: what drives the gain beyond coupon use (~2 min)
python src/modeling/model1_importance.py --summary   # Model 1: best result, drivers, held-back check, decision, from saved outputs (seconds)
python src/modeling/agent.py --model all --mode both  # Step 3, Modeling Agent: reproduce owners' numbers, forward-chain, choose (~2 min)
python src/evaluation/agent.py --model all          # Step 4, Evaluation Agent: judge each model, verdict + questions for a person
python src/modeling/brain.py --model 1              # Brain: propose what to try next (needs ANTHROPIC_API_KEY; --manual without)
python src/modeling/agent.py --model 1 --mode forward --proposals --iteration 2   # test the proposals a person approved
python src/evaluation/agent.py --model 1 --unlock   # final check, once, on the held-back campaigns
python src/lead/engine.py --model all               # Lead Agent: run only what is out of date, one summary (in Claude Code: /lead-agent run model 1)
python src/lead/engine.py --model 1 --as-of 660     # Lead Agent replay: as if today were day 660
pytest tests                             # unit tests
python tests/features/acceptance_2a.py   # real-data acceptance checks (slow, ~1 min)
python tests/features/acceptance_2b.py   # real-data acceptance checks
python tests/modeling/acceptance_agents.py   # Modeling + Evaluation Agent real-data checks (~4 min)
```

Step 2A writes `data/processed/features_household_campaign.parquet` (75,000 rows x 67 columns) and `feature_2a_report.md`. What every column means, and which ones a model may use, is in `src/features/feature_2a_spec.yaml`.

Step 2B writes `data/processed/model{1,2,3}_table.parquet` and `feature_2b_report.md`. Which rows and which answer column each model gets is in `src/features/feature_2b_spec.yaml` (why, in `docs/agent_design/feature_agent_2b_design.md`): Model 1 is 7,208 mailed rows (889 redeemed); Model 2 is 254 redeemed TypeB/C rows; Model 3 is 43,396 TypeB/C rows (3,229 treated, 40,167 clean control).

Each `model{n}_baseline.py` trains on the earliest 70% of campaigns (by `start_day`), tests on the rest, and writes `model{n}_baseline_report.md` next to the tables. All three use the same features and model settings; each is compared against the baseline in the [evaluation table](#system-flow--architecture) — Model 1 against the "redeemed before" rule (redeemers caught in the top 20%), Model 2 against usual spend (average dollar error), Model 3 against random targeting.

### Run the Decision Lab

The app's numbers come from `data/processed/`, which isn't in git. Two people get the same answers only when they read the same data. So for a demo, use the hosted app, where everyone reads one copy. Run it on your laptop to develop or test.

**Hosted:** the `decision-lab` Cloud Run service (us-east1), open to anyone with the link: https://decision-lab-602945884500.us-east1.run.app (no sign-in; it only holds the public, anonymized dunnhumby data).

**On your laptop:**

```bash
# 1. Bring data/processed up to date: the agents' latest outputs, plus the product summary the chat quotes
python src/lead/engine.py --model all
python src/modeling/model3_product_lookup.py
#    (or copy the team's copy, if you have access: python scripts/sync_processed.py gs://capstone-decision-lab-data)

# 2. Sign in to Google once, so the chat can call Gemini
gcloud auth application-default login

# 3. Use a Google Cloud project you're allowed to bill (your own course credit), with Vertex AI turned on
gcloud services enable aiplatform.googleapis.com --project YOUR_PROJECT_ID
export GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID

# 4. Run it
streamlit run app/Overview.py

# 5. Check the chat gives the expected answers: 33 questions, a few cents
python scripts/eval_decision_lab.py
```

The numbers in an answer are computed by code, so the same question on the same data always gives the same numbers. The wording comes from Gemini and can change a little between runs. How the chat works is in `docs/agent_design/decision_lab_design.md`.

### Report figures

Rebuilt from the Modeling Agent's saved open-campaign predictions by `python scripts/make_report_figures.py` (the locked campaigns are never read).

**How the Decision Lab answers a question** (example: campaign 18, top 20% of its list: 227 of 1,133 households, 119 forecast redemptions, 127 of 214 redeemers reached):

![How the Decision Lab answers a question](reports/figures/fig2_decision_lab_architecture.png)

| File | What it shows |
|---|---|
| `reports/figures/fig1_model1_capture.png` | Model 1: share of redeemers reached at each mailing depth (5% to 50% of each campaign's list), open campaigns 8 to 20. Baseline forest 61.3% on average, lean logistic 63.8%, "redeemed before" rule 50.2%, random 27.5%. |
| `reports/figures/fig2_decision_lab_architecture.png` | The four steps of a chat answer and the one clean table underneath. |
| `reports/figures/fig4_model3_xlearner_qini.png` | Model 3: Qini curve of the X-learner now in use (weighted, open campaigns): +2.0 extra buyers per 100 mailed over random (range -0.6 to +4.5, not yet conclusive), against +0.65 for the original T-learner and +1.85 for "lowest spenders first". |
| `reports/figures/model3_qini_curve.png`, `model3_uplift_qini_curve.png` | Early, unweighted Qini curves of the original T-learner (70/30 split). They predate the X-learner; only the first is used in the report appendix. |

---

## Evaluation

**Quantitative**
- **Model performance:** AUC, PR-AUC, precision, recall, F1, lift / gains by decile, calibration
- **Improvement over baselines:** e.g., logistic regression, simple RFM rules
- **Agent task success:** each agent's steps completed correctly
- **Scenario simulation:** what-if scenarios execute correctly
- **API/app:** responsiveness and reliability

**Qualitative**
- **Agent usefulness:** how much the agents help across the modeling workflow
- **Decision Lab:** usability
- **LLM explanations:** clarity, usefulness, and **factual consistency** (claims checked against model outputs)
- **Scenario comparison:** whether users can compare scenarios and understand the trade-offs

## Limitations & Responsible Use

- **Predictive, not causal.** Campaign targeting was non-random, so what-if outputs are *model-projected responses*, not measured causal effects.
- **Assumed costs.** The dataset has no cost or margin data, so budget and ROI scenarios rely on user-specified assumptions.
- **LLM grounding.** LLM outputs must be grounded in model and API results, and ungrounded claims are treated as errors.
- **Data license.** The dataset is used under dunnhumby's terms and is not redistributed in this repository.

---

## Team

| Name | UNI | Primary Focus |
|---|---|---|
| Yuxin Cai | yc4763 | Model 2 (Expected Financial Value) |
| Pranav Jain | pj2459 | Agent architecture (Modeling, Evaluation & Lead Agents) |
| Shreya Shetty | svs2148 | Model 3 (True Incremental Uplift) |
| John Won | jjw2206 | Model 1 (Campaign Response Probability) |
| Zhiyan Yang | zy2745 | Data Agent |

**Mentors (TD Bank):** Shira Appelbaum, Elif Ulusal
**Course:** ENGI E4800, Columbia Data Science Institute

## Contributing

**No direct commits or pushes to `main`, ever — PRs only.** This is a hard rule, not a suggestion, so two people working on the same table (e.g. Feature Agent 2B) don't silently overwrite each other or create conflicting commits on main.

1. Branch from `main` using `<type>/<your-name>/<short-description>` — type is `feature`, `docs`, or `fix`; name is your first name, lowercase (e.g. `feature/shreya/feature-agent-2b`, `docs/pranav/readme-run-pipeline`). This makes it obvious at a glance who owns a branch and what it's for.
2. Commit and push your branch, then open a pull request into `main`.
3. Get at least one reviewer's sign-off before merging. Only merge your own PR after that.
4. Never commit raw data, `.env`, or API keys.
5. Clear notebook outputs before committing.

**Branch protection on `main` is active and enforced by GitHub**, not just convention: direct pushes are rejected, a PR is required, and at least one other collaborator's approval is required before merging — including for the repo owner. Force-pushes and branch deletion on `main` are also blocked. (This repo is public, which is what makes free branch protection available; see **Settings → Branches** to view or adjust the rule.)

## Timeline

| Milestone | Date |
|---|---|
| Kickoff with mentors | Week of 9/14 |
| Midterm report | 11/8 |
| Poster session | 12/14 |
| Final report | 12/20 |

### Progress so far

Matches the team's own weekly progress reports (`docs/weekly-progress-report/`) — every person, every week.

| Week | Goals achieved |
|---|---|
| 3 (week of 9/22) | **John:** authored the initial README, repo scaffolding, coordinated mentor meetings. **Claudia:** reviewed the dataset structure to scope the campaign-response label. **Pranav:** EDA across all datasets; defined the primary prediction question and drafted the first agent-architecture flow. **Shreya:** mapped the full relational structure across all 8 files, created the GitHub repo, wrote and finalized the "Capstone Flow and Prediction Questions" report, designed Prediction 2 and Prediction 3 from scratch, presented at the mentor meeting. **Yuxin:** reviewed table relationships, wrote notes on data quality and handoffs across agents. |
| 4 (week of 9/29) | **John:** scoped Model 1 (one row per mailing, label = any redemption, features restricted to pre-campaign data), presented at the mentor meeting. **Claudia:** wrote the Data Agent's build guideline, a verification script confirming the dataset's real numbers, and a first-draft ingestion loader; set up the repo structure. **Shreya:** pivoted Model 3 from a time-series comparison to a T-learner causal framework, proved feasibility on a test join of transactions + `causal_data`, built a diagnostic script, presented the new methodology; also helped refine Model 2's `SALES_VALUE` logic. **Pranav:** designed the full 7-step agent architecture, profiled all 8 raw tables (found zero-dollar lines carry 24% of coupon discounts). **Yuxin:** scoped Model 2 as a household-campaign regression, confirmed the `SALES_VALUE` definition, identified the TypeA 16-coupon limitation. |
| 5 (week of 10/6) | **Shreya:** built Feature Agent 2B (per-model leakage-checked tables) and Model 3's baseline T-learner, confirming campaign targeting is non-random (treated households spend ~4.6-4.75x more pre-campaign); restructured the repo (`docs/`, `src/`) and set up PR-based branch protection. **John:** designed Model 1's evaluation plan (3 checks before trusting the baseline). **Yuxin:** built and merged the Model 1 and Model 2 baselines on Feature Agent 2B's tables (PR #8), ran the full pipeline end to end. **Pranav:** built Feature Agent 2A, the shared 75,000-row feature table all 3 models filter from, with a leak test on every run. **Claudia:** built the Data Agent end to end (ingestion, the 75,000-row household x campaign table, 34 cross-table checks, 23 passed/7 flagged). |
| 6 (week of 10/13) | **Shreya:** Model 3's full uplift model on the complete dataset, the redemption-without-coupon finding (88.2%), product-level and demographic segmentation, design doc and tests. **John:** merged Model 1's evaluation (PR #11) — 57.0% vs. 48.2% redeemer capture, found coupon-use frequency drives nearly all the signal. **Yuxin:** tested 29 Model 2 alternatives, merged the calibrated usual-spend model (PR #17) that cut average error from $10.40 to $9.72. **Pranav:** built the Modeling Agent and Evaluation Agent (shared orchestration for all 3 models) plus the "brain" improvement-proposal mechanism. **Claudia:** replaced fixed outlier cutoffs with data-derived ones, separated non-merchandise lines, drafted an autonomy policy, moved the Data Agent into `src/preprocessing`. |
| 7 (week of 10/20) | **Shreya:** signed off on the propensity-weighted Qini metric; investigated and quantified Claudia's gas/misc spend concern; ran 5 causal-inference approaches (weighted T-learner, X-learner, doubly-robust/AIPW, entropy balancing), caught and fixed 2 real bugs, adopted the X-learner as Model 3's model in use; added an E-value sensitivity check and a standalone "sure things" classifier; tested the new Lead Agent and gave feedback. **John:** built an automated feature search across 38 candidates, added 18 new columns to Feature Agent 2A, 3 alternatives beat the baseline for the first time (PR #29). **Yuxin:** tested 10 Model 2 candidates against 3 explicit replacement rules; none passed, pointing to data size as the real limit (PR #30). **Pranav:** designed and built the Lead Agent, the single front door that runs all 4 other agents and explains results in plain language; its replay caught a real data surprise (a mislabeled "VIDEO" department). **Claudia:** closed 4 Data Agent follow-ups — missing-quantity investigation, a `quantity_imputed` default, documented evidence for the typo rules, and an off-by-default switch to exclude gas/misc lines from spend. |
| 8 (week of 10/27) | **Shreya:** made Model 3's confounder feature household/store-specific instead of campaign-wide (1,240 distinct values instead of 25; 21 of 25 campaigns used to score a flat 1.0), and the confound-aware X-learner became the best-scoring candidate tried so far (+0.0077 to +0.0111), still not adopted pending a genuinely fresh held-out check; deliberately did not re-spend the one locked-campaign check a 4th time; built and locally verified a first GCP deployment for the Lead Agent (Dockerfile, entrypoint, full deployment plan). **John:** continued wrapping up Model 1: three coupon-habit columns carry most of the gain from the new features, demographics add little, and several other model types perform about the same, so for now the baseline stays with a simpler log-scaled logistic model kept as the alternative; began looking at what drives the gain beyond coupon use. **Yuxin:** settled Model 2 on a simple baseline built on usual household spend, aligned her script with the agents' default implementation, and started the final held-out validation and report; began testing the household-specific promo-share feature. **Pranav:** tested the Lead Agent end to end as a new data scientist would and asked it to improve Model 1; it caught that its own earlier explanation was wrong (a log-scaled logistic model beats the forest by 3.0 points on the same 11 columns) and, on five one-change tests, found the gain only becomes real with the new column groups combined (+2.7); started the design thinking for the Decision Lab, a front door for marketers that hides model details. **Claudia:** framed the remaining Data Agent items as decisions for the advisors and the team (gas and miscellaneous lines, free items, a small non-merchandise coupon commodity; the exclusion switch is built and off by default) and offered to take on the Lead Agent integration for the live demo. |
| 9 (week of 11/3) | **Shreya:** built the first version of the Decision Lab, a multi-page Streamlit app over all three models with an overview, a page per model and an "Ask the Decision Lab" chat on Gemini (Vertex AI) that answers only from numbers the models already computed; added Model 2 to the chat; drafted Model 3's midterm report section and merged the full team sections into one midterm report. **John:** wrapped up Model 1: other model types all scored about the same (so the data, not the model, is the limit), the baseline stays in use with the log-scaled logistic model kept as the alternative, and three coupon-habit columns carry most of the gain from the new features. **Yuxin:** finalized Model 2 as a one-feature line on usual spend (expected spend = $9.68 + 0.70 × usual spend) and wrote its final report. |
| 10 (week of 11/10) | **Shreya:** hosted the Decision Lab on Google Cloud Run behind Google sign-in with a data sync from cloud storage, and redeployed it after finding the live version was out of date; switched the pages and chat to plain model names (Redemption Likelihood, Spend Forecast, Campaign Uplift); added lookups for a specific household and tested that the chat refuses questions it should (such as nonexistent campaigns); finalized the midterm report. **John:** built the slide deck for the Initial Approach presentation and reviewed the final Model 1, Model 2 and Decision Lab work. **Yuxin:** finished the Model 2 sections of the midterm report and documented how Model 2 plugs into the Decision Lab (expected revenue = Model 1's redemption chance × Model 2's expected spend). **Pranav:** built the "who to mail" scoring step (`src/scoring/mailing.py`) and a Plan a Mailing page: across the 13 test campaigns, mailing the top half of the list reaches 594 of 707 redeemers (84%) against about 354 at random; added 31 tests; found that the Redemption Likelihood page mixed scores from several models. **Claudia:** finished her midterm report parts and Appendix F (full decision log), checked that the conflicting in-store promotion records barely touch Model 3 (0.09% of eligible product-weeks), and built a first LLM review step for the Data Agent (matched the rules on 30 of 31 lines). |
| 11 (week of 11/17) | **Shreya:** made the chat readable for non-technical users (what campaign Types A, B and C mean, plain-language terms, real counts such as 889 redemptions in 7,208 mailings), added a "New here?" guide to every page, fixed the empty "would buy anyway" answer by saving the sure-things classifier's per-household chances, tested about 60 mentor-style questions (all 33 of the team's set pass against live Gemini), fixed a missing system library that broke the hosted chat, and presented Model 3 and the Decision Lab. **John:** moved Model 1 into the Decision Lab with a mailing planner (pick a campaign and how much of its list to mail) and confirmed its numbers match the Evaluation Agent; presented Model 1. **Yuxin:** presented Model 2 and checked the Lab's expected revenue against what households actually spent in 8 test campaigns (dollar totals run about 20 to 30% high, and ranking by expected revenue does not beat ranking by redemption chance alone). **Pranav:** built one clean table (a row per household per campaign with each model's score) and a menu of tested calculations so Gemini only turns a question into a request and tested code does the maths; every page now shows the model in use; 33 test questions pass against live Gemini. **Claudia:** piloted the LLM review layer for the Data Agent (matched the rules on 30 of 31 lines, repeated answers agreed on all 31) and prepared slides 1 to 4. |
| 12 (week of 11/24) | **Shreya:** added "who to target and who to avoid" for new campaigns in the chat, sure-thing answers that carry the classifier's own accuracy (top fifth right 72.9% against a 53.8% base rate), a Compare Campaigns page with expected revenue per campaign, and a Lead Agent fix and full re-run (headline numbers held: 61.3%, $8.71, +2.0 per 100); redesigned the interface in a TD-style green theme with a top navigation bar, a Home page and a side chat on every page, and rebuilt Campaign Uplift with 15+ filters and six tabs; 108 tests pass. **John:** reviewed the interface refresh, reproduced the expected-revenue accuracy check, added a note to the planner to use it to choose who to mail, and updated the Lead Agent's saved Model 1 measure. **Yuxin:** confirmed the $8.71 spend error on the overview, fixed wording that described the forecast as spend "if mailed" instead of "if redeemed", and broke down the expected-revenue gap (redemptions about 15% high, spend per redeemer about 7% high, plus a spend line fit partly on later campaigns). **Pranav:** stress-tested the chat with rephrased questions and ones it should refuse; it answers what the data supports, asks when a question is unclear and says no otherwise (best month to mail, forecasts for campaigns the model does not cover, scoring new households, off-topic questions). **Claudia:** worked on connecting the Data Agent to the chat for user uploads, settled Q7b, Q5-2 and Q9, documented the Data Agent's inputs, outputs and stop conditions, and updated the report with the LLM review pilot (a lighter week because of Thanksgiving). |

Full candidate comparisons and the reasoning behind each model's current choice are published under [`reports/`](reports/); the source reports for this table are in [`docs/weekly-progress-report/`](docs/weekly-progress-report/).
