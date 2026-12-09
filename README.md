# Supplier Diversification Under Disruption Risk

**Which approved manufacturers should supply each generic drug, and how much volume should each get, when any of them can fail? A machine-learning model scores each supplier's disruption risk from FDA-style recall and shortage history, and a two-stage stochastic mixed-integer program picks suppliers and volumes, trading cost against resilience.**

Machine learning (scikit-learn) + operations research (stochastic MILP with a CVaR resilience constraint, solved by column generation with PuLP + HiGHS), backtested quarter by quarter over a held-out year.

![Cost vs resilience](results/frontier.png)

## Results (held-out year, 60 drugs, 300 manufacturers, simulated data*)

Each plan is scored on 2,000 futures per quarter drawn from the simulator's *true* disruption process, so results do not hinge on one lucky or unlucky year.

| Sourcing policy | Expected annual cost** | Demand supplied | Unmet demand, worst 5% of futures | Chance a critical drug gets < 80% in a quarter | Suppliers per drug |
|---|---|---|---|---|---|
| Cheapest supplier only | $32.97M | 95.5% | 8.4% | 84% | 1.74 |
| Dual sourcing 70/30 by price | $30.59M | 97.0% | 5.5% | 71% | 2.01 |
| Optimizer, average risk (no ML model) | $28.58M | 97.6% | 6.1% | 55% | 1.80 |
| Optimizer, ML risk model | $27.90M | 98.5% | 4.8% | 45% | 1.77 |
| **Optimizer, ML risk model + resilience cap** | **$28.09M** | **99.2%** | **2.9%** | **25%** | **2.12** |

**Headline:** compared with buying from the cheapest approved supplier, the full model costs **14.8% less** per year (it avoids expensive spot buys and shortfalls), cuts unmet demand in the worst 5% of futures by **65%** (8.4% → 2.9%), and cuts the chance that any critical drug runs below 80% supply from 84% to 25% per quarter. Compared with the common dual-sourcing rule it is 8.2% cheaper and roughly halves the tail shortfall.

On the disruptions that actually happened in the simulated test year, the full model supplied **99.7%** of demand (worst quarter 99.4%) vs 95.6% (worst quarter 91.1%) for cheapest-only, at 11.4% lower cost.

\* *Supplier-level purchase prices, capacities and disruption outcomes are not public, so the default run uses a built-in simulator with the same tables the openFDA loaders produce (see [Data](#data)).*
\** *Fixed contract costs ($4,000 per supplier per drug per quarter) + purchases + expedited extra volume + spot-market buys + a penalty for each unit not supplied (4x the reference price, 10x for critical drugs).*

### What drives the improvement
- **Diversify where it pays, not everywhere.** The optimizer does not simply add suppliers: the risk-neutral plan averages 1.77 suppliers per drug, fewer than the 70/30 rule's 2.01, yet loses far less. It almost always single-sources low-value non-critical drugs (1.06 suppliers on average) and splits high-value critical drugs across 2.44 suppliers on average, choosing ones unlikely to fail together.
- **Spread across countries.** Regional shocks (export bans, lockdowns) knock out many suppliers in one country at once. The ML-informed plans move volume sourced from India and China from 66% to 50% even though those suppliers are often cheaper.
- **The risk model is worth 2.4% of total cost.** With identical scenarios and solver, using supplier-specific risk instead of one average rate lowers expected cost from $28.58M to $27.90M and raises supply from 97.6% to 98.5%.
- **Resilience is cheap at the margin.** Capping the worst-5% shortfall costs **0.7%** more than the cost-minimising plan and cuts that shortfall by **38%** (4.8% → 2.9%). The frontier above shows the whole trade-off. At the tightest cap tried (1% in-sample), one of the four quarters could not meet the target because some drugs had too few healthy suppliers; the optimizer then returns the closest plan and says so.

![Policy comparison](results/policy_comparison.png)

## How it works

```
 openFDA recalls ───┐                          ┌─ disruption risk next quarter (ML) ─┐
 openFDA shortages ─┼─► supplier-quarter panel ─┤                                     ├─► scenarios ─► stochastic MILP ─► sourcing plan
 NDC directory ─────┘   (leakage-safe features)  └─ regional shock rate (detected) ───┘   (100 futures)  (PuLP + HiGHS)
                                                                                                                │
                                                                      quarterly backtest, 2,000 true futures ◄──┘
```

### 1. Disruption-risk model (`sdo/features.py`, `sdo/risk.py`)
Predicts whether a supplier that is healthy now will be disrupted next quarter.

| Model | ROC-AUC | PR-AUC (random = 0.049) | Notes |
|---|---|---|---|
| Rule: any Class I/II recall in the last year | 0.511 | 0.050 | what buyers often use |
| Logistic regression | 0.747 | 0.146 | |
| **Gradient boosting** (HistGradientBoosting) | **0.759** | **0.176** | top-10% risk list hit rate 18% (3.7x random) |

**Features:** recalls by class over 4 and 8 quarters, quarters since the last serious recall, past disruptions, long-run recall and disruption rates, shortages of drugs the firm makes, firm size (products marketed), sterile-injectable share, country. All use only information published before the decision; a unit test scrambles every later record and checks the features do not change.

**Honest robustness check:** on five independently simulated worlds, gradient boosting and logistic regression score the same on average (ROC-AUC 0.69, range 0.62 to 0.76), both well above the recall rule (0.56). Supplier failure is only partly predictable from public records, which is exactly why the optimizer plans for scenarios instead of trusting a point forecast. The model is well calibrated (Brier score 0.044 vs 0.047 for a constant; mean predicted 5.5% vs 4.9% actual), which matters because its probabilities drive the scenarios.

![Risk model](results/risk_model.png)

### 2. Sourcing optimizer (`sdo/optimizer.py`)
Two-stage stochastic MILP, solved each quarter for all 60 drugs:

- **First stage (now):** `y[p,s]` binary, contract supplier *s* for drug *p* (fixed cost); `x[p,s]` units committed. Commitments equal demand, respect capacity, and a contracted supplier gets at least 15%.
- **Scenarios:** 100 futures sampled from the risk model, plus regional shocks (rate and size detected from past clusters of simultaneous disruptions, without needing to know causes), plus how much disrupted suppliers still ship (resampled from history).
- **Second stage (per future):** healthy contracted suppliers can ship up to 30% extra at a 15% premium; the spot market covers up to 25% of demand at 2.5x the reference price; anything left is unmet and penalised.
- **Objective:** fixed costs + expected purchase, expedite, spot and penalty costs.
- **Resilience constraint:** CVaR₉₅ of the unmet share of demand (averaged over drugs) ≤ cap, linearised with Rockafellar-Uryasev.

**Solving it.** The full model has about 300 binary and 40,000 continuous variables; HiGHS did not close it within 2 minutes because fixed costs make the LP relaxation weak. Two observations fix that:
1. Without the CVaR cap the model splits into one small MILP per drug, which solve exactly in about 6 seconds in total.
2. With the cap, drugs are linked only through the shared tail scenarios, so the model is solved by **column generation**: each column is one drug's sourcing plan; a master LP mixes plans under the CVaR cap; its dual prices identify the costly tail futures; each drug's MILP is re-solved with those futures penalised to propose better plans; a final master MILP picks one plan per drug. The LP provides a lower bound, so every answer comes with a proven optimality gap (at most 4.3% in the backtest, about 45 seconds per quarter).

![Example](results/example_product.png)

*Bupivacaine, first test quarter: the price-based rules put most or all volume on the cheapest supplier (India); the optimizer splits volume across India, China and the US, keeping a domestic supplier in the mix.*

### 3. Backtest (`sdo/backtest.py`)
The last 4 quarters are never used for training. Each quarter, every policy decides using only earlier data (rules also skip suppliers already known to be disrupted, as a buyer would). Plans are then scored on 2,000 futures from the true process and on the disruptions that actually occurred. All policies face the same futures (common random numbers), so differences come from the policies, not luck.

## Data

| Source | Used for | Access |
|---|---|---|
| **openFDA drug enforcement reports** | Recall history per firm by quarter and class (I, II, III), firm country | api.fda.gov/drug/enforcement.json, public domain |
| **openFDA drug shortages** | Shortage records per firm; a firm on an open shortage record is treated as disrupted | api.fda.gov/drug/shortages.json, public domain |
| **NDC directory** | Approved manufacturers (labelers) per generic drug and dosage form, firm size, sterile injectables | api.fda.gov/drug/ndc.json, public domain |
| Contract prices, demand volumes, supplier capacities | Costs and constraints | Not public: simulated, or bring your own |

**Simulated mode (default):** `sdo/simulate.py` creates 300 manufacturers and 60 drugs over 24 quarters. Each site has a hidden quality level and a condition that drifts over time; poor condition raises both the rate of serious recalls and the chance of a disruption, so recalls are an early warning but only a partial one. Occasional regional shocks hit many suppliers in one country together. Patterns follow the FDA's 2019 report *Drug Shortages: Root Causes and Potential Solutions* (quality problems at sites, low-price generics and sterile injectables drive most failures).

**Real-data mode:**
```bash
python -m sdo.sources --fetch recalls --fetch shortages --fetch ndc   # downloads to data/
python -m sdo.pipeline --recalls data/recalls.json --shortages data/shortages.json --ndc data/ndc.json
```
Firm names are normalised across the three sources ("Hospira, Inc." = "HOSPIRA INC"). With real data there is no "true" disruption process, so the realized backtest is the out-of-sample test, and prices, volumes and capacities are placeholders until you supply your own (clearly marked `ASSUMED` in `sdo/sources.py`). The openFDA parsers are unit-tested on records in openFDA's format; this build was produced in an environment without access to api.fda.gov.

## Run it

```bash
pip install -r requirements.txt
python -m sdo.pipeline            # about 10 minutes on 2 cores; metrics, tables and charts in results/
python -m sdo.pipeline --quick    # about 2 minutes: fewer futures, no frontier sweep
pytest -q                         # 14 tests
streamlit run app/streamlit_app.py
```

The **Streamlit dashboard** has four tabs: the sourcing plan for any drug and quarter (volume per supplier under each policy, with risk scores), the policy comparison, an interactive cost-vs-resilience frontier, and the supplier risk ranking.

## Project structure
```
sdo/
  config.py      all assumptions in one place (costs, limits, scenario counts, targets)
  simulate.py    simulated suppliers, drugs, recalls, disruptions and regional shocks
  sources.py     openFDA recalls, shortages and NDC loaders; firm-name matching; real-data world
  features.py    leakage-safe supplier-quarter features and the next-quarter disruption target
  risk.py        gradient boosting vs logistic regression vs recall rule
  scenarios.py   scenario sampling and regional-shock detection
  optimizer.py   per-drug MILPs, CVaR column generation, rule-based baselines
  evaluate.py    exact second-stage recourse for any plan on any set of futures
  backtest.py    quarterly backtest of five policies, frontier sweep
  pipeline.py    end-to-end run, results and charts
app/streamlit_app.py   dashboard (Plotly)
tests/test_core.py     no-leakage, target definition, optimizer behaviour, CVaR cap, recourse by hand, parsers
```

## Design decisions worth noting
- **Fair baselines.** An early version let the rules assign volume to suppliers already known to be down, which made them look far worse than a real buyer would do. Rules now skip them.
- **Decomposition over brute force.** Recognising that the risk-neutral model separates by drug turned a 2-minute time-out into a 6-second exact solve, and column generation made the coupled CVaR model tractable with a provable gap.
- **Out-of-sample scoring.** The optimizer sees 100 sampled scenarios; it is judged on 2,000 different futures from the true process. In-sample CVaR is optimistic (about 1.2% vs 2.9% out of sample), and the README reports the out-of-sample numbers.

## Limitations and next steps
- Results are on simulated data. Real-data mode measures recall-based risk on real firms, but prices, volumes and capacities stay assumed until you add your own.
- Shortage records are a proxy for supplier disruptions; FDA does not publish plant shutdowns directly.
- Contracts are re-decided every quarter; real contracts often run a year or more, with switching costs (a multi-period model is a natural extension).
- Next: correlated failures through shared API (active ingredient) suppliers, multi-period contracts with switching costs, and a distributionally robust version of the scenario model.

## Tools
Python · pandas · NumPy · scikit-learn · PuLP · HiGHS (Gurobi optional) · Matplotlib · Plotly · Streamlit · pytest

## License
MIT. See [LICENSE](LICENSE). Data sources are U.S. government public-domain datasets.

**Author:** Surya Sasank Tadepalli
