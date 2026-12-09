"""All modelling assumptions in one place."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


@dataclass(frozen=True)
class Settings:
    seed: int = 7

    # ---- simulated world
    n_suppliers: int = 300
    n_products: int = 60
    n_quarters: int = 24                    # 6 years, quarterly contracts
    test_quarters: int = 4                  # last year is held out
    countries: tuple = ("US", "India", "China", "EU")
    country_mix: tuple = (0.35, 0.30, 0.15, 0.20)

    # ---- sourcing economics (per quarter)
    fixed_cost: float = 4_000.0             # qualification, audits and contract admin per supplier-product
    min_share: float = 0.15                 # a contracted supplier gets at least 15% of the volume
    flex_share: float = 0.30                # a healthy supplier can ship 30% more than its allocation...
    flex_premium: float = 1.15              # ...at a 15% premium (expedite)
    spot_share: float = 0.25                # the spot / grey market can cover 25% of demand...
    spot_multiple: float = 2.5              # ...at 2.5x the reference price
    penalty_multiple: float = 4.0           # value of a unit not supplied (x reference price)
    critical_penalty_multiple: float = 10.0 # for critical drugs

    # ---- optimizer
    n_scenarios: int = 100
    cvar_alpha: float = 0.95                # resilience is measured on the worst 5% of futures
    cvar_target: float = 0.012              # default: worst-5% average unmet demand <= 1.2%
    frontier_targets: tuple = (0.03, 0.022, 0.017, 0.014, 0.012, 0.010)
    time_limit: int = 60                    # seconds per solve
    mip_gap: float = 0.002

    # ---- evaluation
    n_eval_futures: int = 2_000             # Monte Carlo futures per test quarter (true process)

    critical_classes: tuple = field(default=("anti-infective", "oncology", "anesthesia", "cardiovascular"))


SETTINGS = Settings()
