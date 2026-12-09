"""Disruption scenarios for one sourcing decision.

A scenario says how much of its committed volume each supplier actually ships next quarter.
It combines (1) each supplier's own probability of failing (risk model, or a flat average for
the no-model baseline), (2) occasional regional shocks that knock out many suppliers in one
country together, and (3) how much a disrupted supplier still ships.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_regional(status: pd.DataFrame, suppliers: pd.DataFrame, upto_t: int,
                      quarters: pd.PeriodIndex, prior_rate: float = 0.03, prior_hit: float = 0.15,
                      prior_weight: float = 20.0) -> tuple[float, float]:
    """Detect past country-wide clusters of new disruptions and estimate (rate, share hit).

    Works without knowing causes (real data has none): a country-quarter is a cluster when far
    more of its suppliers start a disruption than usual. Blended with a weak prior because only
    a few clusters are ever observed.
    """
    wide = status.pivot(index="quarter", columns="supplier_id", values="disrupted").reindex(quarters)
    arr = wide.to_numpy()[: upto_t + 1]
    starts = np.zeros_like(arr)
    starts[1:] = (arr[1:] == 1) & (arr[:-1] == 0)
    country = wide.columns.map(suppliers.set_index("supplier_id")["country"]).to_numpy()
    n_cq, hits, excess = 0, 0, []
    for c in np.unique(country):
        cols = country == c
        k = starts[1:, cols].sum(axis=1)
        base = np.median(k)
        thresh = max(4, base + 3 * max(np.std(k), 1.0))
        n_cq += len(k)
        for v in k[k >= thresh]:
            hits += 1
            excess.append((v - base) / cols.sum())
    rate = (hits + prior_rate * prior_weight) / (n_cq + prior_weight)
    hit = (np.sum(excess) + prior_hit * 3) / (len(excess) + 3)
    return float(rate), float(hit)


def sample_scenarios(p_fail: np.ndarray, country: np.ndarray, n: int, rng: np.random.Generator,
                     regional_rate: float, regional_hit: float, disrupted_frac: np.ndarray | None = None,
                     countries: tuple = ("US", "India", "China", "EU")) -> np.ndarray:
    """Return an (n, n_suppliers) matrix of delivered fractions (1 = ships everything)."""
    m = len(p_fail)
    fail = rng.random((n, m)) < p_fail
    for c in countries:
        cols = country == c
        if not cols.any():
            continue
        shock = rng.random(n) < regional_rate
        fail[np.ix_(shock, cols)] |= rng.random((shock.sum(), cols.sum())) < regional_hit
    if disrupted_frac is None or len(disrupted_frac) == 0:
        frac = rng.uniform(0.0, 0.4, (n, m))
    else:                                   # resample shipped fractions seen in past disruptions
        frac = rng.choice(disrupted_frac, size=(n, m))
    return np.where(fail, frac, 1.0)
