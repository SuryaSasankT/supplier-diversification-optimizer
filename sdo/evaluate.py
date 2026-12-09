"""Score a sourcing plan against many possible futures.

Given committed units per supplier and a matrix of delivered fractions (futures x pairs), the
second-stage response is computed exactly with a greedy rule, which is optimal here because
costs are ordered: flex from healthy suppliers (cheapest first) < spot market < not supplying.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SETTINGS, Settings
from .optimizer import penalty_per_unit


def score(offers: pd.DataFrame, products: pd.DataFrame, units: pd.Series, futures: np.ndarray,
          cfg: Settings = SETTINGS) -> dict:
    """Return per-future arrays and summary metrics for one plan."""
    F = futures.shape[0]
    prod = products.set_index("product_id")
    pen = penalty_per_unit(products, cfg)
    x_all = units.reindex(offers.index).fillna(0.0).to_numpy()
    price_all = offers["price"].to_numpy()
    cap_all = offers["capacity"].to_numpy().astype(float)
    contracted = x_all > 0.5

    total_cost = np.full(F, cfg.fixed_cost * contracted.sum())
    unmet_share = np.zeros((F, len(prod)))
    unmet_units = np.zeros(F)
    crit = []
    for j, (pid, idx) in enumerate(offers.groupby("product_id").indices.items()):
        D = float(prod.at[pid, "demand"])
        x, c, cap = x_all[idx], price_all[idx], cap_all[idx]
        a = futures[:, idx]
        shipped = a @ x
        cost = a @ (c * x)
        gap = np.maximum(D - shipped, 0.0)
        # flex: healthy contracted suppliers, cheapest first
        order = np.argsort(c)
        for k in order:
            room = np.where(a[:, k] >= 1.0, min(cfg.flex_share * x[k], max(cap[k] - x[k], 0.0)), 0.0)
            take = np.minimum(gap, room)
            cost += cfg.flex_premium * c[k] * take
            gap -= take
        spot = np.minimum(gap, cfg.spot_share * D)
        cost += cfg.spot_multiple * prod.at[pid, "ref_price"] * spot
        gap -= spot
        cost += pen[pid] * gap
        total_cost += cost
        unmet_share[:, j] = gap / D
        unmet_units += gap
        crit.append(bool(prod.at[pid, "critical"]))
    loss = unmet_share.mean(axis=1)                      # product-average unmet share per future
    k = max(1, int(round((1 - cfg.cvar_alpha) * F)))
    worst = np.sort(loss)[-k:]
    crit = np.array(crit)
    return {
        "expected_cost": float(total_cost.mean()),
        "fill_rate_units": float(1 - unmet_units.mean() / prod["demand"].sum()),
        "unmet_share_mean": float(loss.mean()),
        "cvar95_unmet_share": float(worst.mean()),
        "p_any_critical_below_80": float((unmet_share[:, crit] > 0.20).any(axis=1).mean()),
        "suppliers_per_product": float(contracted.sum() / len(prod)),
        "cost_per_future": total_cost, "loss_per_future": loss,
    }
