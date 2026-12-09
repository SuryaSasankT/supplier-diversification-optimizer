"""Quarter-by-quarter backtest of sourcing policies on the held-out year.

For each test quarter the policies decide using only data up to the previous quarter. Each
plan is then scored two ways:
  * Monte Carlo: 2,000 futures drawn from the simulator's TRUE disruption process (true
    hazards, regional shocks, shipped fractions). This measures expected cost and tail risk
    fairly, without depending on one lucky or unlucky year.
  * Realized: the disruptions that actually happened in the simulated year.
Every policy is scored on the same futures (common random numbers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SETTINGS, Settings
from .evaluate import score
from .features import FEATURES, continuation_rate
from .optimizer import optimize, rule_allocation
from .risk import RiskModel
from .scenarios import estimate_regional, sample_scenarios
from .simulate import World

POLICIES = ["cheapest_single", "dual_70_30", "milp_flat_risk", "milp_expected_cost", "milp_cvar"]


def true_futures(world: World, t: int, n: int, rng: np.random.Generator,
                 fallback: dict | None = None) -> np.ndarray:
    """(n, n_suppliers) delivered fractions for quarter t under the true process.

    Real data has no 'true' hazards; then futures are drawn from the model's own estimates
    (fallback = decision inputs), and only the realized results are a true out-of-sample test.
    """
    st = world.status
    q, q_prev = world.quarters[t], world.quarters[t - 1]
    now = st[st["quarter"] == q].set_index("supplier_id").reindex(world.suppliers["supplier_id"])
    prev = st[st["quarter"] == q_prev].set_index("supplier_id").reindex(world.suppliers["supplier_id"])
    d = world.disruptions
    started_now = set(d.loc[d["start"] == q, "supplier_id"])
    # a disruption that began earlier and is still running is already a fact at decision time
    continuing = ((prev["disrupted"] == 1) & (now["disrupted"] == 1)
                  & ~now.index.isin(list(started_now))).to_numpy()
    country = world.suppliers["country"].to_numpy()
    if np.isnan(world.regional_rate) and fallback is not None:
        return sample_scenarios(fallback["p_model"], country, n, rng, fallback["regional_rate"],
                                fallback["regional_hit"], fallback["shipped_fraction"])
    fut = sample_scenarios(now["true_hazard"].to_numpy(), country, n, rng,
                           world.regional_rate, world.regional_hit)
    fut[:, continuing] = now["delivered_fraction"].to_numpy()[continuing]
    return fut


def realized(world: World, t: int) -> np.ndarray:
    st = world.status
    now = st[st["quarter"] == world.quarters[t]].set_index("supplier_id").reindex(world.suppliers["supplier_id"])
    return now["delivered_fraction"].to_numpy()[None, :]


def decision_inputs(world: World, feats: pd.DataFrame, model: RiskModel, t: int) -> dict:
    """Everything a buyer knows at the end of quarter t-1."""
    f = feats[feats["t"] == t - 1].set_index("supplier_id").reindex(world.suppliers["supplier_id"])
    p_model = model.predict(f.reset_index())
    cont = continuation_rate(world.status, t - 1, world.quarters)
    hist = feats[(feats["t"] <= t - 2)].dropna(subset=["target"])
    flat = float(hist["target"].mean())
    dis_now = f["disrupted_now"].to_numpy() == 1
    rate, hit = estimate_regional(world.status, world.suppliers, t - 1, world.quarters)
    past = world.disruptions[world.disruptions["start"] < world.quarters[t]]["delivered_fraction"].to_numpy()
    return {"p_model": np.where(dis_now, cont, p_model), "p_flat": np.where(dis_now, cont, flat),
            "regional_rate": rate, "regional_hit": hit, "shipped_fraction": past, "risk_features": f}


def run_quarter(world: World, feats: pd.DataFrame, model: RiskModel, t: int, cfg: Settings = SETTINGS,
                frontier: bool = False, seed: int = 0) -> dict:
    """Decide and score every policy for test quarter t. Returns tables for the pipeline."""
    rng = np.random.default_rng(seed + 1000 * t)
    offers, products = world.offers, world.products
    sid = world.suppliers["supplier_id"]
    col = offers["supplier_id"].map(pd.Series(np.arange(len(sid)), index=sid)).to_numpy()
    country = world.suppliers["country"].to_numpy()
    inp = decision_inputs(world, feats, model, t)

    def scen(p):
        r = np.random.default_rng(seed + 7 * t)            # same draws for every optimizer (CRN)
        return sample_scenarios(p, country, cfg.n_scenarios, r, inp["regional_rate"], inp["regional_hit"],
                                inp["shipped_fraction"])[:, col]

    s_model, s_flat = scen(inp["p_model"]), scen(inp["p_flat"])
    down = set(inp["risk_features"].index[inp["risk_features"]["disrupted_now"] == 1])
    plans = {"cheapest_single": rule_allocation(offers, products, "cheapest_single", down),
             "dual_70_30": rule_allocation(offers, products, "dual_70_30", down)}
    solves, pool = {}, {}          # pool: plans found on the model scenarios, reused across solves
    for name, sc, target in [("milp_flat_risk", s_flat, None), ("milp_expected_cost", s_model, None),
                             ("milp_cvar", s_model, cfg.cvar_target)]:
        a = optimize(offers, products, sc, target, cfg, column_pool=None if name == "milp_flat_risk" else pool)
        plans[name] = a.units
        solves[name] = {"status": a.status, "seconds": round(a.solve_seconds, 1), "gap": round(a.gap, 4),
                        "iterations": a.iterations, "in_sample_cvar": round(a.cvar, 4)}

    fut = true_futures(world, t, cfg.n_eval_futures, rng, inp)[:, col]
    real = realized(world, t)[:, col]
    rows = []
    for name, units in plans.items():
        mc, rl = score(offers, products, units, fut, cfg), score(offers, products, units, real, cfg)
        india_china = offers["supplier_id"].map(world.suppliers.set_index("supplier_id")["country"]).isin(["India", "China"])
        rows.append({"quarter": str(world.quarters[t]), "policy": name,
                     **{k: v for k, v in mc.items() if not k.endswith("per_future")},
                     "realized_cost": rl["expected_cost"], "realized_fill_rate": rl["fill_rate_units"],
                     "realized_unmet_share": rl["unmet_share_mean"],
                     "share_volume_india_china": float(units[india_china].sum() / units.sum()),
                     "status": solves.get(name, {}).get("status", "rule"),
                     "solve_seconds": solves.get(name, {}).get("seconds", 0.0),
                     "optimality_gap": solves.get(name, {}).get("gap", np.nan)})
    plan_table = pd.DataFrame({"quarter": str(world.quarters[t]), "product_id": offers["product_id"],
                               "supplier_id": offers["supplier_id"], "price": offers["price"],
                               "capacity": offers["capacity"], "risk_next_quarter": inp["p_model"][col].round(4),
                               **{f"units_{k}": v.reindex(offers.index).round(0) for k, v in plans.items()}})

    front = None
    if frontier:
        pts = []
        for target in (None,) + tuple(cfg.frontier_targets):
            a = optimize(offers, products, s_model, target, cfg, column_pool=pool)
            mc = score(offers, products, a.units, fut, cfg)
            pts.append({"quarter": str(world.quarters[t]), "cvar_target": target if target is not None else np.inf,
                        "status": a.status, "in_sample_cvar": a.cvar, "optimality_gap": a.gap,
                        "expected_cost": mc["expected_cost"],
                        "cvar95_unmet_share": mc["cvar95_unmet_share"], "fill_rate_units": mc["fill_rate_units"],
                        "suppliers_per_product": mc["suppliers_per_product"]})
        front = pd.DataFrame(pts)
    risk = inp["risk_features"].reset_index()[["supplier_id"]].assign(
        quarter=str(world.quarters[t]), risk_next_quarter=inp["p_model"].round(4),
        disrupted_now=inp["risk_features"]["disrupted_now"].to_numpy(),
        actually_disrupted=realized(world, t)[0] < 1)
    return {"summary": pd.DataFrame(rows), "plans": plan_table, "frontier": front, "risk": risk,
            "regional": (inp["regional_rate"], inp["regional_hit"])}
