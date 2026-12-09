"""Supplier selection and volume allocation as a two-stage stochastic mixed-integer program.

First stage (decided now, for next quarter), for every approved product-supplier pair:
    y[p,s] in {0,1}   contract supplier s for product p (pays a fixed qualification/admin cost)
    x[p,s] >= 0       units committed to s; the committed units add up to the product's demand
Second stage (per disruption scenario w, once we know who is disrupted):
    f[p,s,w]  extra units from healthy contracted suppliers (up to 30% more, 15% premium)
    z[p,w]    spot-market units (up to 25% of demand, 2.5x the reference price)
    u[p,w]    units not supplied (penalty: 4x reference price, 10x for critical drugs)

Objective: fixed costs + expected (purchase + flex + spot + penalty) over the scenarios.

Resilience: CVaR_95 of the unmet share of demand, averaged over products, is capped. In words:
"in the worst 5% of futures, products are short by at most 3% on average" (Rockafellar-Uryasev).
Sweeping the cap traces the cost-vs-resilience frontier.

Solution method
* Without the CVaR cap, the model splits into one small MILP per product (exact, a few seconds).
* With the cap, products are linked through the shared tail scenarios, and one big MILP is slow
  (fixed costs make its LP relaxation weak). It is solved by column generation: a column is one
  product's sourcing plan; the master LP picks a mix of plans under the CVaR cap; its dual prices
  say which futures are in the costly tail, and each product's MILP is re-solved with those
  futures penalised to propose a better plan. When no plan improves the master, a final master
  MILP picks exactly one plan per product. The LP gives a lower bound, so the optimality gap of
  the answer is reported.

Solver: PuLP + HiGHS (open source). solver="gurobi" uses Gurobi if you have a licence.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pulp

from .config import SETTINGS, Settings


@dataclass
class Allocation:
    units: pd.Series              # index = offers index, committed units
    status: str
    objective: float              # expected cost on the optimisation scenarios
    solve_seconds: float
    lower_bound: float = float("nan")
    iterations: int = 0
    cvar: float = float("nan")    # in-sample CVaR_95 of unmet share (product average)
    log: list = field(default_factory=list)

    @property
    def gap(self) -> float:
        return float((self.objective - self.lower_bound) / abs(self.objective)) if self.objective else float("nan")


def _var(m: pulp.LpProblem, name: str, lb=None, ub=None, cat: str = "Continuous"):
    """Create a variable on PuLP 2/3 (LpVariable) or PuLP 4 (problem.add_variable)."""
    if hasattr(m, "add_variable"):
        return m.add_variable(name, lowBound=lb, upBound=ub, cat=cat)
    return pulp.LpVariable(name, lowBound=lb, upBound=ub, cat=cat)


def _solver(name: str, time_limit: int, gap: float, mip: bool = True):
    if name == "gurobi":
        return pulp.GUROBI(msg=False, timeLimit=time_limit, gapRel=gap, mip=mip)
    if name == "cbc":
        return pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, gapRel=gap, mip=mip)
    return pulp.HiGHS(msg=False, timeLimit=time_limit, gapRel=gap, mip=mip, threads=1)


def penalty_per_unit(products: pd.DataFrame, cfg: Settings = SETTINGS) -> pd.Series:
    mult = np.where(products["critical"] == 1, cfg.critical_penalty_multiple, cfg.penalty_multiple)
    return pd.Series(mult * products["ref_price"].to_numpy(), index=products["product_id"])


# ----------------------------------------------------------------------------- one product
def product_plan(offers_p: pd.DataFrame, D: float, ref_price: float, penalty: float, scen_p: np.ndarray,
                 tail_weight: np.ndarray | None = None, cfg: Settings = SETTINGS,
                 solver: str = "highs") -> pd.Series:
    """Best plan for one product. tail_weight[w] adds a price on the unmet SHARE in scenario w."""
    N = scen_p.shape[0]
    m = pulp.LpProblem("product", pulp.LpMinimize)
    idx = list(offers_p.index)
    price = offers_p["price"].to_dict()
    cap = offers_p["capacity"].astype(float).to_dict()
    y = {i: _var(m, f"y_{i}", 0, 1, "Binary") for i in idx}
    x = {i: _var(m, f"x_{i}", 0) for i in idx}
    m += pulp.lpSum(x.values()) == D
    for i in idx:
        c = min(cap[i], D)
        m += x[i] <= c * y[i]
        m += x[i] >= min(cfg.min_share * D, c) * y[i]
    terms = [cfg.fixed_cost * y[i] for i in idx]
    for w in range(N):
        z = _var(m, f"z_{w}", 0, cfg.spot_share * D)
        u = _var(m, f"u_{w}", 0)
        shipped = []
        for k, i in enumerate(idx):
            a = float(scen_p[w, k])
            shipped.append(a * x[i])
            terms.append(a * price[i] / N * x[i])
            if a >= 1.0:
                f = _var(m, f"f_{i}_{w}", 0)
                m += f <= cfg.flex_share * x[i]
                m += f <= cap[i] - x[i]
                shipped.append(f)
                terms.append(cfg.flex_premium * price[i] / N * f)
        m += u >= D - pulp.lpSum(shipped) - z
        weight = penalty / N + (0.0 if tail_weight is None else float(tail_weight[w]) / D)
        terms += [cfg.spot_multiple * ref_price / N * z, weight * u]
    m += pulp.lpSum(terms)
    m.solve(_solver(solver, cfg.time_limit, cfg.mip_gap))
    return pd.Series({i: max(x[i].value() or 0.0, 0.0) for i in idx}).round(1)


def _plan_stats(offers_p, prod_row, units, scen_p, cfg):
    """Exact expected cost and per-scenario unmet share of a plan (greedy recourse)."""
    from .evaluate import score
    s = score(offers_p, prod_row, units, scen_p, cfg)
    return float(s["cost_per_future"].mean()), s["loss_per_future"]


# ----------------------------------------------------------------------------- portfolio
def optimize(offers: pd.DataFrame, products: pd.DataFrame, scen: np.ndarray,
             cvar_target: float | None = None, cfg: Settings = SETTINGS, solver: str = "highs",
             max_iter: int = 25, column_pool: dict | None = None, stall_tol: float = 5e-4) -> Allocation:
    """offers: (product_id, supplier_id, price, capacity) rows; scen: (N, len(offers)) delivered fractions.

    column_pool: pass the same dict to several calls on the SAME scenarios (e.g. a frontier
    sweep) to reuse plans found earlier.
    """
    t0 = time.time()
    N = scen.shape[0]
    P = products["product_id"].nunique()
    pen = penalty_per_unit(products, cfg)
    prod = products.set_index("product_id")
    groups = {pid: offers.loc[idx] for pid, idx in offers.groupby("product_id").groups.items()}
    cols_of = {pid: offers.index.get_indexer(g.index) for pid, g in groups.items()}
    rows_of = {pid: products[products["product_id"] == pid] for pid in groups}

    pool = column_pool if column_pool is not None else {}

    def add_column(pid, units):
        cost, loss = _plan_stats(groups[pid], rows_of[pid], units, scen[:, cols_of[pid]], cfg)
        key = tuple(np.round(units.to_numpy(), 0))
        pool.setdefault(pid, {}).setdefault(key, {"units": units, "cost": cost, "loss": loss})
        return cost, loss

    # risk-neutral plans: exact, product by product
    for pid, g in groups.items():
        units = product_plan(g, float(prod.at[pid, "demand"]), float(prod.at[pid, "ref_price"]),
                             float(pen[pid]), scen[:, cols_of[pid]], None, cfg, solver)
        add_column(pid, units)
    chosen = {pid: min(pool[pid].values(), key=lambda c: c["cost"]) for pid in groups}
    loss = np.mean([c["loss"] for c in chosen.values()], axis=0)
    if cvar_target is None or _cvar(loss, cfg.cvar_alpha) <= cvar_target:
        # without a cap, or when the cheapest plan already meets it, the cheapest plan is optimal
        units = pd.concat([c["units"] for c in chosen.values()]).reindex(offers.index).fillna(0.0)
        obj = sum(c["cost"] for c in chosen.values())
        return Allocation(units, "Optimal", obj, time.time() - t0, lower_bound=obj,
                          cvar=_cvar(loss, cfg.cvar_alpha))

    # a very diversified plan per product so the master always has a resilient option
    for pid, g in groups.items():
        D = float(prod.at[pid, "demand"])
        add_column(pid, (g["capacity"] / g["capacity"].sum() * D).clip(upper=g["capacity"]).round(1))

    log, lb, it = [], -np.inf, 0
    for it in range(1, max_iter + 1):
        res = _master(pool, groups, P, N, cvar_target, cfg, integer=False)
        weights = res["pi"] / P
        improved, min_rc = 0, 0.0
        for pid, g in groups.items():
            units = product_plan(g, float(prod.at[pid, "demand"]), float(prod.at[pid, "ref_price"]),
                                 float(pen[pid]), scen[:, cols_of[pid]], weights, cfg, solver)
            cost, loss = add_column(pid, units)
            rc = cost + float(weights @ loss) - res["sigma"][pid]
            min_rc += min(rc, 0.0)
            improved += rc < -1e-6 * max(1.0, abs(cost))
        if res["slack"] < 1e-9:
            lb = max(lb, res["objective"] + min_rc)          # Lagrangian lower bound
        log.append({"iteration": it, "master_lp": res["objective"], "lower_bound": lb, "new_plans": improved})
        if improved == 0:
            break
        # stop when the master has stopped improving (column generation tails off slowly)
        if it >= 4 and log[-4]["master_lp"] - res["objective"] < stall_tol * abs(res["objective"]):
            break

    final = _master(pool, groups, P, N, cvar_target, cfg, integer=True)
    chosen = final["chosen"]
    units = pd.concat([chosen[pid]["units"] for pid in groups]).reindex(offers.index).fillna(0.0)
    obj = sum(chosen[pid]["cost"] for pid in groups)
    loss = np.mean([chosen[pid]["loss"] for pid in groups], axis=0)
    status = "Optimal" if final["slack"] < 1e-6 else "Target not reachable (closest plan returned)"
    return Allocation(units, status, obj, time.time() - t0, lower_bound=lb, iterations=it,
                      cvar=_cvar(loss, cfg.cvar_alpha), log=log)


def _cvar(loss: np.ndarray, alpha: float) -> float:
    k = max(1, int(round((1 - alpha) * len(loss))))
    return float(np.sort(loss)[-k:].mean())


def _master(pool, groups, P, N, target, cfg, integer: bool) -> dict:
    m = pulp.LpProblem("master", pulp.LpMinimize)
    lam = {}
    for pid in groups:
        for j, key in enumerate(pool[pid]):
            lam[pid, key] = _var(m, f"l_{pid}_{j}", 0, 1, "Binary" if integer else "Continuous")
    eta = _var(m, "eta")
    tail = [_var(m, f"t_{w}", 0) for w in range(N)]
    slack = _var(m, "slack", 0)
    m += pulp.lpSum(pool[pid][key]["cost"] * v for (pid, key), v in lam.items()) + 1e9 * slack
    for pid in groups:
        m += pulp.lpSum(lam[pid, key] for key in pool[pid]) == 1, f"conv_{pid}"
    for w in range(N):
        m += (tail[w] + eta - pulp.lpSum(pool[pid][key]["loss"][w] / P * v for (pid, key), v in lam.items())
              >= 0), f"tail_{w}"
    m += eta + pulp.lpSum(tail) / ((1 - cfg.cvar_alpha) * N) - slack <= target, "cvar"
    m.solve(_solver("highs", cfg.time_limit, cfg.mip_gap, mip=integer))
    out = {"objective": float(pulp.value(m.objective)), "slack": float(slack.value() or 0.0)}
    if integer:
        out["chosen"] = {pid: pool[pid][max(pool[pid], key=lambda k: lam[pid, k].value() or 0.0)]
                         for pid in groups}
    else:
        out["pi"] = np.array([max(m.constraints[f"tail_{w}"].pi or 0.0, 0.0) for w in range(N)])
        out["sigma"] = {pid: m.constraints[f"conv_{pid}"].pi or 0.0 for pid in groups}
    return out


# ----------------------------------------------------------------------------- rule-based baselines
def _fill_by_price(offers: pd.DataFrame, D: float, shares: list[float]) -> pd.Series:
    """Give target shares to suppliers in price order; overflow beyond capacity moves to the next."""
    o = offers.sort_values("price")
    units = pd.Series(0.0, index=o.index)
    want = [D * s for s in shares] + [0.0] * (len(o) - len(shares))
    carry = 0.0
    for k, i in enumerate(o.index):
        need = want[k] + carry
        take = min(need, float(o.at[i, "capacity"]))
        units[i] = take
        carry = need - take
    return units


def rule_allocation(offers: pd.DataFrame, products: pd.DataFrame, rule: str,
                    unavailable: set | None = None) -> pd.Series:
    """Common buyer rules. Suppliers known to be disrupted right now are skipped, as a buyer would."""
    shares = {"cheapest_single": [1.0], "dual_70_30": [0.7, 0.3]}[rule]
    dem = products.set_index("product_id")["demand"]
    out = []
    for pid, g in offers.groupby("product_id"):
        ok = g[~g["supplier_id"].isin(unavailable or set())]
        out.append(_fill_by_price(ok if ok["capacity"].sum() >= dem[pid] else g, float(dem[pid]), shares))
    return pd.concat(out).reindex(offers.index).fillna(0.0)
