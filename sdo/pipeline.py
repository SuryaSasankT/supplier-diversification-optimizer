"""End-to-end run: data -> features -> risk model -> sourcing policies -> backtest -> results/.

  python -m sdo.pipeline                 # simulated data (default, about 10 minutes on 2 cores)
  python -m sdo.pipeline --quick         # fewer futures and no frontier sweep (about 3 minutes)
  python -m sdo.pipeline --recalls data/recalls.json --shortages data/shortages.json --ndc data/ndc.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .backtest import POLICIES, run_quarter
from .config import RESULTS_DIR, SETTINGS, Settings
from .features import build_features
from .risk import evaluate, fit_risk
from .simulate import shortage_flags, simulate_world

warnings.filterwarnings("ignore")

LABELS = {"cheapest_single": "Cheapest supplier only", "dual_70_30": "Dual sourcing 70/30 by price",
          "milp_flat_risk": "Optimizer, average risk (no model)", "milp_expected_cost": "Optimizer, risk model",
          "milp_cvar": "Optimizer, risk model + resilience cap"}
SHORT = {"cheapest_single": "Cheapest\nsupplier only", "dual_70_30": "Dual sourcing\n70/30 by price",
         "milp_flat_risk": "Optimizer,\naverage risk", "milp_expected_cost": "Optimizer,\nrisk model",
         "milp_cvar": "Optimizer,\nrisk model\n+ resilience cap"}
COLORS = {"cheapest_single": "#9E9E9E", "dual_70_30": "#C9A66B", "milp_flat_risk": "#9DB7D5",
          "milp_expected_cost": "#4F7CAC", "milp_cvar": "#1F3B5C"}


def _quarter_job(args):
    world, feats, model, t, cfg, frontier = args
    return run_quarter(world, feats, model, t, cfg, frontier=frontier)


def risk_robustness(cfg: Settings, seeds=(7, 8, 9, 10, 11)) -> pd.DataFrame:
    """Re-run the risk model on independently simulated worlds: how stable are the metrics?"""
    rows = []
    for s in seeds:
        w = simulate_world(cfg, seed=s)
        f = build_features(w.suppliers, w.recalls, w.disruptions, w.status, shortage_flags(w), w.offers, w.quarters)
        T, ft = len(w.quarters), len(w.quarters) - cfg.test_quarters
        m = fit_risk(f[f["t"] <= ft - 2])
        rows.append({"seed": s, **evaluate(m, f[(f["t"] >= ft - 1) & (f["t"] <= T - 2)])})
    return pd.DataFrame(rows)


def charts(summary: pd.DataFrame, frontier: pd.DataFrame, metrics: dict, risk_scores: pd.DataFrame,
           plans: pd.DataFrame, world) -> None:
    pols = [p for p in POLICIES if p in summary.index]

    # 1. cost vs resilience frontier
    if frontier is not None and len(frontier):
        fr = (frontier.groupby("cvar_target").agg(cost=("expected_cost", "sum"),
                                                  cvar=("cvar95_unmet_share", "mean"))
              .sort_values("cvar", ascending=False))
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(fr["cvar"] * 100, fr["cost"] / 1e6, "-o", color=COLORS["milp_cvar"], lw=2,
                label="Optimizer frontier (tighter resilience cap to the right)")
        for p in ["cheapest_single", "dual_70_30", "milp_flat_risk"]:
            x, y = summary.at[p, "cvar95_unmet_share"] * 100, summary.at[p, "annual_expected_cost"] / 1e6
            ax.scatter(x, y, s=90, color=COLORS[p], edgecolor="k", zorder=3)
            ax.annotate(SHORT[p].replace("\n", " "), (x, y), textcoords="offset points", xytext=(8, -4), fontsize=8)
        ax.invert_xaxis()
        ax.set_ylim(top=ax.get_ylim()[1] + 0.6)
        ax.set(xlabel="Worst-5% futures: average share of demand NOT supplied (%)  ->  more resilient",
               ylabel="Expected annual cost ($ million)",
               title="Cost vs resilience: every point on the line is an optimal sourcing plan")
        ax.legend(fontsize=8, loc="upper right"); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(RESULTS_DIR / "frontier.png", dpi=150); plt.close(fig)

    # 2. policy comparison
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.8))
    panels = [("annual_expected_cost", "Expected annual cost ($M)", 1e-6, "%.2f"),
              ("fill_rate_units", "Demand supplied (%)", 100, "%.1f"),
              ("cvar95_unmet_share", "Unmet demand, worst 5% of futures (%)", 100, "%.1f"),
              ("p_any_critical_below_80", "Chance a critical drug gets < 80% (%)", 100, "%.0f")]
    for j, (col, title, scale, fmt) in enumerate(panels):
        vals = summary.loc[pols, col] * scale
        bars = ax[j].bar(range(len(pols)), vals, color=[COLORS[p] for p in pols])
        ax[j].bar_label(bars, fmt=fmt, fontsize=8)
        ax[j].set_xticks(range(len(pols)), [SHORT[p] for p in pols], fontsize=7.5)
        ax[j].set_title(title, fontsize=10)
        if col == "fill_rate_units":
            ax[j].set_ylim(max(0, vals.min() - 6), 100.5)
    fig.suptitle("Held-out year, 2,000 simulated futures per quarter (true disruption risk)", fontsize=11)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "policy_comparison.png", dpi=150); plt.close(fig)

    # 3. risk model
    r = metrics["risk"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    names = ["Rule: Class I/II\nrecall in last year", "Logistic\nregression", "Gradient\nboosting"]
    vals = [r["rule_pr_auc"], r["logistic_pr_auc"], r["gbm_pr_auc"]]
    bars = ax[0].bar(names, vals, color=["#9E9E9E", "#9DB7D5", "#1F3B5C"])
    ax[0].axhline(r["test_positive_rate"], ls="--", c="crimson", label="Random guessing")
    ax[0].bar_label(bars, fmt="%.3f"); ax[0].legend()
    ax[0].set(title="Disruption-risk model: PR-AUC, held-out year", ylabel="PR-AUC")
    rs = risk_scores[risk_scores["disrupted_now"] == 0].copy()
    rs["bin"] = pd.qcut(rs["risk_next_quarter"], 5, duplicates="drop")
    cal = rs.groupby("bin", observed=True).agg(pred=("risk_next_quarter", "mean"), act=("actually_disrupted", "mean"))
    top = float(cal.to_numpy().max()) * 110
    ax[1].plot([0, top], [0, top], "k--", lw=1, label="Perfect calibration")
    ax[1].plot(cal["pred"] * 100, cal["act"] * 100, "o-", color="#1F3B5C", label="Model (5 risk groups)")
    ax[1].set(title="Predicted vs actual disruption rate", xlabel="Predicted (%)", ylabel="Actual (%)")
    ax[1].legend()
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "risk_model.png", dpi=150); plt.close(fig)

    # 4. one critical product, first test quarter: who gets the volume under each policy
    q0 = plans["quarter"].iloc[0]
    pl = plans[plans["quarter"] == q0]
    crit = world.products[world.products["critical"] == 1]["product_id"]
    diff = (pl[pl["product_id"].isin(crit)].groupby("product_id")
            .apply(lambda g: (g["units_milp_cvar"] > 0).sum() - (g["units_cheapest_single"] > 0).sum()))
    pid = diff.idxmax()
    g = pl[pl["product_id"] == pid].sort_values("price")
    name = world.products.set_index("product_id").at[pid, "generic_name"]
    sup = world.suppliers.set_index("supplier_id")
    labels = [f"{s}\n{sup.at[s, 'country']}, ${p:.3f}\nrisk {r * 100:.0f}%"
              for s, p, r in zip(g["supplier_id"], g["price"], g["risk_next_quarter"])]
    fig, ax = plt.subplots(figsize=(10, 4.3))
    show = ["cheapest_single", "dual_70_30", "milp_expected_cost", "milp_cvar"]
    w_ = 0.2
    for k, p in enumerate(show):
        ax.bar(np.arange(len(g)) + (k - 1.5) * w_, g[f"units_{p}"] / 1000, w_, color=COLORS[p], label=LABELS[p])
    ax.set_xticks(range(len(g)), labels, fontsize=8)
    ax.set(ylabel="Units committed (thousands)",
           title=f"{name} ({q0}): volume per approved supplier, cheapest on the left")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(RESULTS_DIR / "example_product.png", dpi=150); plt.close(fig)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer futures, no frontier sweep")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--recalls"); ap.add_argument("--shortages"); ap.add_argument("--ndc")
    args = ap.parse_args(argv)
    cfg = replace(SETTINGS, n_eval_futures=500) if args.quick else SETTINGS
    t0 = time.time()
    RESULTS_DIR.mkdir(exist_ok=True)

    if args.recalls:
        from .sources import build_real_world
        world = build_real_world(args.recalls, args.shortages, args.ndc, cfg)
    else:
        world = simulate_world(cfg)
    shortages = shortage_flags(world)
    feats = build_features(world.suppliers, world.recalls, world.disruptions, world.status, shortages,
                           world.offers, world.quarters)
    T = len(world.quarters)
    first_test = T - cfg.test_quarters
    model = fit_risk(feats[feats["t"] <= first_test - 2])
    risk_metrics = evaluate(model, feats[(feats["t"] >= first_test - 1) & (feats["t"] <= T - 2)])
    print(f"risk model: ROC-AUC {risk_metrics['gbm_roc_auc']:.3f}, PR-AUC {risk_metrics['gbm_pr_auc']:.3f}")

    jobs = [(world, feats, model, t, cfg, not args.quick) for t in range(first_test, T)]
    # spawn, not fork: forking after scikit-learn has started OpenMP threads can deadlock
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as ex:
        out = list(ex.map(_quarter_job, jobs))
    by_q = pd.concat([o["summary"] for o in out], ignore_index=True)
    plans = pd.concat([o["plans"] for o in out], ignore_index=True)
    risk_scores = pd.concat([o["risk"] for o in out], ignore_index=True)
    frontier = pd.concat([o["frontier"] for o in out], ignore_index=True) if not args.quick else None

    summary = by_q.groupby("policy").agg(
        annual_expected_cost=("expected_cost", "sum"), fill_rate_units=("fill_rate_units", "mean"),
        unmet_share_mean=("unmet_share_mean", "mean"), cvar95_unmet_share=("cvar95_unmet_share", "mean"),
        p_any_critical_below_80=("p_any_critical_below_80", "mean"),
        suppliers_per_product=("suppliers_per_product", "mean"),
        share_volume_india_china=("share_volume_india_china", "mean"),
        realized_annual_cost=("realized_cost", "sum"), realized_fill_rate=("realized_fill_rate", "mean"),
        worst_quarter_realized_fill=("realized_fill_rate", "min"),
        mean_solve_seconds=("solve_seconds", "mean"), max_optimality_gap=("optimality_gap", "max"),
    ).reindex(POLICIES)

    robust = risk_robustness(cfg) if not args.quick else None
    base = summary.loc["cheapest_single"]
    best = summary.loc["milp_cvar"]
    metrics = {
        "runtime_seconds": round(time.time() - t0, 1),
        "data": {"suppliers": len(world.suppliers), "products": len(world.products), "approved_pairs": len(world.offers),
                 "quarters": T, "test_quarters": [str(q) for q in world.quarters[first_test:]],
                 "disruptions": len(world.disruptions), "recalls": len(world.recalls),
                 "regional_estimate": out[0]["regional"]},
        "risk": risk_metrics,
        "risk_robustness": None if robust is None else robust[["seed", "gbm_roc_auc", "gbm_pr_auc", "logistic_roc_auc",
                                                               "logistic_pr_auc", "rule_roc_auc", "rule_pr_auc",
                                                               "test_positive_rate"]].round(4).to_dict("records"),
        "policies": summary.round(5).reset_index().to_dict("records"),
        "headline": {
            "cost_change_vs_cheapest_single": float(best["annual_expected_cost"] / base["annual_expected_cost"] - 1),
            "tail_unmet_change_vs_cheapest_single": float(best["cvar95_unmet_share"] / base["cvar95_unmet_share"] - 1),
            "cost_of_resilience_vs_risk_neutral": float(best["annual_expected_cost"]
                                                        / summary.at["milp_expected_cost", "annual_expected_cost"] - 1),
            "tail_unmet_change_vs_risk_neutral": float(best["cvar95_unmet_share"]
                                                       / summary.at["milp_expected_cost", "cvar95_unmet_share"] - 1),
        },
        "settings": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    summary.round(5).to_csv(RESULTS_DIR / "policy_summary.csv")
    by_q.round(5).to_csv(RESULTS_DIR / "backtest_by_quarter.csv", index=False)
    plans.to_csv(RESULTS_DIR / "sourcing_plans.csv", index=False)
    risk_scores.to_csv(RESULTS_DIR / "risk_scores.csv", index=False)
    if frontier is not None:
        frontier.round(6).to_csv(RESULTS_DIR / "frontier.csv", index=False)
    world.suppliers.to_csv(RESULTS_DIR / "suppliers.csv", index=False)
    world.products.to_csv(RESULTS_DIR / "products.csv", index=False)
    charts(summary, frontier, metrics, risk_scores, plans, world)
    print(summary[["annual_expected_cost", "fill_rate_units", "cvar95_unmet_share", "p_any_critical_below_80",
                   "suppliers_per_product"]].round(4).to_string())
    print(f"done in {time.time() - t0:.0f}s -> {RESULTS_DIR}")
    return metrics


if __name__ == "__main__":
    main()
