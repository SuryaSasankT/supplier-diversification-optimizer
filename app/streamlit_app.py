"""Supplier diversification dashboard.   streamlit run app/streamlit_app.py   (after python -m sdo.pipeline)"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sdo.config import RESULTS_DIR   # noqa: E402

st.set_page_config(page_title="Supplier diversification", layout="wide")

LABELS = {"cheapest_single": "Cheapest supplier only", "dual_70_30": "Dual sourcing 70/30",
          "milp_flat_risk": "Optimizer, average risk", "milp_expected_cost": "Optimizer, risk model",
          "milp_cvar": "Optimizer, risk model + resilience cap"}

if not (RESULTS_DIR / "metrics.json").exists():
    st.error("No results yet. Run `python -m sdo.pipeline` first.")
    st.stop()


@st.cache_data
def data():
    m = json.loads((RESULTS_DIR / "metrics.json").read_text())
    read = lambda f: pd.read_csv(RESULTS_DIR / f) if (RESULTS_DIR / f).exists() else None   # noqa: E731
    return (m, read("policy_summary.csv"), read("sourcing_plans.csv"), read("frontier.csv"),
            read("risk_scores.csv"), read("suppliers.csv"), read("products.csv"))


metrics, summary, plans, frontier, risk, suppliers, products = data()
st.title("Supplier diversification under disruption risk")
st.caption("Which approved manufacturers should supply each drug, and how much volume should each get, "
           "when any of them can fail? ML disruption risk + two-stage stochastic MILP (PuLP + HiGHS).")

tab_plan, tab_pol, tab_front, tab_risk = st.tabs(["Sourcing plan", "Policy comparison", "Cost vs resilience",
                                                  "Supplier risk"])

with tab_plan:
    c1, c2 = st.columns(2)
    q = c1.selectbox("Quarter", sorted(plans["quarter"].unique()))
    names = products.set_index("product_id")["generic_name"] + " (" + products.set_index("product_id")["dosage_form"] + ")"
    pid = c2.selectbox("Product", products["product_id"], format_func=lambda p: f"{p}: {names[p]}")
    p = products.set_index("product_id").loc[pid]
    st.write(f"Demand **{p['demand']:,}** units per quarter, reference price **${p['ref_price']:.3f}**, "
             f"{'**critical drug**' if p['critical'] else 'non-critical'}.")
    g = plans[(plans["quarter"] == q) & (plans["product_id"] == pid)].merge(
        suppliers[["supplier_id", "name", "country"]], on="supplier_id").sort_values("price")
    cols = [c for c in g.columns if c.startswith("units_")]
    long = g.melt(id_vars=["supplier_id", "name", "country", "price", "risk_next_quarter"], value_vars=cols,
                  var_name="policy", value_name="units")
    long["policy"] = long["policy"].str.replace("units_", "").map(LABELS)
    long["supplier"] = long["name"] + " (" + long["country"] + ", risk " + (long["risk_next_quarter"] * 100).round(0).astype(int).astype(str) + "%)"
    st.plotly_chart(px.bar(long, x="supplier", y="units", color="policy", barmode="group",
                           title="Units committed to each approved supplier (cheapest on the left)"),
                    width="stretch")
    show = g[["name", "country", "price", "capacity", "risk_next_quarter"] + cols].rename(
        columns={c: LABELS[c.replace("units_", "")] for c in cols})
    st.dataframe(show, hide_index=True, width="stretch")

with tab_pol:
    s = summary.set_index("policy").rename(index=LABELS)
    h = metrics["headline"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Annual cost vs cheapest-only", f"{h['cost_change_vs_cheapest_single']:+.1%}")
    k2.metric("Worst-case shortfall vs cheapest-only", f"{h['tail_unmet_change_vs_cheapest_single']:+.0%}")
    k3.metric("Cost of the resilience cap", f"{h['cost_of_resilience_vs_risk_neutral']:+.2%}")
    k4.metric("Worst-case shortfall vs risk-neutral", f"{h['tail_unmet_change_vs_risk_neutral']:+.0%}")
    table = pd.DataFrame({
        "Expected annual cost": s["annual_expected_cost"].map("${:,.0f}".format),
        "Demand supplied": (s["fill_rate_units"] * 100).map("{:.1f}%".format),
        "Unmet, worst 5% of futures": (s["cvar95_unmet_share"] * 100).map("{:.1f}%".format),
        "Chance a critical drug < 80%": (s["p_any_critical_below_80"] * 100).map("{:.0f}%".format),
        "Suppliers per product": s["suppliers_per_product"].round(2),
        "Realized annual cost": s["realized_annual_cost"].map("${:,.0f}".format),
        "Realized supplied": (s["realized_fill_rate"] * 100).map("{:.1f}%".format),
    })
    st.dataframe(table, width="stretch")
    if (RESULTS_DIR / "policy_comparison.png").exists():
        st.image(str(RESULTS_DIR / "policy_comparison.png"))

with tab_front:
    if frontier is None:
        st.info("Run the full pipeline (without --quick) to compute the frontier.")
    else:
        fr = (frontier.groupby("cvar_target").agg(cost=("expected_cost", "sum"), cvar=("cvar95_unmet_share", "mean"),
                                                  suppliers=("suppliers_per_product", "mean")).reset_index()
              .sort_values("cvar", ascending=False))
        fig = go.Figure(go.Scatter(x=fr["cvar"] * 100, y=fr["cost"] / 1e6, mode="lines+markers", name="Optimizer frontier",
                                   text=[f"cap {t:.3f}" if t != float("inf") else "no cap" for t in fr["cvar_target"]],
                                   hovertemplate="%{text}<br>worst-5%% unmet %{x:.2f}%%<br>cost $%{y:.2f}M"))
        s = summary.set_index("policy")
        for pol in ["cheapest_single", "dual_70_30", "milp_flat_risk"]:
            fig.add_trace(go.Scatter(x=[s.at[pol, "cvar95_unmet_share"] * 100], y=[s.at[pol, "annual_expected_cost"] / 1e6],
                                     mode="markers", marker=dict(size=12), name=LABELS[pol]))
        fig.update_layout(xaxis_title="Unmet demand in the worst 5% of futures (%)", yaxis_title="Expected annual cost ($M)",
                          xaxis_autorange="reversed", title="Each point on the line is an optimal plan for one resilience cap")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(fr.rename(columns={"cvar_target": "CVaR cap", "cost": "annual cost", "cvar": "worst-5% unmet share",
                                        "suppliers": "suppliers per product"}), hide_index=True)

with tab_risk:
    q = st.selectbox("Quarter ", sorted(risk["quarter"].unique()))
    r = risk[(risk["quarter"] == q)].merge(suppliers, on="supplier_id").sort_values("risk_next_quarter", ascending=False)
    st.write("Probability that each supplier is disrupted next quarter (suppliers already disrupted carry the "
             "historical continuation rate).")
    st.dataframe(r[["name", "country", "risk_next_quarter", "disrupted_now", "actually_disrupted",
                    "n_products_marketed", "sterile_share"]].head(60), hide_index=True, width="stretch")
    if (RESULTS_DIR / "risk_model.png").exists():
        st.image(str(RESULTS_DIR / "risk_model.png"))
