import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sdo.config import SETTINGS
from sdo.evaluate import score
from sdo.features import FEATURES, build_features
from sdo.optimizer import optimize, rule_allocation
from sdo.scenarios import estimate_regional, sample_scenarios
from sdo.simulate import shortage_flags, simulate_world
from sdo.sources import load_ndc, load_recalls, load_shortages, normalize_firm

SMALL = replace(SETTINGS, n_suppliers=80, n_products=8, n_quarters=12, n_scenarios=30, time_limit=20)


@pytest.fixture(scope="module")
def world():
    return simulate_world(SMALL, seed=3)


@pytest.fixture(scope="module")
def feats(world):
    return build_features(world.suppliers, world.recalls, world.disruptions, world.status,
                          shortage_flags(world), world.offers, world.quarters)


def one_product(prices, caps, demand=1000, critical=0, ref=1.0):
    offers = pd.DataFrame({"product_id": "P0", "supplier_id": [f"S{i}" for i in range(len(prices))],
                           "price": prices, "capacity": caps})
    products = pd.DataFrame({"product_id": ["P0"], "demand": [demand], "critical": [critical], "ref_price": [ref]})
    return offers, products


# ----------------------------------------------------------------------------- simulator
def test_every_product_can_be_fully_sourced(world):
    cap = world.offers.groupby("product_id")["capacity"].sum()
    dem = world.products.set_index("product_id")["demand"]
    assert (cap >= dem.reindex(cap.index)).all()


def test_disruptions_match_status(world):
    st = world.status.set_index(["supplier_id", "quarter"])
    for _, d in world.disruptions.head(20).iterrows():
        assert st.loc[(d["supplier_id"], d["start"]), "disrupted"] == 1


# ----------------------------------------------------------------------------- features
def test_features_use_only_the_past(world):
    """Scrambling everything after quarter t must not change the features at t."""
    t = 7
    cut = world.quarters[t]
    rng = np.random.default_rng(0)
    rec = world.recalls.copy()
    future = rec["quarter"] > cut
    rec.loc[future, "classification"] = rng.permutation(rec.loc[future, "classification"].to_numpy())
    st = world.status.copy()
    fut_st = st["quarter"] > cut
    st.loc[fut_st, "disrupted"] = rng.permutation(st.loc[fut_st, "disrupted"].to_numpy())
    dis = world.disruptions[world.disruptions["start"] <= cut]
    sh = shortage_flags(world)
    a = build_features(world.suppliers, world.recalls, world.disruptions, world.status, sh, world.offers, world.quarters)
    b = build_features(world.suppliers, rec, dis, st, sh, world.offers, world.quarters)
    cols = [c for c in FEATURES if c != "shortages_8q"]
    pd.testing.assert_frame_equal(a[a["t"] == t][cols].reset_index(drop=True), b[b["t"] == t][cols].reset_index(drop=True))


def test_target_is_a_new_disruption_next_quarter(world, feats):
    starts = set(zip(world.disruptions["supplier_id"], world.disruptions["start"]))
    q = dict(enumerate(world.quarters))
    rows = feats.dropna(subset=["target"]).sample(200, random_state=0)
    for _, r in rows.iterrows():
        assert r["target"] == float((r["supplier_id"], q[r["t"] + 1]) in starts)
    assert feats.loc[feats["disrupted_now"] == 1, "target"].isna().all()


# ----------------------------------------------------------------------------- optimizer
def test_no_risk_means_single_cheapest_supplier():
    offers, products = one_product([1.0, 1.1, 1.2], [2000, 2000, 2000])
    scen = np.ones((20, 3))
    a = optimize(offers, products, scen, None, SMALL)
    assert a.units.iloc[0] == pytest.approx(1000) and a.units.iloc[1:].sum() == pytest.approx(0)


def test_moves_away_from_an_unreliable_cheap_supplier():
    offers, products = one_product([1.0, 1.1, 1.2], [200_000] * 3, demand=100_000, critical=1)
    scen = np.ones((40, 3))
    scen[:16, 0] = 0.1                             # only the cheapest fails (40% of futures)
    a = optimize(offers, products, scen, None, SMALL)
    assert a.units.iloc[0] == pytest.approx(0) and a.units.iloc[1] == pytest.approx(100_000)


def test_diversifies_when_every_supplier_can_fail():
    # large enough that shortfalls outweigh the $4,000 fixed cost of each extra contract
    offers, products = one_product([1.0, 1.1, 1.2], [200_000] * 3, demand=100_000, critical=1)
    scen = np.ones((40, 3))
    scen[0:10, 0] = scen[10:20, 1] = scen[20:30, 2] = 0.1     # each fails 25% of the time, never together
    a = optimize(offers, products, scen, None, SMALL)
    assert (a.units > 0).sum() >= 2 and a.units.max() < 100_000


def test_resilience_cap_is_respected_and_costs_more(world):
    rng = np.random.default_rng(1)
    p = np.full(len(world.suppliers), 0.15)
    sid = pd.Series(np.arange(len(world.suppliers)), index=world.suppliers["supplier_id"])
    scen = sample_scenarios(p, world.suppliers["country"].to_numpy(), 30, rng, 0.05, 0.3)[
        :, world.offers["supplier_id"].map(sid).to_numpy()]
    pool = {}
    free = optimize(world.offers, world.products, scen, None, SMALL, column_pool=pool)
    target = free.cvar * 0.6
    capped = optimize(world.offers, world.products, scen, target, SMALL, column_pool=pool)
    if capped.status == "Optimal":
        assert capped.cvar <= target + 1e-6
    assert capped.objective >= free.objective - 1e-6
    assert capped.lower_bound <= capped.objective + 1e-6


def test_commitments_add_up_to_demand(world):
    scen = np.ones((10, len(world.offers)))
    a = optimize(world.offers, world.products, scen, None, SMALL)
    got = a.units.groupby(world.offers["product_id"]).sum()
    want = world.products.set_index("product_id")["demand"].reindex(got.index)
    assert np.allclose(got, want, rtol=1e-4)


# ----------------------------------------------------------------------------- evaluation and rules
def test_recourse_by_hand():
    offers, products = one_product([1.0, 2.0], [1000, 1000], demand=1000, ref=1.0)
    units = pd.Series([700.0, 300.0], index=offers.index)
    fut = np.array([[0.0, 1.0]])         # supplier 0 ships nothing; supplier 1 healthy
    s = score(offers, products, units, fut, SMALL)
    # shipped 300; flex min(30% x 300, 1000-300)=90; spot 250; unmet 360
    assert s["loss_per_future"][0] == pytest.approx(360 / 1000)
    expected = 2 * SMALL.fixed_cost + 2.0 * 300 + 1.15 * 2.0 * 90 + 2.5 * 1.0 * 250 + 4.0 * 1.0 * 360
    assert s["cost_per_future"][0] == pytest.approx(expected)


def test_rules_respect_capacity_and_skip_disrupted():
    offers, products = one_product([1.0, 1.1, 1.2], [600, 800, 900])
    u = rule_allocation(offers, products, "cheapest_single")
    assert u.tolist() == [600, 400, 0]
    u = rule_allocation(offers, products, "dual_70_30", unavailable={"S0"})
    assert u.iloc[0] == 0 and u.sum() == pytest.approx(1000)


def test_regional_clusters_are_detected(world):
    st = world.status.copy()
    t = 6
    india = world.suppliers.loc[world.suppliers["country"] == "India", "supplier_id"].head(12)
    healthy_before = st[(st["quarter"] == world.quarters[t - 1]) & (st["disrupted"] == 0)]["supplier_id"]
    hit = set(india) & set(healthy_before)
    st.loc[(st["quarter"] == world.quarters[t]) & st["supplier_id"].isin(hit), "disrupted"] = 1
    rate0, _ = estimate_regional(world.status, world.suppliers, len(world.quarters) - 1, world.quarters)
    rate1, _ = estimate_regional(st, world.suppliers, len(world.quarters) - 1, world.quarters)
    assert rate1 > rate0


# ----------------------------------------------------------------------------- openFDA parsers
def test_firm_names_normalise():
    assert normalize_firm("Hospira, Inc.") == normalize_firm("HOSPIRA INC") == "HOSPIRA"
    assert normalize_firm("Dr. Reddy's Laboratories Limited") == "DR REDDY S LABORATORIES"


def test_openfda_parsers(tmp_path):
    rec = [{"recalling_firm": "Acme Pharma, LLC", "classification": "Class II", "recall_initiation_date": "20230215",
            "report_date": "20230301", "country": "India"}]
    sh = [{"company_name": "Acme Pharma LLC", "generic_name": "Cefazolin", "initial_posting_date": "03/01/2023",
           "update_date": "09/15/2023", "status": "Resolved", "shortage_reason": "Manufacturing delay"}]
    ndc = [{"labeler_name": "Acme Pharma LLC", "generic_name": "cefazolin", "dosage_form": "INJECTION, POWDER",
            "route": ["INTRAVENOUS"]}]
    for name, obj in [("r.json", rec), ("s.json", sh), ("n.json", ndc)]:
        (tmp_path / name).write_text(json.dumps(obj))
    r, s, n = load_recalls(tmp_path / "r.json"), load_shortages(tmp_path / "s.json"), load_ndc(tmp_path / "n.json")
    assert r.at[0, "firm"] == s.at[0, "firm"] == n.at[0, "firm"] == "ACME PHARMA"
    assert r.at[0, "date"] == pd.Timestamp("2023-02-15") and r.at[0, "classification"] == "Class II"
    assert s.at[0, "end"] == pd.Timestamp("2023-09-15")
    assert n.at[0, "sterile"] == 1 and n.at[0, "generic_name"] == "CEFAZOLIN"
