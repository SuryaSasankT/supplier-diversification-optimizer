"""Simulated sourcing world with the same tables the openFDA loaders produce.

Suppliers (manufacturers) make generic drugs. Each quarter a supplier can be hit by a
disruption (plant shutdown, quality hold, recall-driven stoppage) during which it ships only
a fraction of what it promised. Two kinds of disruptions are generated:

* site disruptions: driven by a hidden "site condition" that drifts over time. The same
  condition raises the rate of FDA recalls, so recent Class I/II recalls are an early warning,
  but only a partial one (most recalls are not followed by a disruption and vice versa).
* regional shocks: occasionally a whole country is hit (export ban, lockdown, API shortage)
  and many of its suppliers fail together. These cannot be predicted from supplier data, and
  they are what makes diversifying across countries valuable.

Patterns follow public reporting on drug shortages: low-price generics, sterile injectables
and quality problems at manufacturing sites drive most supply failures (FDA, "Drug Shortages:
Root Causes and Potential Solutions", 2019).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SETTINGS, Settings

# (generic name, dosage form, therapeutic class, sterile injectable?)
DRUGS = [
    ("Cefazolin", "injection", "anti-infective", 1), ("Vancomycin", "injection", "anti-infective", 1),
    ("Piperacillin-tazobactam", "injection", "anti-infective", 1), ("Ceftriaxone", "injection", "anti-infective", 1),
    ("Meropenem", "injection", "anti-infective", 1), ("Amoxicillin", "capsule", "anti-infective", 0),
    ("Azithromycin", "tablet", "anti-infective", 0), ("Doxycycline", "capsule", "anti-infective", 0),
    ("Ciprofloxacin", "tablet", "anti-infective", 0), ("Sulfamethoxazole-trimethoprim", "tablet", "anti-infective", 0),
    ("Cisplatin", "injection", "oncology", 1), ("Carboplatin", "injection", "oncology", 1),
    ("Methotrexate", "injection", "oncology", 1), ("Fluorouracil", "injection", "oncology", 1),
    ("Cyclophosphamide", "injection", "oncology", 1), ("Vincristine", "injection", "oncology", 1),
    ("Propofol", "injection", "anesthesia", 1), ("Lidocaine", "injection", "anesthesia", 1),
    ("Bupivacaine", "injection", "anesthesia", 1), ("Midazolam", "injection", "anesthesia", 1),
    ("Fentanyl citrate", "injection", "anesthesia", 1), ("Ketamine", "injection", "anesthesia", 1),
    ("Heparin", "injection", "cardiovascular", 1), ("Epinephrine", "injection", "cardiovascular", 1),
    ("Norepinephrine", "injection", "cardiovascular", 1), ("Amiodarone", "injection", "cardiovascular", 1),
    ("Furosemide", "injection", "cardiovascular", 1), ("Metoprolol", "tablet", "cardiovascular", 0),
    ("Lisinopril", "tablet", "cardiovascular", 0), ("Amlodipine", "tablet", "cardiovascular", 0),
    ("Atorvastatin", "tablet", "cardiovascular", 0), ("Warfarin", "tablet", "cardiovascular", 0),
    ("Losartan", "tablet", "cardiovascular", 0), ("Clopidogrel", "tablet", "cardiovascular", 0),
    ("Metformin", "tablet", "endocrine", 0), ("Glipizide", "tablet", "endocrine", 0),
    ("Levothyroxine", "tablet", "endocrine", 0), ("Insulin regular", "injection", "endocrine", 1),
    ("Dexamethasone", "injection", "endocrine", 1), ("Prednisone", "tablet", "endocrine", 0),
    ("Omeprazole", "capsule", "gastrointestinal", 0), ("Pantoprazole", "injection", "gastrointestinal", 1),
    ("Ondansetron", "injection", "gastrointestinal", 1), ("Famotidine", "tablet", "gastrointestinal", 0),
    ("Sertraline", "tablet", "central nervous system", 0), ("Gabapentin", "capsule", "central nervous system", 0),
    ("Levetiracetam", "injection", "central nervous system", 1), ("Lorazepam", "injection", "central nervous system", 1),
    ("Haloperidol", "injection", "central nervous system", 1), ("Trazodone", "tablet", "central nervous system", 0),
    ("Albuterol", "inhaler", "respiratory", 0), ("Montelukast", "tablet", "respiratory", 0),
    ("Ipratropium", "inhaler", "respiratory", 0), ("Sodium chloride 0.9%", "injection", "fluids", 1),
    ("Dextrose 5%", "injection", "fluids", 1), ("Potassium chloride", "injection", "fluids", 1),
    ("Sodium bicarbonate", "injection", "fluids", 1), ("Magnesium sulfate", "injection", "fluids", 1),
    ("Acetaminophen", "tablet", "analgesic", 0), ("Ibuprofen", "tablet", "analgesic", 0),
]

FIRM_WORDS = ["Apex", "Meridian", "Northstar", "Cobalt", "Vireo", "Halcyon", "Sterling", "Orion", "Lumen",
              "Granite", "Summit", "Pioneer", "Harbor", "Crescent", "Evergreen", "Keystone", "Beacon", "Atlas",
              "Juniper", "Solace", "Ridge", "Cedar", "Falcon", "Nova", "Tidal", "Aurora", "Vantage", "Zenith"]
FIRM_SUFFIX = ["Pharma", "Pharmaceuticals", "Labs", "Generics", "Healthcare", "Life Sciences", "Biologics"]


@dataclass
class World:
    suppliers: pd.DataFrame       # one row per manufacturer
    products: pd.DataFrame        # one row per drug product the buyer purchases
    offers: pd.DataFrame          # approved supplier list: product x supplier, price, capacity
    recalls: pd.DataFrame         # FDA-style recall events: supplier, quarter, classification
    disruptions: pd.DataFrame     # supplier, start quarter, end quarter, delivered fraction, cause
    status: pd.DataFrame          # supplier x quarter: disrupted?, delivered fraction, true hazard
    quarters: pd.PeriodIndex
    regional_rate: float          # true probability that a country is hit in a quarter
    regional_hit: float           # true share of that country's suppliers that fail in a hit


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _firm_names(n: int, rng: np.random.Generator) -> list[str]:
    names = set()
    while len(names) < n:
        names.add(f"{rng.choice(FIRM_WORDS)} {rng.choice(FIRM_WORDS)} {rng.choice(FIRM_SUFFIX)}"
                  if rng.random() < 0.35 else f"{rng.choice(FIRM_WORDS)} {rng.choice(FIRM_SUFFIX)}")
    return sorted(names)


def simulate_world(cfg: Settings = SETTINGS, seed: int | None = None) -> World:
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    S, T = cfg.n_suppliers, cfg.n_quarters
    quarters = pd.period_range("2019Q1", periods=T, freq="Q")

    # ---------------------------------------------------------------- suppliers
    quality = rng.normal(0, 1, S)                                     # hidden
    country = rng.choice(cfg.countries, S, p=cfg.country_mix)
    low_cost_country = np.isin(country, ["India", "China"]).astype(float)
    quality -= 0.35 * low_cost_country                                # weaker oversight on average
    sterile_share = np.clip(rng.beta(1.2, 2.0, S), 0, 1)
    size = np.round(np.exp(rng.normal(3.0, 0.9, S))).astype(int) + 2  # products marketed (NDC count)
    price_aggressiveness = -0.45 * quality + 0.5 * low_cost_country + rng.normal(0, 0.8, S)
    suppliers = pd.DataFrame({
        "supplier_id": [f"S{i:03d}" for i in range(S)], "name": _firm_names(S, rng), "country": country,
        "n_products_marketed": size, "sterile_share": sterile_share.round(3),
        "price_index": np.round(1 - 0.08 * price_aggressiveness, 3),   # < 1 = cheaper than market
    })

    # ---------------------------------------------------------------- products
    picks = rng.choice(len(DRUGS), cfg.n_products, replace=False)
    rows = []
    for j, k in enumerate(picks):
        name, form, cls, sterile = DRUGS[k]
        rows.append({"product_id": f"P{j:03d}", "generic_name": name, "dosage_form": form, "ther_class": cls,
                     "sterile": sterile, "critical": int(cls in cfg.critical_classes),
                     "demand": int(round(np.exp(rng.normal(11.0, 0.8)), -2)),         # units per quarter
                     "ref_price": round(float(np.exp(rng.normal(0.3 if sterile else -1.0, 0.8))), 3)})
    products = pd.DataFrame(rows)

    # ---------------------------------------------------------------- approved supplier list
    offer_rows = []
    for _, p in products.iterrows():
        # sterile products are made by sterile-capable firms
        w = (0.15 + sterile_share) if p["sterile"] else (1.15 - sterile_share)
        k = int(rng.integers(3, 8))
        chosen = rng.choice(S, k, replace=False, p=w / w.sum())
        for s in chosen:
            price = p["ref_price"] * suppliers.at[s, "price_index"] * np.exp(rng.normal(0, 0.05))
            offer_rows.append({"product_id": p["product_id"], "supplier_id": suppliers.at[s, "supplier_id"],
                               "price": round(float(price), 4),
                               "capacity": int(round(p["demand"] * rng.uniform(0.45, 1.3), -2))})
    offers = pd.DataFrame(offer_rows)
    # every product must be coverable by its approved suppliers
    cap = offers.groupby("product_id")["capacity"].sum()
    short = cap[cap < 1.3 * products.set_index("product_id")["demand"]].index
    for pid in short:
        idx = offers.index[offers["product_id"] == pid]
        need = 1.3 * products.set_index("product_id").at[pid, "demand"]
        offers.loc[idx, "capacity"] = (offers.loc[idx, "capacity"] * need / offers.loc[idx, "capacity"].sum()).round(-2)

    # ---------------------------------------------------------------- quarter-by-quarter events
    condition = rng.normal(0, 0.6, S)                  # hidden site condition, drifts (AR(1))
    disrupted_until = np.full(S, -1)
    delivered = np.ones((S, T))
    disrupted = np.zeros((S, T), dtype=int)
    hazard = np.zeros((S, T))
    recall_rows, dis_rows = [], []
    regional_rate, regional_hit = 0.03, 0.15
    base = (-4.1 - 0.9 * quality + 0.6 * sterile_share + 0.35 * low_cost_country
            - 0.15 * np.log(size / 20) + 0.15 * price_aggressiveness)

    for t in range(T):
        condition = 0.75 * condition + rng.normal(0, 0.55, S)
        # recalls: more frequent at worse sites; Class I/II share rises with poor condition
        rate = np.exp(-2.0 - 0.5 * quality + 0.85 * condition + 0.35 * sterile_share + 0.25 * np.log(size / 20))
        n_rec = rng.poisson(rate)
        for s in np.flatnonzero(n_rec):
            for _ in range(n_rec[s]):
                serious = _sigmoid(-0.4 + 0.9 * condition[s] - 0.3 * quality[s])
                cls = rng.choice(["Class I", "Class II", "Class III"],
                                 p=[0.25 * serious, 0.75 * serious + 0.35 * (1 - serious), 0.65 * (1 - serious)])
                recall_rows.append({"supplier_id": suppliers.at[s, "supplier_id"], "quarter": quarters[t],
                                    "classification": cls})
        # site disruptions
        h = _sigmoid(base + 1.1 * condition)
        hazard[:, t] = h
        healthy = disrupted_until < t
        start = healthy & (rng.random(S) < h)
        causes = np.where(start, "site", "")
        # regional shocks: a country is hit and many of its suppliers fail together
        for c in cfg.countries:
            if rng.random() < regional_rate:
                hit = healthy & ~start & (country == c) & (rng.random(S) < regional_hit)
                start |= hit
                causes = np.where(hit, f"regional ({c})", causes)
        for s in np.flatnonzero(start):
            dur = int(rng.geometric(0.55)) + int(rng.random() < 0.4)    # about 2.2 quarters on average
            frac = float(rng.uniform(0.0, 0.4))
            end = min(T - 1, t + dur - 1)
            disrupted_until[s] = end
            delivered[s, t:end + 1] = frac
            disrupted[s, t:end + 1] = 1
            dis_rows.append({"supplier_id": suppliers.at[s, "supplier_id"], "start": quarters[t],
                             "end": quarters[end], "delivered_fraction": round(frac, 3), "cause": causes[s]})

    status = pd.DataFrame({
        "supplier_id": np.repeat(suppliers["supplier_id"].to_numpy(), T),
        "quarter": np.tile(quarters, S),
        "disrupted": disrupted.ravel(), "delivered_fraction": delivered.ravel().round(3),
        "true_hazard": hazard.ravel().round(5),
    })
    recalls = pd.DataFrame(recall_rows, columns=["supplier_id", "quarter", "classification"])
    disruptions = pd.DataFrame(dis_rows, columns=["supplier_id", "start", "end", "delivered_fraction", "cause"])
    return World(suppliers, products, offers, recalls, disruptions, status, quarters, regional_rate, regional_hit)


def shortage_flags(world: World) -> pd.DataFrame:
    """Product-quarter shortage flag: approved suppliers together ship < 70% of their capacity."""
    st = world.status.set_index(["supplier_id", "quarter"])["delivered_fraction"]
    rows = []
    for pid, g in world.offers.groupby("product_id"):
        for q in world.quarters:
            frac = st.loc[list(zip(g["supplier_id"], [q] * len(g)))].to_numpy()
            share = float((frac * g["capacity"].to_numpy()).sum() / g["capacity"].sum())
            rows.append({"product_id": pid, "quarter": q, "in_shortage": int(share < 0.70)})
    return pd.DataFrame(rows)
