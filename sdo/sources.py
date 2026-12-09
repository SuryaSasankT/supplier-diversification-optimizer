"""Real public data from openFDA: drug recalls (enforcement reports), drug shortages, NDC directory.

Download (run on your own computer; openFDA is free, an API key only raises rate limits):
    python -m sdo.sources --fetch recalls      # api.fda.gov/drug/enforcement.json -> data/recalls.json
    python -m sdo.sources --fetch shortages    # api.fda.gov/drug/shortages.json   -> data/shortages.json
    python -m sdo.sources --fetch ndc          # api.fda.gov/drug/ndc.json (generic Rx) -> data/ndc.json

Then build the same tables the simulator produces:
    world = build_real_world("data/recalls.json", "data/shortages.json", "data/ndc.json")

How the public records map to the model
* Suppliers = labelers in the NDC directory (firm names normalised, e.g. "Inc.", "LLC" dropped).
* Products = generic name + dosage form with at least 2 approved labelers.
* Recalls (enforcement reports) give each firm's Class I/II/III recall history by quarter.
* A supplier counts as DISRUPTED in a quarter when it is named on an FDA shortage record that is
  open that quarter (reason often "manufacturing delays" or "discontinuation"). This is a proxy:
  FDA does not publish plant shutdowns directly.
* Not public, so assumed and clearly marked: purchase prices (use NADAC, see the pharmacy project,
  or your own contract prices), demand volumes and supplier capacities.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA_DIR, SETTINGS, Settings
from .simulate import World

ENDPOINTS = {
    "recalls": ("https://api.fda.gov/drug/enforcement.json", {}),
    "shortages": ("https://api.fda.gov/drug/shortages.json", {}),
    "ndc": ("https://api.fda.gov/drug/ndc.json",
            {"search": 'marketing_category:"ANDA" AND product_type:"HUMAN PRESCRIPTION DRUG"'}),
}
SUFFIXES = r"\b(INCORPORATED|INC|LLC|L\.L\.C|LTD|LIMITED|CORP|CORPORATION|CO|COMPANY|PLC|GMBH|AG|SA|S\.A|LP|USA|US|PVT|PRIVATE)\b"


def normalize_firm(name: str) -> str:
    """'Hospira, Inc.' and 'HOSPIRA INC' -> 'HOSPIRA'."""
    s = re.sub(r"[^A-Z0-9 ]", " ", str(name).upper())
    s = re.sub(SUFFIXES.replace(r"\.", ""), " ", s)
    return re.sub(r"\s+", " ", s).strip()


def fetch(kind: str, out: Path | None = None, page: int = 1000, pause: float = 0.3,
          max_records: int = 26_000, api_key: str | None = None) -> Path:
    """Page through an openFDA endpoint (openFDA caps skip at 25,000; narrow the search beyond that)."""
    url, params = ENDPOINTS[kind]
    out = out or DATA_DIR / f"{kind}.json"
    records, skip = [], 0
    while skip < max_records:
        q = {**params, "limit": page, "skip": skip, **({"api_key": api_key} if api_key else {})}
        with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(q)}", timeout=60) as resp:
            body = json.load(resp)
        batch = body.get("results", [])
        records.extend(batch)
        total = body.get("meta", {}).get("results", {}).get("total", len(records))
        skip += page
        if not batch or skip >= total:
            break
        time.sleep(pause)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records))
    print(f"saved {len(records):,} {kind} records to {out}")
    return out


# ----------------------------------------------------------------------------- parsers
def load_recalls(path: str | Path) -> pd.DataFrame:
    raw = pd.DataFrame(json.loads(Path(path).read_text()))
    date = pd.to_datetime(raw.get("recall_initiation_date"), format="%Y%m%d", errors="coerce")
    date = date.fillna(pd.to_datetime(raw.get("report_date"), format="%Y%m%d", errors="coerce"))
    out = pd.DataFrame({"firm": raw["recalling_firm"].map(normalize_firm), "date": date,
                        "classification": raw["classification"].astype(str).str.strip(),
                        "country": raw.get("country", pd.Series("", index=raw.index)).fillna("")})
    return out.dropna(subset=["date"])


def load_shortages(path: str | Path) -> pd.DataFrame:
    raw = pd.DataFrame(json.loads(Path(path).read_text()))
    start = pd.to_datetime(raw.get("initial_posting_date"), errors="coerce", format="mixed")
    updated = pd.to_datetime(raw.get("update_date"), errors="coerce", format="mixed")
    status = raw.get("status", pd.Series("", index=raw.index)).fillna("").str.lower()
    out = pd.DataFrame({"firm": raw.get("company_name", pd.Series("", index=raw.index)).map(normalize_firm),
                        "generic_name": raw.get("generic_name", pd.Series("", index=raw.index)).fillna("").str.upper(),
                        "start": start, "end": updated.where(status.str.contains("resolved")),
                        "reason": raw.get("shortage_reason", pd.Series("", index=raw.index)).fillna("")})
    return out.dropna(subset=["start"])


def load_ndc(path: str | Path) -> pd.DataFrame:
    raw = pd.DataFrame(json.loads(Path(path).read_text()))
    route = raw.get("route", pd.Series([[]] * len(raw))).map(lambda r: " ".join(r) if isinstance(r, list) else str(r))
    return pd.DataFrame({
        "firm": raw["labeler_name"].map(normalize_firm),
        "generic_name": raw["generic_name"].fillna("").str.upper().str.strip(),
        "dosage_form": raw["dosage_form"].fillna("").str.lower(),
        "sterile": (route.str.upper().str.contains("INTRAVENOUS|INTRAMUSCULAR|SUBCUTANEOUS")
                    | raw["dosage_form"].fillna("").str.upper().str.contains("INJECT")).astype(int),
    })


# ----------------------------------------------------------------------------- world
def build_real_world(recalls_path, shortages_path, ndc_path, cfg: Settings = SETTINGS,
                     start: str = "2019Q1", max_products: int = 60, seed: int | None = None) -> World:
    rng = np.random.default_rng(cfg.seed if seed is None else seed)
    rec, sh, ndc = load_recalls(recalls_path), load_shortages(shortages_path), load_ndc(ndc_path)
    quarters = pd.period_range(start, pd.Timestamp.today().to_period("Q") - 1, freq="Q")

    # products: generic name + form with >= 2 labelers
    ndc = ndc.drop_duplicates(["firm", "generic_name", "dosage_form"])
    counts = ndc.groupby(["generic_name", "dosage_form"])["firm"].nunique()
    keep = counts[counts >= 2].index
    if len(keep) > max_products:
        keep = keep[rng.choice(len(keep), max_products, replace=False)]
    prod = pd.DataFrame(list(keep), columns=["generic_name", "dosage_form"])
    prod.insert(0, "product_id", [f"P{i:03d}" for i in range(len(prod))])
    prod = prod.merge(ndc.groupby(["generic_name", "dosage_form"])["sterile"].max().reset_index(),
                      on=["generic_name", "dosage_form"])
    prod["ther_class"] = "unknown"
    prod["critical"] = prod["sterile"]                     # assumption: injectables treated as critical
    prod["demand"] = np.round(np.exp(rng.normal(11.0, 0.8, len(prod))), -2).astype(int)   # ASSUMED
    prod["ref_price"] = np.round(np.exp(rng.normal(np.where(prod["sterile"] == 1, 0.3, -1.0), 0.8)), 3)  # ASSUMED

    offers = prod[["product_id", "generic_name", "dosage_form", "demand", "ref_price"]].merge(
        ndc[["firm", "generic_name", "dosage_form"]], on=["generic_name", "dosage_form"])
    firms = sorted(offers["firm"].unique())
    sid = {f: f"S{i:04d}" for i, f in enumerate(firms)}
    offers["supplier_id"] = offers["firm"].map(sid)
    offers["price"] = (offers["ref_price"] * np.exp(rng.normal(0, 0.08, len(offers)))).round(4)        # ASSUMED
    offers["capacity"] = (offers["demand"] * rng.uniform(0.45, 1.3, len(offers))).round(-2)           # ASSUMED
    offers = offers[["product_id", "supplier_id", "price", "capacity"]].reset_index(drop=True)

    country = (rec.groupby("firm")["country"].agg(lambda s: s.mode().iat[0] if len(s.mode()) else "")
               .reindex(firms).fillna(""))
    country = country.map(lambda c: "US" if c in ("", "United States") else
                          ("India" if c == "India" else "China" if c == "China" else "EU"))
    suppliers = pd.DataFrame({
        "supplier_id": [sid[f] for f in firms], "name": firms, "country": country.to_numpy(),
        "n_products_marketed": ndc.groupby("firm").size().reindex(firms).fillna(1).astype(int).to_numpy(),
        "sterile_share": ndc.groupby("firm")["sterile"].mean().reindex(firms).fillna(0).round(3).to_numpy(),
        "price_index": 1.0,
    })

    rec = rec[rec["firm"].isin(sid)].copy()
    rec["supplier_id"] = rec["firm"].map(sid)
    rec["quarter"] = rec["date"].dt.to_period("Q")
    recalls = rec[rec["quarter"].isin(quarters)][["supplier_id", "quarter", "classification"]]

    # disruption proxy: named on an open FDA shortage record during the quarter
    sh = sh[sh["firm"].isin(sid)].copy()
    S, T = len(firms), len(quarters)
    disrupted = np.zeros((S, T), dtype=int)
    pos = {f: i for i, f in enumerate(firms)}
    qs = quarters.to_timestamp()
    qe = quarters.to_timestamp(how="end")
    for _, r in sh.iterrows():
        end = r["end"] if pd.notna(r["end"]) else pd.Timestamp.today()
        disrupted[pos[r["firm"]]] |= ((qs <= end) & (qe >= r["start"])).astype(int)
    frac = np.where(disrupted == 1, 0.3, 1.0)                                               # ASSUMED
    status = pd.DataFrame({"supplier_id": np.repeat(suppliers["supplier_id"].to_numpy(), T),
                           "quarter": np.tile(quarters, S), "disrupted": disrupted.ravel(),
                           "delivered_fraction": frac.ravel(), "true_hazard": np.nan})
    rows = []
    for s in range(S):
        d = disrupted[s]
        for t in np.flatnonzero(d & np.r_[1, 1 - d[:-1]]):
            e = t
            while e + 1 < T and d[e + 1]:
                e += 1
            rows.append({"supplier_id": suppliers.at[s, "supplier_id"], "start": quarters[t], "end": quarters[e],
                         "delivered_fraction": 0.3, "cause": "shortage record"})
    disruptions = pd.DataFrame(rows, columns=["supplier_id", "start", "end", "delivered_fraction", "cause"])
    return World(suppliers, prod, offers, recalls, disruptions, status, quarters,
                 regional_rate=np.nan, regional_hit=np.nan)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", choices=list(ENDPOINTS), action="append", required=True)
    ap.add_argument("--api-key")
    a = ap.parse_args()
    for kind in a.fetch:
        fetch(kind, api_key=a.api_key)
