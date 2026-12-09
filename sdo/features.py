"""Supplier-quarter features and the prediction target.

A row describes supplier s at the END of quarter t, using only information published by then
(recalls, past disruptions, shortages, static firm facts). The target is whether a NEW
disruption starts at s in quarter t+1, which is when the next sourcing decision takes effect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "recalls_class1_4q", "recalls_class2_4q", "recalls_class3_4q", "recalls_8q", "serious_recall_last_q",
    "quarters_since_serious_recall", "disruptions_8q", "quarters_since_disruption", "disrupted_now",
    "shortages_8q", "recall_rate_history", "serious_recall_rate_history", "disruption_rate_history",
    "log_products_marketed", "sterile_share", "price_index",
    "country_India", "country_China", "country_EU",
]


def _rolling_count(wide: pd.DataFrame, window: int) -> pd.DataFrame:
    return wide.rolling(window, min_periods=1).sum()


def _since(flag: pd.DataFrame, cap: int = 12) -> pd.DataFrame:
    """Quarters since the flag was last 1 (cap if never), per column, evaluated at each row."""
    out = np.full(flag.shape, cap, dtype=float)
    arr = flag.to_numpy()
    last = np.full(arr.shape[1], -10**6)
    for t in range(arr.shape[0]):
        last = np.where(arr[t] > 0, t, last)
        out[t] = np.minimum(t - last, cap)
    return pd.DataFrame(out, index=flag.index, columns=flag.columns)


def build_features(suppliers: pd.DataFrame, recalls: pd.DataFrame, disruptions: pd.DataFrame,
                   status: pd.DataFrame, shortages: pd.DataFrame, offers: pd.DataFrame,
                   quarters: pd.PeriodIndex) -> pd.DataFrame:
    sid = suppliers["supplier_id"].to_numpy()
    idx = pd.Index(quarters, name="quarter")

    def wide_counts(df: pd.DataFrame, mask=None) -> pd.DataFrame:
        d = df if mask is None else df[mask]
        w = d.groupby(["quarter", "supplier_id"]).size().unstack(fill_value=0)
        return w.reindex(index=idx, columns=sid, fill_value=0)

    rec = recalls
    c1 = wide_counts(rec, rec["classification"] == "Class I")
    c2 = wide_counts(rec, rec["classification"] == "Class II")
    c3 = wide_counts(rec, rec["classification"] == "Class III")
    serious = c1 + c2
    starts = (disruptions.groupby(["start", "supplier_id"]).size().unstack(fill_value=0)
              .rename_axis("quarter").reindex(index=idx, columns=sid, fill_value=0))
    dis_now = (status.pivot(index="quarter", columns="supplier_id", values="disrupted")
               .reindex(index=idx, columns=sid).fillna(0))

    # shortages of products a supplier is approved for (public FDA shortage list in real mode)
    sh = shortages.merge(offers[["product_id", "supplier_id"]], on="product_id")
    sh_w = (sh[sh["in_shortage"] == 1].groupby(["quarter", "supplier_id"]).size().unstack(fill_value=0)
            .reindex(index=idx, columns=sid, fill_value=0))

    parts = {
        "recalls_class1_4q": _rolling_count(c1, 4), "recalls_class2_4q": _rolling_count(c2, 4),
        "recalls_class3_4q": _rolling_count(c3, 4), "recalls_8q": _rolling_count(c1 + c2 + c3, 8),
        "serious_recall_last_q": (serious > 0).astype(int),
        "quarters_since_serious_recall": _since(serious > 0),
        "disruptions_8q": _rolling_count(starts, 8), "quarters_since_disruption": _since(starts > 0),
        "disrupted_now": dis_now, "shortages_8q": _rolling_count(sh_w, 8),
        # long-run track record: average per quarter over all history observed so far
        "recall_rate_history": (c1 + c2 + c3).expanding().mean(),
        "serious_recall_rate_history": serious.expanding().mean(),
        "disruption_rate_history": starts.expanding().mean(),
    }
    long = pd.concat({k: v.stack() for k, v in parts.items()}, axis=1).reset_index()
    long.columns = ["quarter", "supplier_id"] + list(parts)

    static = suppliers.set_index("supplier_id")
    long["log_products_marketed"] = np.log1p(long["supplier_id"].map(static["n_products_marketed"]))
    long["sterile_share"] = long["supplier_id"].map(static["sterile_share"])
    long["price_index"] = long["supplier_id"].map(static["price_index"]).fillna(1.0)
    for c in ["India", "China", "EU"]:
        long[f"country_{c}"] = (long["supplier_id"].map(static["country"]) == c).astype(int)

    # target: a new disruption starts next quarter (only defined for suppliers healthy now)
    nxt = starts.shift(-1).stack().rename("starts_next").reset_index()
    nxt.columns = ["quarter", "supplier_id", "starts_next"]
    long = long.merge(nxt, on=["quarter", "supplier_id"], how="left")
    long["target"] = (long["starts_next"] > 0).astype(float)
    long.loc[long["quarter"] == idx[-1], "target"] = np.nan          # next quarter not observed
    long.loc[long["disrupted_now"] == 1, "target"] = np.nan          # continuation, not a new event
    long["t"] = long["quarter"].map({q: i for i, q in enumerate(idx)})
    return long.drop(columns="starts_next").sort_values(["t", "supplier_id"]).reset_index(drop=True)


def continuation_rate(status: pd.DataFrame, upto_t: int, quarters: pd.PeriodIndex) -> float:
    """Share of disrupted supplier-quarters still disrupted the next quarter (history only)."""
    wide = status.pivot(index="quarter", columns="supplier_id", values="disrupted").reindex(quarters)
    now, nxt = wide.iloc[:upto_t].to_numpy(), wide.iloc[1:upto_t + 1].to_numpy()
    m = now == 1
    return float(nxt[m].mean()) if m.any() else 0.5
