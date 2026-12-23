"""Integrity check of the 100 CSI500 runs, then one table with the same columns as the CSI300 tables."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results" / "external"
MODELS = ["lgb", "mlp", "alstm", "gru", "lstm"]
files = sorted((ROOT / "csi500_seeds").glob("csi500_*/*.json"))
rows, problems = [], []
for p in files:
    r = json.loads(p.read_text())
    m = r["model"].removeprefix("csi500_")
    ok = {"file name": p.parent.name == r["model"] and p.stem == f"seed_{r['seed']:02d}",
          "pool": r["market"] == "csi500", "benchmark": r["benchmark"] == "SH000905"}
    d = pd.read_csv(p.with_name(p.stem + "_daily.csv.gz"), index_col=0, parse_dates=True)
    ex = d["return"] - d["bench"] - d["cost"]
    ok["daily rows"] = len(d) == sum(y["n_days"] for y in r["years"].values()) and d[["return", "bench", "cost"]].notna().all().all()
    ok["return from daily file"] = np.isclose(ex.mean() * 238, r["ann_excess_w_cost"], atol=1e-6)
    ok["IC from daily file"] = np.isclose(d["ic"].mean(), r["IC"], atol=1e-6)
    problems += [f"{p.name} {m}: {k}" for k, v in ok.items() if not v]
    row = {"model": m, "seed": r["seed"], **{k: v for k, v in r.items() if isinstance(v, float) and k not in ("dataset_sec",)}}
    for y, v in r["years"].items():
        row |= {f"{y}_{k}": x for k, x in v.items()}
    rows.append(row | {"n_days": len(d), "first": d.index[0].date(), "last": d.index[-1].date()})
t = pd.DataFrame(rows).sort_values(["model", "seed"])
grid = {(m, s) for m in MODELS for s in range(20)}
have = list(zip(t.model, t.seed))
print("rows", len(t), "| missing", sorted(grid - set(have)), "| extra", sorted(set(have) - grid), "| duplicates", len(have) - len(set(have)),
      "| empty cells", int(t.isna().sum().sum()), "| identical results within a model", int(t.duplicated(["model", "ann_excess_w_cost", "IC"]).sum()))
print("days", t.n_days.unique(), t["first"].unique(), t["last"].unique(), "| problems", problems or "none")
t.drop(columns=["n_days", "first", "last"]).to_csv(ROOT / "seeds_csi500.csv", index=False)
