"""Across-seed comparison of the CSI300 and CSI500 pools: five models x 20 seeds each.

reliability(n) = Vb / (Vb + Vw/n), one-way random-effects variance components (models = groups, seeds = replicates);
replication slope(n) = pooled OLS slope of a model's mean over n fresh seeds on its mean over n other seeds (both
centred across models within a draw), from random disjoint seed splits. 95% intervals: bootstrap of seeds within model
(models held fixed). Written and run on CSI300 before the CSI500 runs were complete."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results" / "external"
MODELS = ["lgb", "mlp", "gru", "lstm", "alstm"]
METRICS = ["IC", "Rank IC", "ann_excess_w_cost", "ir_w_cost"]
NS = (1, 3, 5, 10, 20)


def load_csi300() -> pd.DataFrame:
    d = pd.concat([pd.read_csv(ROOT / f"seeds_{f}.csv") for f in ("lgb_mlp", "gru_lstm_alstm")])
    d["seed"] = pd.to_numeric(d["seed"], errors="coerce")
    return d[d["model"].isin(MODELS) & d["seed"].between(0, 19)]


def load_csi500() -> pd.DataFrame:
    rows = []
    for m in MODELS:
        for p in sorted((ROOT / "csi500_seeds" / f"csi500_{m}").glob("seed_[0-9][0-9].json")):
            r = json.loads(p.read_text())
            assert r["market"] == "csi500" and r["benchmark"] == "SH000905" and r["model"] == f"csi500_{m}", p
            assert r["seed"] == int(p.stem[-2:]) == r["model_cfg"]["kwargs"]["seed"], p
            assert len(pd.read_csv(p.with_name(p.stem + "_daily.csv.gz"))) == sum(y["n_days"] for y in r["years"].values()), p
            rows.append({"model": m, "seed": r["seed"], **{k: r[k] for k in METRICS}})
    return pd.DataFrame(rows)


def matrix(d: pd.DataFrame, metric: str) -> np.ndarray:
    w = d.pivot(index="model", columns="seed", values=metric).loc[MODELS]
    assert w.shape == (5, 20) and w.notna().all().all(), f"incomplete: {w.notna().sum(axis=1).to_dict()}"
    return w.to_numpy()


def components(x):
    """x: (..., models, seeds) -> between-model variance (floored at 0), within-model seed variance"""
    vw = x.var(axis=-1, ddof=1).mean(axis=-1)
    return np.maximum(x.mean(axis=-1).var(axis=-1, ddof=1) - vw / x.shape[-1], 0), vw


def reliability(x, n):
    vb, vw = components(x)
    return vb / (vb + vw / n)


def slope(x, n, rng, draws=20000):
    idx = rng.random((draws, *x.shape)).argsort(axis=-1)
    y = np.take_along_axis(np.broadcast_to(x, idx.shape), idx, axis=-1)
    a, b = y[..., :n].mean(-1), y[..., n:2 * n].mean(-1)
    top = (a.argmax(1) == b.argmax(1)).mean()
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    return (a * b).sum() / (a * a).sum(), top


def main(markets) -> None:
    for name, d in markets.items():
        print(f"\n## {name}\n\n| model | " + " | ".join(METRICS) + " |\n|---|" + "---|" * len(METRICS))
        for m in MODELS:
            g = d[d["model"] == m]
            print(f"| {m} | " + " | ".join(f"{g[k].mean():.4f} ± {g[k].std():.4f}" for k in METRICS) + " |")
        print("\n| metric | " + " | ".join(f"rel n={n}" for n in NS) + " | rel n=3 95% CI | slope n=3 | slope n=10 | same best model, n=3 |")
        print("|---|" + "---|" * (len(NS) + 4))
        for k in METRICS:
            x, rng = matrix(d, k), np.random.default_rng(0)
            i = rng.integers(0, 20, (5000, 5, 20))
            lo, hi = np.percentile(reliability(np.take_along_axis(np.broadcast_to(x, i.shape), i, -1), 3), [2.5, 97.5])
            (s3, top), (s10, _) = slope(x, 3, rng), slope(x, 10, rng)
            print(f"| {k} | " + " | ".join(f"{reliability(x, n):.3f}" for n in NS) + f" | {lo:.3f}–{hi:.3f} | {s3:.3f} | {s10:.3f} | {top:.0%} |")


if __name__ == "__main__":
    ms = {"CSI300": load_csi300()}
    if "--csi300-only" not in sys.argv:
        ms["CSI500"] = load_csi500()
    main(ms)
