"""Reliability and replication slope of five public models on two stock pools (20 seeds each), same algorithm for both.

Algorithm: docs/reliability_defs.md, sections 4.1 and 4.10 (commit a9301f9). All C(20,3) = 1,140 choices of three seeds
are enumerated; nothing is sampled. The CSI300 figures must match the reference values before CSI500 is computed."""
import itertools as it
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f as F

ROOT = Path(__file__).resolve().parents[1] / "results" / "external"
MODELS = ["lgb", "mlp", "alstm", "gru", "lstm"]
NAMES = dict(lgb="LightGBM", mlp="MLP", alstm="ALSTM", gru="GRU", lstm="LSTM")
PAIRS = list(it.combinations(range(5), 2))
CHOICES = list(it.combinations(range(20), 3))
REF = dict(s2=(4.98, 2), t2=(13.13, 2), ratio=(1.62, 2), k3=(0.89, 2), slope=(0.92, 2), lo=(0.52, 2), hi=(1.66, 2), s012=(0.72, 2))


def matrix(raw, values, scale=100):
    V = raw.assign(z=values).pivot(index="seed", columns="model", values="z")[MODELS].to_numpy() * scale
    assert V.shape == (20, 5) and np.isfinite(V).all()
    return V


def period(raw, years):
    days = sum(raw[f"{y}_n_days"] for y in years)
    return matrix(raw, sum(raw[f"{y}_ann_excess_w_cost"] * raw[f"{y}_n_days"] for y in years) / days)


def components(a):
    """Seed variance of one model and variance of the models' true mean returns."""
    s2 = a.var(0, ddof=1).mean()
    return s2, max(a.mean(0).var(ddof=1) - s2 / len(a), 0.0)


def reliability(a, n=3):
    s2, t2 = components(a)
    return t2 / (t2 + s2 / n)


def seeds(a, k):
    s2, t2 = components(a)
    return math.inf if t2 <= 0 else math.ceil(s2 / t2 * k / (1 - k))


def k3_interval(a):
    """95% interval of the three-seed reliability from the one-way ANOVA F distribution (section 4.10)."""
    n, m = a.shape
    q, d1, d2 = n * a.mean(0).var(ddof=1) / a.var(0, ddof=1).mean(), m - 1, m * (n - 1)
    r = lambda c: max((q / c - 1) / n, 0)
    k3 = lambda r: 3 * r / (3 * r + 1)
    return k3(r(F.ppf(.975, d1, d2))), k3(r(F.ppf(.025, d1, d2)))


def replication(V):
    D = np.array([V[list(c)].mean(0) for c in CHOICES])
    E = (V.sum(0) - 3 * D) / 17
    slope = np.array([np.cov(x, y)[0, 1] / x.var(ddof=1) for x, y in zip(D, E)])
    d = np.array([D[:, a] - D[:, b] for a, b in PAIRS])
    e = np.array([E[:, a] - E[:, b] for a, b in PAIRS])
    lead, kept = np.abs(d).mean(), (np.sign(d) * e).mean()
    return dict(slope=slope.mean(), lo=slope.min(), hi=slope.max(), s012=slope[0], lead=lead, kept=kept, share=kept / lead)


def summary(V):
    s2, t2 = components(V)
    lo, hi = k3_interval(V)
    return dict(s2=s2, t2=t2, ratio=(t2 / s2) ** .5, k3=reliability(V), k3_lo=lo, k3_hi=hi, n50=seeds(V, .5), n80=seeds(V, .8), **replication(V))


def analyze(raw):
    V = matrix(raw, raw.ann_excess_w_cost)
    out = dict(V=V, ret=summary(V), loo={NAMES[m]: reliability(np.delete(V, j, 1)) for j, m in enumerate(MODELS)})
    out["period"] = {k: period(raw, y) for k, y in (("2017.1—2018.12", [2017, 2018]), ("2019.1—2020.7", [2019, 2020]))}
    out["ir"], out["ic"] = summary(matrix(raw, raw.ir_w_cost, 1)), summary(matrix(raw, raw.IC, 1))
    return out


def report(A):
    L = []
    row = lambda *c: L.append("| " + " | ".join(str(x) for x in c) + " |")
    L += ["# 五个公开模型的信度与复现斜率：沪深300与中证500", "",
          "每个市场五个模型 × 随机种子 0—19。由 `external/csi500_analyze.py` 生成；算法见 `reliability-defs` 分支 a9301f9 的 docs/reliability_defs.md 第 4.1、4.10 节。",
          "两个市场只有股票池和基准指数（沪深300指数、中证500指数）不同。全部枚举 1,140 种取法，没有随机抽样和自助法。", "",
          "## 扣除成本后的年化超额收益", "", "| 量 | 沪深300 | 中证500 |", "|---|---:|---:|"]
    r = [a["ret"] for a in A]
    two = lambda name, fn: row(name, *(fn(x) for x in r))
    two("σ₁²（种子间方差，百分点²）", lambda x: f"{x['s2']:.2f}")
    two("τ_m²（模型间方差，百分点²）", lambda x: f"{x['t2']:.2f}")
    two("τ/σ", lambda x: f"{x['ratio']:.2f}")
    two("三个种子的信度 κ", lambda x: f"{x['k3']:.2f}")
    two("κ 的 95% 置信区间（F 分布，假定正态）", lambda x: f"{x['k3_lo']:.2f} 至 {x['k3_hi']:.2f}")
    two("κ ≥ 0.5 所需种子数", lambda x: x["n50"])
    two("κ ≥ 0.8 所需种子数", lambda x: x["n80"])
    two("复现斜率，1,140 种取法平均", lambda x: f"{x['slope']:.2f}")
    two("复现斜率在取法之间的范围（不是置信区间）", lambda x: f"{x['lo']:.2f} 至 {x['hi']:.2f}")
    two("复现斜率，取种子 0—2", lambda x: f"{x['s012']:.2f}")
    two("三个种子上的收益差（百分点）", lambda x: f"{x['lead']:.2f}")
    two("其余 17 个种子上的收益差（百分点）", lambda x: f"{x['kept']:.2f}")
    two("两者之比", lambda x: f"{x['share']:.2f}")
    L += ["", "## 各模型 20 个种子的年化超额收益（%）", "", "| 市场 | 模型 | 均值 | 标准差 | 最小值 | 最大值 |", "|---|---|---:|---:|---:|---:|"]
    for mk, a in zip(("沪深300", "中证500"), A):
        for j, m in enumerate(MODELS):
            v = a["V"][:, j]
            row(mk, NAMES[m], *(f"{x:.2f}" for x in (v.mean(), v.std(ddof=1), v.min(), v.max())))
    L += ["", "## 依次去掉一个模型后的信度（三个种子）", "", "| 去掉 | 沪深300 | 中证500 |", "|---|---:|---:|"]
    for m in NAMES.values():
        row(m, *(f"{a['loo'][m]:.2f}" for a in A))
    L += ["", "## 分时期", "", "| 市场 | 时期 | 平均标准差（百分点） | τ/σ | κ，n = 3 | κ 的 95% 置信区间 | κ ≥ 0.5 所需种子数 | κ ≥ 0.8 所需种子数 |", "|---|---|---:|---:|---:|---|---:|---:|"]
    for mk, a in zip(("沪深300", "中证500"), A):
        for k, X in a["period"].items():
            s2, t2 = components(X)
            row(mk, k, f"{s2 ** .5:.2f}", f"{(t2 / s2) ** .5:.2f}", f"{reliability(X):.2f}", "{:.2f} 至 {:.2f}".format(*k3_interval(X)), seeds(X, .5), seeds(X, .8))
    L += ["", "各模型分时期均值（%）：", "", "| 市场 | 时期 | " + " | ".join(NAMES.values()) + " |", "|---|---|" + "---:|" * 5]
    for mk, a in zip(("沪深300", "中证500"), A):
        for k, X in a["period"].items():
            row(mk, k, *(f"{x:.2f}" for x in X.mean(0)))
    L += ["", "## 其他指标", "", "| 指标 | 市场 | τ/σ | κ，n = 3 | κ 的 95% 置信区间 | 复现斜率平均 | 取法之间的范围 | 种子 0—2 |", "|---|---|---:|---:|---|---:|---|---:|"]
    for k, nm in (("ir", "信息比率（扣除成本）"), ("ic", "IC")):
        for mk, a in zip(("沪深300", "中证500"), A):
            x = a[k]
            row(nm, mk, f"{x['ratio']:.2f}", f"{x['k3']:.2f}", f"{x['k3_lo']:.2f} 至 {x['k3_hi']:.2f}", f"{x['slope']:.2f}", f"{x['lo']:.2f} 至 {x['hi']:.2f}", f"{x['s012']:.2f}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    a = analyze(pd.concat([pd.read_csv(ROOT / f) for f in ("seeds_lgb_mlp.csv", "seeds_gru_lstm_alstm.csv")]))
    bad = {k: (a["ret"][k], v) for k, (v, d) in REF.items() if f"{a['ret'][k]:.{d}f}" != f"{v:.{d}f}"}
    print("CSI300 check:", {k: round(float(a["ret"][k]), 4) for k in REF}, "MISMATCH " + str(bad) if bad else "all match")
    if bad:
        raise SystemExit(1)
    text = report([a, analyze(pd.read_csv(ROOT / "seeds_csi500.csv"))])
    (ROOT / "csi300_vs_csi500.md").write_text(text, encoding="utf-8")
    print(text)
