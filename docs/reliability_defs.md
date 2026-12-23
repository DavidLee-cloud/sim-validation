# 信度与复现斜率：算法、数值与代码（沪深300）

用途：在另一股票池上用完全相同的算法计算这两个量。公式、数字和代码均抄自已有稿件与代码，没有重跑实验；没有找到的项目写“没找到”。

记号：n 为决策随机种子数；d 为 n 个决策随机种子上的平均收益差；e 为其余随机种子上的平均收益差；σ² 为单个随机种子上收益差的误差方差；τ² 为真实差别的方差；κ 为信度。

## 0. 计算另一股票池时照此做

1. 输入：五个模型 × 随机种子 0—19 的 `ann_excess_w_cost`（扣除交易成本后相对基准指数的年化超额收益，小数），乘 100 化为百分点，得到 20×5 矩阵 V。基准换成该股票池对应的指数。
2. 信度：4.1 节的 `components` 与 `reliability`，n = 3。
3. 复现斜率：4.1 节的 `slope`，对 C(20,3) = 1,140 种取法**全部枚举**，报告平均值，另列范围。
4. 模型间比较的这两个量没有随机抽样，不需要随机数种子，也没有自助法。
5. 应先用沪深300的数据核对：κ 0.89、τ/σ 1.62、σ₁² 4.98、τ_m² 13.13、斜率平均 0.92（0.52 至 1.66）、随机种子 0—2 的斜率 0.72。

## 1. 信度

### 1.1 公式

κ = τ² / (τ² + σ²/n)

使 κ 不低于 k 所需的随机种子数：n ≥ (σ/τ)² · k/(1−k)，向上取整。

### 1.2 五个公开模型之间（主要的一组）

- **比较对象**：LightGBM、MLP、ALSTM、GRU、LSTM，都用平台的 Alpha158 配置，各 20 个随机种子（0—19）；两两组成 10 对。
- **指标**：扣除交易成本后相对沪深300指数的年化超额收益，单位为百分点。它由平台的 `risk_analysis(freq="day")` 对日超额收益（组合收益 − 基准收益 − 成本）计算。
- **种子间方差**：σ₁² = 五个模型各自在 20 个随机种子之间的样本方差（ddof=1）的平均。
- **模型间方差**：τ_m² = 五个模型 20 个随机种子均值的样本方差（ddof=1）− σ₁²/20。**已减去抽样误差**。
- **负值**：记为 0。
- **换算到两个模型的收益差**：τ² = 2τ_m²，σ² = 2σ₁²；系数 2 约去，所以 κ = τ_m²/(τ_m² + σ₁²/n)，τ/σ = τ_m/σ₁。
- τ_m² 用全部 20 个随机种子估计，κ 再按 n = 3 计算，两处的种子数不同。
- **分时期**：先用各年的年化超额收益按该年交易日数加权平均，得到该时期的 20×5 矩阵，再按同样方法计算。时期为 2017—2018 年和 2019 年至 2020 年 7 月。

### 1.3 同一模型的修改

- **比较对象**：候选设定与现行设定在共同随机种子上的配对收益差。共三组：端到端模型的开发比较 39 次（剔除两次删除整层后 37 次，称一般修改）、LightGBM 的修改 18 次、MLP 的修改 18 次。
- **指标**：端到端模型为扣除交易成本后的年化收益；LightGBM、MLP 为扣除交易成本后的年化超额收益。另用信息系数（IC）各算一遍。
- **σ²**：每次比较的收益差在所用全部随机种子（决策种子与其他种子合在一起）之间的样本方差，再对各次比较取平均。
- **τ² 有两种估计，稿中报告为一个范围**，都减去抽样误差，负值记为 0：
  - 决策种子估计：各次比较 d 的样本方差 − σ²/3；
  - 其他种子估计：各次比较 e 的样本方差 − 平均（该次比较收益差的样本方差 / 其他随机种子个数）。
- **这个范围的两端是两种估计，不是置信区间。**
- LightGBM 的修改中，3 次在全部随机种子上与现行设定结果相同，估计 σ²、τ² 时剔除，余 15 次。

### 1.4 扣除现行设定共同误差的估计（只用于端到端模型的一般修改）

同一现行设定下的比较共用它的随机种子误差，用组内方差分析扣除：

τ̂² = Σ_g [SS_g − (J_g − 1)·s_g²/n_g] / Σ_g (J_g − 1)

其中 J_g 为第 g 个现行设定下的候选数，n_g 为共同随机种子数，SS_g 为候选平均收益差的组内离差平方和，s_g² 为扣除候选均值与种子均值后的残差均方。95% 置信区间由 Σ_g SS_g/(τ² + s_g²/n_g) 近似服从自由度 Σ_g(J_g − 1) 的卡方分布反解，假定正态。代码中点估计本身不截断，区间端点截断在 0。

## 2. 复现斜率

### 2.1 公式

斜率 = Cov(d, e) / Var(d)，即 e 对 d 的最小二乘回归斜率。总体斜率等于 κ。

### 2.2 五个公开模型之间

- **种子怎么分**：从 20 个随机种子中取 3 个作决策种子，其余 17 个作其他种子；五个模型用相同的划分。
- **抽多少次**：不是随机抽样，枚举全部 1,140 种取法；每种取法得一个斜率，报告 1,140 个斜率的平均。
- **回归**：每种取法只有 5 个点，横轴为各模型在 3 个种子上的平均收益，纵轴为它在其余 17 个种子上的平均收益。**有截距**（协方差除以方差，等同于两边各减去五个模型的均值）。
- 与用全部两两收益差（两个方向都计入）作**过原点**回归所得的斜率相同。只计一个方向时不保证相同。
- **置信区间**：没找到；稿中注明这一点不作区间估计。1,140 种取法相互重叠，0.52 至 1.66 只是取法之间的范围，不是置信区间。

### 2.3 同一模型的修改

| 比较 | 决策种子 | 其他种子 | 回归 | 95% 区间 |
|---|---|---|---|---|
| 端到端模型的开发比较 | 按存档时间排序的前三个共同种子 | 其余共同种子 | 每个现行设定一个截距（组内去均值），只有一次比较的现行设定不参与，余 38 次和 36 次 | HC3 标准误，t 分布 |
| 沪深300检验 | 三个 | 四个新种子 | 一个截距，8 个点 | 自助法，按比较抽样 |
| LightGBM、MLP 的修改 | 第 1 轮 0—2；第 2、3 轮 12—14 | 3—11 | 一个截距，各 18 个点（含结果相同的比较） | 自助法，按比较抽样 |

合并斜率为三个斜率的逆方差加权平均，权数为自助法标准误平方的倒数，区间为 ±1.96 × 标准误。

### 2.4 复现比例（常与斜率一起报告）

|d| 的均值为“三个种子上的收益差”，sign(d)·e 的均值为“其他种子上的收益差”，两者之比为复现比例。五个公开模型之间，三个数都先对 1,140 种取法平均。

## 3. 沪深300上的全部数值

### 3.1 五个公开模型之间

| 量 | 数值 | 种子数 | 95% 置信区间 | 出处 |
|---|---:|---|---|---|
| σ₁² | 4.98 | 20 | 没找到 | 附录 A.4 |
| τ_m² | 13.13 | 20 | 没找到 | 附录 A.4 |
| τ/σ | 1.62 | 20 | 没找到 | 第 5.2 节、表 3 |
| κ，n = 3 | 0.89 | 20 个估计，按 3 个计算 | 稿中没找到，见 3.4 节 | 第 5.2 节、表 3、表 7 |
| κ，n = 5 / 10 / 20 / 45 | 0.93 / 0.96 / 0.98 / 0.99 | 同上 | 没找到 | 表 7 |
| κ ≥ 0.5 所需种子数 | 1 | — | 没找到 | 表 3 |
| κ ≥ 0.8 所需种子数 | 2 | — | 没找到 | 表 S9 |
| 复现斜率，1,140 种取法平均 | 0.92 | 3 对 17 | 没找到（取法之间的范围 0.52 至 1.66） | 表 2、表 3、补充材料 S5.2 |
| 复现斜率，取种子 0—2 | 0.72 | 3 对 17 | 没找到 | 补充材料 S5.2 |
| 收益差：三个种子 / 其余 17 个 / 复现比例 | 4.64 / 4.13 / 0.89 | 3 对 17 | 没找到 | 第 5.1 节、表 2 |

依次去掉一个模型后的 κ（n = 3）。稿中只写范围 0.78 至 0.93（第 5.2 节），逐项数字出自代码输出：

| 去掉 | LightGBM | MLP | ALSTM | GRU | LSTM |
|---|---:|---:|---:|---:|---:|
| κ | 0.78 | 0.89 | 0.93 | 0.89 | 0.90 |

分时期（表 S9、第 5.2 节；置信区间没找到，分时期的复现斜率没找到）：

| 回测期 | 平均标准差（百分点） | τ/σ | κ，n = 3 | κ ≥ 0.8 所需种子数 |
|---|---:|---:|---:|---:|
| 2017.1—2020.7 | 2.23 | 1.62 | 0.89 | 2 |
| 2017—2018 | 3.14 | 0.88 | 0.70 | 6 |
| 2019.1—2020.7 | 3.05 | 1.66 | 0.89 | 2 |

各模型 20 个随机种子上的年化超额收益（%，表 S7），供核对：

| 模型 | 均值 | 标准差 | 最小值 | 最大值 |
|---|---:|---:|---:|---:|
| LightGBM | 10.69 | 1.59 | 7.94 | 13.47 |
| MLP | 8.14 | 1.69 | 4.85 | 10.91 |
| ALSTM | 3.96 | 3.11 | −2.81 | 7.95 |
| GRU | 2.62 | 1.80 | −1.89 | 6.07 |
| LSTM | 2.51 | 2.57 | −1.79 | 7.80 |

### 3.2 同一模型的修改

κ 按 n = 3 计算；κ 与 τ/σ 的范围为两种估计，其置信区间稿中没找到。出处为表 3，收益的斜率同见表 2。

| 比较 | 指标 | 次数 | τ/σ | κ | 复现斜率（95% 区间） | κ ≥ 0.5 所需种子数 |
|---|---|---:|---|---|---|---|
| 端到端模型，全部 | 收益 | 39 | 0.35 至 0.46 | 0.27 至 0.39 | 0.40（0.01 至 0.79） | 5 至 9 |
| 端到端模型，一般修改 | 收益 | 37 | 0.14 至 0.16 | 0.05 至 0.07 | 0.08（−0.45 至 0.61） | 41 至 55 |
| 端到端模型，一般修改 | IC | 37 | 0.60 至 1.13 | 0.52 至 0.79 | 0.71（0.51 至 0.91） | 1 至 3 |
| LightGBM 的修改 | 收益 | 18 | 0 至 0.22 | 0 至 0.12 | 0.18（−0.38 至 0.60） | 22 以上 |
| LightGBM 的修改 | IC | 18 | 0.51 至 0.54 | 0.44 至 0.47 | 0.55（0.24 至 0.72） | 4 |
| MLP 的修改 | 收益 | 18 | 0 | 0 | 0.08（−0.23 至 0.28） | 无有限值 |
| MLP 的修改 | IC | 18 | 0.43 至 0.60 | 0.36 至 0.52 | 0.79（0.62 至 0.98） | 3 至 6 |

种子数：端到端模型每次比较 3 个决策种子、2 至 9 个其他种子；LightGBM、MLP 为 3 个决策种子、9 个其他种子。

端到端模型一般修改在其他种子数下的 κ（表 7）：n = 5 为 0.08 至 0.11，n = 10 为 0.15 至 0.20，n = 20 为 0.27 至 0.33，n = 45 为 0.45 至 0.53。

其他斜率：

| 比较 | 斜率 | 95% 区间 | 种子 | 出处 |
|---|---:|---|---|---|
| 沪深300检验，8 次，收益 | 0.19 | −0.46 至 1.82 | 3 对 4 | 表 2、补充材料 S3 |
| 合并：端到端模型 36 次与 LightGBM、MLP 各 18 次，收益 | 0.09 | −0.11 至 0.29 | 见 2.3 节 | 第 5.1 节、表 2 |
| 端到端模型一般修改，IC 斜率 − 收益斜率 | 0.63 | 0.15 至 1.16 | 3 对 2 至 9 | 第 5.2 节 |
| LightGBM 的修改，IC，只换种子（2017—2018 年内） | 0.64 | 正文没找到；代码输出 0.38 至 0.83 | 3 对 9 | 第 5.5 节 |
| LightGBM 的修改，IC，种子与时期都换 | 0.21 | 正文没找到；代码输出 0.06 至 0.31 | 3 对 9 | 第 5.5 节 |
| 上两行之差 | 0.44 | 0.22 至 0.61 | 3 对 9 | 第 5.5 节 |
| 种子与时期都换，按两个时期的 IC 平均水平调整 | 0.39 | 0.10 至 0.58 | 3 对 9 | 第 5.5 节 |

第 5.5 节这四行剔除了与现行设定结果相同的 3 次比较，余 15 次。

端到端模型一般修改，改为随机抽取决策种子（36 次比较，重复 2,000 次，补充材料 S2）：各次比较独立抽取时，斜率中位数 0.02（第 5 至 95 百分位 −0.18 至 0.19）；同一现行设定下共用一组时，中位数 0.24（0.05 至 0.47）。

### 3.3 组内方差分析（附录 A.4，σ² = 11.27）

| 所用比较 | 次数 | τ̂² | τ² 的 95% 置信区间 | κ ≥ 0.5 所需种子数 | 其 95% 置信区间 |
|---|---:|---:|---|---:|---|
| 端到端模型一般修改 | 36 | 0.56 | 0.04 至 1.65 | 约 20 | 7 至 281 |
| 剔除一次影响较大的比较 | 35 | 0.33 | 0.00 至 1.25 | 约 34 | 约 9 至无有限值 |
| 只用与最终模型的比较 | 14 | 1.15 | 0.16 至 4.51 | 约 10 | 2.5 至 72 |
| 其余比较 | 22 | 0.13 | 0.00 至 1.28 | 约 85 | 约 9 至无有限值 |

后三行的 τ̂² 及其区间出自代码输出，稿中只写所需种子数。两种主要估计的 τ² 为 0.281 与 0.206，对应 41 与 55 个种子。

### 3.4 已算出、尚未写入稿件的数值

下列数值由已保存的结果另行算出，**现稿中没有**，引用时须注明。

五个公开模型之间，单因素方差分析，区间由 F 分布得到（自由度 4 与 95），假定正态：

| 指标 | κ，n = 3 | 95% 置信区间 | 复现斜率 |
|---|---:|---|---:|
| 收益（扣除成本） | 0.89 | 0.72 至 0.99 | 0.92 |
| 收益（扣除成本），去掉 LightGBM | 0.78 | 0.50 至 0.98 | 没找到 |
| 收益（不计成本） | 0.90 | 0.74 至 0.99 | 0.93 |
| 信息比率（扣除成本） | 0.81 | 0.57 至 0.97 | 0.85 |
| IC | 0.87 | 没找到 | 0.89 |
| 最大回撤 | 0.41 | 0.12 至 0.87 | 没找到 |

收益（扣除成本）一行，κ ≥ 0.5 与 κ ≥ 0.8 所需种子数的置信上限为 2 个和 5 个。IC 的 τ/σ 为 1.51。

同一模型的修改，κ（n = 3）按组内方差分析估计：

| 比较 | 次数 | κ | 95% 置信区间 |
|---|---:|---:|---|
| 端到端模型的一般修改 | 36 | 0.13 | 0.01 至 0.30 |
| LightGBM 的修改 | 15 | 0.17 | 0.05 至 0.42 |
| MLP 的修改 | 18 | 0.04 | 0 至 0.21 |

上表的 κ 与 3.2 节估计方法不同，数值不同，不能混用。

端到端模型的一般修改换用其他指标（37 次比较，两种估计的范围，n = 3；置信区间没找到）：夏普比率 κ 为 0 至 0.08，复现斜率 0.09；最大回撤 κ 为 0.29 至 0.50，复现斜率没找到。

## 4. 代码

以下代码逐字摘自原文件，省略与这两个量无关的部分；每段标明文件名。注释中的节号、表号为旧编号，以第 3 节的出处为准。

### 随机数种子与自助法次数

| 计算 | 随机数种子 | 次数 |
|---|---|---|
| 五个公开模型之间的 κ 与斜率 | 无（枚举 1,140 种取法） | 无自助法 |
| 端到端模型的收益与 IC 斜率区间 | 无（HC3） | 无自助法 |
| LightGBM、MLP 的收益斜率区间，合并斜率 | 20261021 | 5,000；三组依次共用一个生成器，顺序为端到端模型、LightGBM、MLP |
| 随机抽取决策种子 | 接上一行的生成器 | 2,000 |
| LightGBM、MLP 的 IC 斜率区间 | 0 | 5,000；两个模型各自运行，先算收益，再算 IC |
| 沪深300检验的斜率区间 | 1 | 5,000 |
| IC 斜率与收益斜率之差（端到端模型） | 20261020 | 5,000 |
| 第 5.5 节分时期的斜率区间 | 20261013 | 10,000 |

自助法都是按比较有放回抽样，取 2.5 与 97.5 百分位。

### 4.1 五个公开模型之间的信度与复现斜率

文件：`code/p7_public_models.py`

```python
import itertools as it
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["lgb", "mlp", "alstm", "gru", "lstm"]
NAMES = dict(lgb="LightGBM", mlp="MLP", alstm="ALSTM", gru="GRU", lstm="LSTM")
PAIRS = list(it.combinations(range(5), 2))
CHOICES = list(it.combinations(range(20), 3))
Z = norm.ppf(0.9)

raw = pd.concat([pd.read_csv(ROOT / "external" / f) for f in ("seeds_lgb_mlp.csv", "seeds_gru_lstm_alstm.csv")])


def matrix(values):
    return raw.assign(z=values).pivot(index="seed", columns="model", values="z")[MODELS].to_numpy() * 100


def period(years):
    days = sum(raw[f"{y}_n_days"] for y in years)
    return matrix(sum(raw[f"{y}_ann_excess_w_cost"] * raw[f"{y}_n_days"] for y in years) / days)


def components(a):
    """Seed variance of one model and variance of the models' true mean returns."""
    s2 = a.var(0, ddof=1).mean()
    return s2, max(a.mean(0).var(ddof=1) - s2 / len(a), 0.0)


def reliability(a, n=3):
    s2, t2 = components(a)
    return t2 / (t2 + s2 / n)


V = matrix(raw.ann_excess_w_cost)
D = np.array([V[list(c)].mean(0) for c in CHOICES])
E = (V.sum(0) - 3 * D) / 17

# [省略]
pred, real, lead, kept = [], [], [], []
for a, b in PAIRS:
    g = V[:, a].mean() - V[:, b].mean()
    one = np.mean(np.sign(V[:, a][:, None] - V[:, b][None]) != np.sign(g))
    d, e = D[:, a] - D[:, b], E[:, a] - E[:, b]
    A, B = V[:10], V[10:]
    h = A[:, a].mean() - A[:, b].mean()
    pred.append(norm.cdf(-abs(h) / np.sqrt(A[:, a].var(ddof=1) + A[:, b].var(ddof=1))))
    real.append(np.mean(np.sign(B[:, a][:, None] - B[:, b][None]) != np.sign(h)))
    lead.append(abs(d).mean())
    kept.append((np.sign(d) * e).mean())

# [省略]
slope = np.array([np.cov(x, y)[0, 1] / x.var(ddof=1) for x, y in zip(D, E)])
print("\n## Replication over the 1,140 choices of three seeds")
print(f"return difference on three seeds {np.mean(lead):.2f}, on the other 17 {np.mean(kept):.2f}, share replicated {np.mean(kept)/np.mean(lead):.2f}")
print(f"replication slope: mean {slope.mean():.2f}, range {slope.min():.2f} to {slope.max():.2f}, seeds 0-2 {slope[0]:.2f}")
print(f"LightGBM ranked first on three seeds: {100*np.mean(D.argmax(1) == 0):.1f}%")

s2, t2 = components(V)
print("\n## Reliability")
print(f"seed variance of one model {s2:.2f}, variance of true mean returns {t2:.2f}, tau/sigma {(t2/s2)**.5:.2f}, kappa on three seeds {reliability(V):.2f}")
print("leaving out one model:", ", ".join(f"{NAMES[m]} {reliability(np.delete(V, j, 1)):.2f}" for j, m in enumerate(MODELS)))

print("\n## By backtest period: average s.d., tau/sigma, kappa on three seeds, seeds for kappa 0.8")
early, late = period([2017, 2018]), period([2019, 2020])
for name, X in (("full period", V), ("2017-2018", early), ("2019-2020", late)):
    a, b = components(X)
    print(f"{name}: {a**.5:.2f} {(b/a)**.5:.2f} {reliability(X):.2f} {int(np.ceil(4*a/b))}")
x, y = early - early.mean(0), late - late.mean(0)
best = early.argmax(0)
print(f"same model and seed, correlation between the two periods after removing model means: {np.corrcoef(x.ravel(), y.ravel())[0, 1]:.2f}")
print(f"best seed of 2017-2018 relative to the model's mean: {np.mean([x[j, k] for k, j in enumerate(best)]):.2f} in that period, {np.mean([y[j, k] for k, j in enumerate(best)]):.2f} afterwards")
```

### 4.2 同一模型修改的信度

文件：`code/p7_seed_budget.py`

```python
def e2e(metric):
    df = pd.read_csv(os.path.join(D, "p7_seed_level_native.csv"), dtype={"seed": str})
    df = df[df.n_windows == 84].copy()
    df.loc[df.config == "E24a_bull_p1_extra", "config"] = "E24a_bull_p1"
    if metric == "ic":
        ic = pd.read_csv(os.path.join(D, "p7_pool_ic_seed.csv"), dtype={"seed": str})
        df = df.merge(ic[["config", "seed", "pool_ic"]], on=["config", "seed"], how="left")
        col, sc = "pool_ic", 1.0
    else:
        col, sc = "ann", 100.0
    flags = pd.read_csv(os.path.join(D, "selection_flags_ch2_v3.csv"))
    out = []
    for _, f in flags.iterrows():
        X = df[df.config == f.config].set_index("seed"); C = df[df.config == f.comparator].set_index("seed")
        common = [s for s in X.sort_values("finished").index if s in C.index]
        if len(common) < 5:
            continue
        x = ((X.loc[common, col] - C.loc[common, col]).astype(float) * sc).to_numpy()
        if np.isnan(x).any():
            continue
        out.append(dict(name=f.config, inc=f.comparator, arch=f.config in AB, dec=x[:3], oth=x[3:], all=x))
    return out


def screens(path_screens, path_seeds, metric):
    g = pd.read_csv(path_screens); s = pd.read_csv(path_seeds)
    P = s.pivot_table(index="name", columns="seed", values=metric)
    out = []
    for _, r in g.iterrows():
        x = (P.loc[r["name"]] - P.loc[r["baseline"]]).to_numpy(dtype=float)
        if np.allclose(x, 0):
            continue
        dec = x[0:3] if r["round"] == 1 else x[12:15]
        oth = x[3:12]
        out.append(dict(name=r["name"], arch=False, dec=dec, oth=oth, all=np.concatenate([dec, oth])))
    return out


def ratio(S):
    s2 = float(np.mean([p["all"].var(ddof=1) for p in S]))
    d = np.array([p["dec"].mean() for p in S]); e = np.array([p["oth"].mean() for p in S])
    ve = float(np.mean([p["all"].var(ddof=1) / len(p["oth"]) for p in S]))
    t_dec = max(d.var(ddof=1) - s2 / 3, 0.0); t_oth = max(e.var(ddof=1) - ve, 0.0)
    return s2, t_dec, t_oth


def seeds(s2, t2, k):
    return math.inf if t2 <= 0 else s2 / t2 * k / (1 - k)
```

### 4.3 组内方差分析

文件：`code/p7_within_incumbent_anova.py`

```python
def blocks():
    """Candidate-by-seed matrices of return differences over the incumbent (percentage points), one per incumbent."""
    df = pd.read_csv(B.D + "/p7_seed_level_native.csv", dtype={"seed": str})
    df = df[df.n_windows == 84].copy()
    df.loc[df.config == "E24a_bull_p1_extra", "config"] = "E24a_bull_p1"
    R = df.pivot_table(index="config", columns="seed", values="ann") * 100
    flags = pd.read_csv(B.D + "/selection_flags_ch2_v3.csv")
    out = {}
    for g, f in flags[~flags.config.isin(B.AB)].groupby("comparator", sort=True):
        P = (R.loc[f.config] - R.loc[g]).dropna(axis=1)
        if len(P) > 1:
            out[g] = P
    return out


def parts(P):
    y = P.to_numpy()
    J, n = y.shape
    r = y - y.mean(1, keepdims=True) - y.mean(0, keepdims=True) + y.mean()
    return y.mean(1).var(ddof=1) * (J - 1), (r ** 2).sum() / ((J - 1) * (n - 1)), J, n


def estimate(bl, level=0.95):
    L = [parts(P) for P in bl.values()]
    df = sum(J - 1 for _, _, J, _ in L)
    t2 = sum(ss - (J - 1) * s2 / n for ss, s2, J, n in L) / df
    q = lambda t: sum(ss / (t + s2 / n) for ss, s2, _, n in L)

    def bound(p):
        c = chi2.ppf(p, df)
        return 0.0 if q(0.0) <= c else brentq(lambda t: q(t) - c, 0.0, 1e3)
    a = (1 - level) / 2
    return t2, bound(1 - a), bound(a), df, sum(J for _, _, J, _ in L)
```

### 4.4 端到端模型的斜率与 HC3 区间

文件：`code/p7_exchangeability.py`

```python
def fit_hc3(g, k, fixed_effects=False):
    """HC3 for the full OLS design; this does not address shared-seed dependence."""
    from scipy import stats

    x, y = g[f"d_{k}"].to_numpy(), g[f"e_{k}"].to_numpy()
    n = len(g)
    Z = pd.get_dummies(g.comparator, dtype=float).to_numpy() if fixed_effects else np.ones((n, 1))
    X = np.column_stack([Z, x])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    res = y - X @ b
    inverse = np.linalg.inv(X.T @ X)
    h = np.einsum("ij,jk,ik->i", X, inverse, X)
    rank = np.linalg.matrix_rank(X)
    degrees = n - rank
    V = inverse @ (X.T @ np.diag((res / (1 - h)) ** 2) @ X) @ inverse
    se = math.sqrt(V[-1, -1])
    tc = stats.t.ppf(0.975, degrees)
    cook = res ** 2 / (rank * (res @ res) / degrees) * h / (1 - h) ** 2
    return dict(slope=float(b[-1]), se=se, lower=float(b[-1] - tc * se), upper=float(b[-1] + tc * se),
                leverage=h, cook=cook, df=int(degrees))
```

### 4.5 收益斜率的自助法区间、合并斜率与随机抽取决策种子

文件：`code/p7_pooled_retention.py`

```python
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
rng = np.random.default_rng(20261021)
B = 5000
AB = ["ABL1_onelevel", "ABL2_noalloc"]

# ---------- internal archive ----------
t = pd.read_csv(ROOT / "data" / "p7_table_ch2_v3.csv", encoding="utf-8-sig")
t = t[~t.config.isin(AB)]
t = t[t.groupby("comparator").config.transform("size") > 1].reset_index(drop=True)


def fe_slope(d, e, g):
    d = pd.Series(d); e = pd.Series(e); g = pd.Series(g)
    dd = d - d.groupby(g).transform("mean"); ee = e - e.groupby(g).transform("mean")
    return float((dd * ee).sum() / (dd ** 2).sum())


def boot(x, y, g=None):
    n = len(x); out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if g is None:
            if np.ptp(x[i]) > 0:
                out.append(np.polyfit(x[i], y[i], 1)[0])
        else:
            gi = g[i]
            if pd.Series(gi).value_counts().max() > 1:
                out.append(fe_slope(x[i], y[i], gi))
    return np.asarray(out)


xi, yi, gi = t.dev_ann.values, t.exp_ann.values, t.comparator.values
s_int = fe_slope(xi, yi, gi); b_int = boot(xi, yi, gi)

# ---------- public screens ----------
def screen(path):
    g = pd.read_csv(path)
    d = np.where(g["round"] == 1, g["dA_ann"], g["dB_ann"]).astype(float)
    return d, g["e_ann"].values.astype(float)


xl, yl = screen(ROOT / "external" / "screening" / "p7_screen_screens.csv")
xm, ym = screen(ROOT / "external" / "mlp_archive" / "source_edc2964" / "results" / "external" / "p7_screen_mlp_screens.csv")
s_l = float(np.polyfit(xl, yl, 1)[0]); b_l = boot(xl, yl)
s_m = float(np.polyfit(xm, ym, 1)[0]); b_m = boot(xm, ym)

print("1. Retention slope of small-seed return gains (ordinary changes), row-bootstrap 95% intervals")
rows = []
for lab, s, b, n in (("internal archive, within incumbent", s_int, b_int, len(t)),
                     ("public LightGBM screen", s_l, b_l, len(xl)), ("public MLP screen", s_m, b_m, len(xm))):
    lo, hi = np.percentile(b, [2.5, 97.5]); se = b.std(ddof=1); rows.append((s, se))
    print(f"{lab}: n={n}, slope {s:.2f} ({lo:.2f} to {hi:.2f}), bootstrap s.e. {se:.2f}, share of draws >= 0.5: {np.mean(b >= 0.5):.3f}")
w = np.array([1 / se ** 2 for _, se in rows]); est = np.array([s for s, _ in rows])
pool = float((w * est).sum() / w.sum()); pse = float(1 / np.sqrt(w.sum()))
print(f"inverse-variance pooled slope {pool:.2f} ({pool - 1.96 * pse:.2f} to {pool + 1.96 * pse:.2f})")
m = min(len(b_int), len(b_l), len(b_m))
wb = (b_int[:m] / rows[0][1] ** 2 + b_l[:m] / rows[1][1] ** 2 + b_m[:m] / rows[2][1] ** 2) / w.sum()
print(f"stacked bootstrap of the pooled slope: 95% interval {np.percentile(wb, 2.5):.2f} to {np.percentile(wb, 97.5):.2f}, share >= 0.5: {np.mean(wb >= 0.5):.3f}")

# ---------- seed-split robustness ----------
s = pd.read_csv(ROOT / "data" / "p7_seed_level_native.csv", encoding="utf-8-sig")
s = s[s.n_windows == 84].copy()
s.loc[s.config == "E24a_bull_p1_extra", "config"] = "E24a_bull_p1"
ann = s.groupby(["config", "seed"]).ann.mean() * 100
pairs = []
for _, r in t.iterrows():
    a, c = ann.loc[r.config], ann.loc[r.comparator]
    common = sorted(set(a.index) & set(c.index))
    diff = {sd: a[sd] - c[sd] for sd in common}
    pairs.append((r.comparator, diff))
chk = [np.mean(list(d.values())) for _, d in pairs]
full = (t.dev_ann * t.n_dev + t.exp_ann * t.n_exp) / (t.n_dev + t.n_exp)
assert np.allclose(chk, full.values, atol=1e-6), "paired seed differences do not reproduce the table"


def draw(aligned):
    d, e, g = [], [], []
    trip = {}
    if aligned:
        for comp in t.comparator.unique():
            seeds = set.intersection(*[set(df) for cc, df in pairs if cc == comp])
            trip[comp] = set(rng.choice(sorted(seeds), 3, replace=False))
    for comp, df in pairs:
        dev = trip[comp] if aligned else set(rng.choice(sorted(df), 3, replace=False))
        d.append(np.mean([df[k] for k in dev])); e.append(np.mean([df[k] for k in df if k not in dev])); g.append(comp)
    return fe_slope(np.array(d), np.array(e), np.array(g))


print("\n2. Within-incumbent retention slope of ordinary changes under random choice of the three development seeds")
print(f"archive order (main text): {s_int:.2f}")
for lab, al in (("independent triplet per comparison", False), ("one common triplet per incumbent", True)):
    v = np.array([draw(al) for _ in range(2000)])
    print(f"{lab}: median {np.median(v):.2f}, 5th-95th percentile {np.percentile(v, 5):.2f} to {np.percentile(v, 95):.2f}, share >= 0.5: {np.mean(v >= 0.5):.3f}")
```

### 4.6 LightGBM、MLP 修改的 IC 斜率区间（MLP 所用文件中这两个函数相同）

文件：`external/screening/p7_screen_analyze.py`

```python
rng = np.random.default_rng(0)


def slope(x, y):
    return float(np.polyfit(x, y, 1)[0])


def boot(x, y, B=5000):
    x, y = np.asarray(x), np.asarray(y); n = len(x); out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        if np.ptp(x[i]) > 0:
            out.append(np.polyfit(x[i], y[i], 1)[0])
    return np.percentile(out, 2.5), np.percentile(out, 97.5)
```

### 4.7 沪深300检验的斜率

文件：`code/p7_prospective_round.py`

```python
c = p.drop(index="E81")
b = np.polyfit(c.dA, c.dR, 1)[0]
rng = np.random.default_rng(1); bs = []
for _ in range(5000):
    j = rng.integers(0, 8, 8)
    if np.ptp(c.dA.values[j]) > 0:
        bs.append(np.polyfit(c.dA.values[j], c.dR.values[j], 1)[0])
print(f"P2 slope bootstrap 95% {np.percentile(bs, 2.5):.2f} to {np.percentile(bs, 97.5):.2f}")
```

### 4.8 IC 斜率与收益斜率之差

文件：`code/p7_endpoint_crossmarket.py`

```python
def fe(df, k):
    df = df[df.groupby("comparator")[f"d_{k}"].transform("size") > 1]
    g = df.groupby("comparator")
    x = df[f"d_{k}"] - g[f"d_{k}"].transform("mean"); y = df[f"e_{k}"] - g[f"e_{k}"].transform("mean")
    return float((x * y).sum() / (x * x).sum())


rng_fe = np.random.default_rng(20261020)
for sub, lab in ((T, "all"), (T[~ab], "excl. ablations")):
    sub = sub.reset_index(drop=True); diffs = []
    for _ in range(5000):
        b = sub.iloc[rng_fe.integers(0, len(sub), len(sub))]
        v = fe(b, "pool_ic") - fe(b, "ann")
        if np.isfinite(v):
            diffs.append(v)
    diffs = np.array(diffs)
    print(f"pool_ic minus ann, within baseline, {lab}: {fe(sub, 'pool_ic') - fe(sub, 'ann'):+.2f} "
          f"({np.percentile(diffs, 2.5):+.2f} to {np.percentile(diffs, 97.5):+.2f}); share <= 0 {(diffs <= 0).mean():.3f}")
```

### 4.9 第 5.5 节的分时期斜率

文件：`external/screening/p7_screen_period.py`

```python
rng = np.random.default_rng(20261013)
DEVSEG, OOSSEG = [2017, 2018], [2019, 2020]
DEV, FRESH, EXP = [0, 1, 2], [12, 13, 14], list(range(3, 12))


def seg(metric, years):
    g = Y[Y.year.isin(years)].copy()
    g["w"] = g[metric] * g.n_days
    t = g.groupby(["name", "seed"])[["w", "n_days"]].sum()
    return (t.w / t.n_days).unstack("name")


def slope(x, y):
    return float(np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)[0])


def boot(x, y, B=10000):
    x, y = np.asarray(x, float), np.asarray(y, float); out = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0:
            out.append(np.polyfit(x[i], y[i], 1)[0])
    return np.percentile(out, [2.5, 97.5])


print(f"{PFX}: {Y.name.nunique()} configurations, {Y.seed.nunique()} seeds, years {sorted(Y.year.unique())}")
print("Period boundary: late years already contributed to full-test adoption metrics; conditional calendar slicing is not a never-used time holdout.")
for metric, lab in (("ann", "annualized excess after costs (pp)"), ("IC", "IC")):
    A, O = seg(metric, DEVSEG), seg(metric, OOSSEG)
    rows = []
    for _, r in S.iterrows():
        dA, dO = A[r["name"]] - A[r["baseline"]], O[r["name"]] - O[r["baseline"]]
        clean = DEV if r["round"] == 1 else FRESH
        null = bool(np.allclose(dA, 0, atol=1e-12) and np.allclose(dO, 0, atol=1e-12))
        rows.append(dict(name=r["name"], round=r["round"], null=null, d=dA.loc[clean].mean(), e_seed=dA.loc[EXP].mean(),
                         e_time=dO.loc[clean].mean(), e_both=dO.loc[EXP].mean()))
    T = pd.DataFrame(rows)
    print(f"\n## {lab}")
    for tag, g in (("non-null", T[~T.null]), ("all (with null screens)", T)):
        print(f"{tag}: {len(g)} screens; var(d) {g.d.var(ddof=1):.4g}")
        for k, desc in (("e_seed", "new seeds, same period"), ("e_time", "same seeds, new period"), ("e_both", "new seeds, new period")):
            lo, hi = boot(g.d, g[k])
            print(f"   slope of {k:6s} ({desc}): {slope(g.d, g[k]):.2f} (95% bootstrap {lo:.2f} to {hi:.2f}); corr {np.corrcoef(g.d, g[k])[0, 1]:+.2f}")
    if metric == "IC":
        g = T[~T.null]
        diffs = []
        x, a, b = g.d.to_numpy(), g.e_seed.to_numpy(), g.e_both.to_numpy()
        for _ in range(10000):
            i = rng.integers(0, len(x), len(x))
            if np.ptp(x[i]) > 0:
                diffs.append(np.polyfit(x[i], a[i], 1)[0] - np.polyfit(x[i], b[i], 1)[0])
        print(f"   A1 slope(e_seed) - slope(e_both), non-null: {slope(x, a) - slope(x, b):+.2f} "
              f"(95% bootstrap {np.percentile(diffs, 2.5):+.2f} to {np.percentile(diffs, 97.5):+.2f})")
    # segment-level shift of the base configuration, for context
    base = S.baseline.iloc[0]
    print(f"   base configuration, mean over 15 seeds: development segment {A[base].mean():.4g}, late segment {O[base].mean():.4g}")
    if metric == "IC":
        # added 2026-10-13: differences relative to the strength of the signal in each segment (base IC, mean over seeds)
        r = A[base].mean() / O[base].mean()
        g = T[~T.null]
        print(f"   relative to the signal in each segment (out-of-sample differences scaled by {r:.3f}), non-null:")
        for k in ("e_seed", "e_time", "e_both"):
            y = g[k] * (r if k != "e_seed" else 1.0)
            lo, hi = boot(g.d, y)
            print(f"      slope of {k:6s}: {slope(g.d, y):.2f} (95% bootstrap {lo:.2f} to {hi:.2f})")
```

### 4.10 五个公开模型的 F 分布置信区间（对应 3.4 节，尚未写入稿件）

```python
from scipy.stats import f as F
k3=lambda r:3*r/(3*r+1)
def oneway(a):
    n,m=a.shape; msb=n*a.mean(0).var(ddof=1); msw=a.var(0,ddof=1).mean(); q=msb/msw; d1,d2=m-1,m*(n-1)
    r=lambda c:max((q/c-1)/n,0)
    return q,d1,d2,r(1),r(F.ppf(.975,d1,d2)),r(F.ppf(.025,d1,d2)),n
```

返回值中第四至六项为 τ²/σ² 的点估计、95% 置信下限与上限；用 `k3` 换算为三个种子的 κ。输入为 20×5 矩阵 V。

## 5. 稿中依赖这些数字的结论（转述）

| 位置 | 结论 | 所依赖的数字 |
|---|---|---|
| 摘要 | 五个公开模型彼此差别较大，三个种子上测得的差距大体能保留 | κ 0.89，斜率 0.92 |
| 摘要 | 端到端模型的一般修改差别很小，三个种子上的领先换种子后几乎消失；测得差距的一半变异来自真实差别，要 41 至 55 个种子 | 斜率 0.08，τ/σ 0.14 至 0.16 |
| 摘要、亮点第 5 条、第 6.3 节 | 按判断规则采纳，模拟中采纳了并不更好的设定的比例由四成以上降到约 5% | 规则由 τ²、σ² 的估计设定 |
| 亮点第 2 条 | 真实差别相对种子波动较大时，优势才能保留 | κ 与斜率的对应关系 |
| 亮点第 3 条 | 不同类型的模型相比，几个种子往往就够；同一模型的修改可能要几十个 | 所需种子数 1 对 41 至 55 |
| 第 1 节 | 估计一般修改需要 41 至 55 个种子；规则用于五个公开模型时，三个种子上达到门槛的比较有 96% 换种子后方向不变，未达到的为 63% | τ/σ，κ |
| 第 5.1 节 | 不同模型之间的差距大体能复现，一般修改则平均几乎消失 | 斜率 0.92 对 0.08，合并 0.09 |
| 第 5.2 节 | 两类比较的复现程度落在同一条 κ 曲线附近；最大的偏离是 MLP 修改的 IC | 表 3 的 κ 与斜率 |
| 第 5.2 节 | 回测期缩短后种子波动变大，2017—2018 年的 κ 降低，需要的种子增多 | κ 0.70，6 个 |
| 第 5.2 节 | 一般修改改用 IC 衡量时更容易复现，但不能代替收益上的结论 | 斜率 0.71 对 0.08 |
| 第 5.3 节 | 沪深300检验的斜率点估计符合事先写定的标准（不超过 0.5） | 斜率 0.19 |
| 第 5.5 节 | 只换种子时能复现的作用，换到后一时期明显减弱 | 斜率 0.64 对 0.21 |
| 第 6.1 节 | 所需种子数随比较类型而变，应由同类比较估计 | 1 个对 41 至 55 个，另一估计约 20 个 |
| 第 6.2 节 | 三个种子时，公开模型之间领先约 2.5 个百分点即可判断更好，一般修改要 9.4 至 10.9 个百分点 | κ 0.89 对 0.05 至 0.07 |
| 第 7.1 节 | 五个种子比较差别大的模型可能已够，判断一般修改远远不够 | κ 0.93 对 0.08 至 0.11 |
| 第 7.2 节 | 投资者应按 κ 下调测得的优势；一般修改领先 1.34 个百分点，确实更好的概率只有 56% 至 57% | κ 0.05 至 0.07 |
| 第 7.3 节 | 模型之间的结果只来自一个市场的一段回测期，复现程度怎样随市场变化有待研究 | κ 0.89，斜率 0.92 |
| 第 8 节 | 种子数应随比较对象而定：差别大的模型几个就够，一般修改要几十个；公开模型领先 4.64 个百分点时，确实更好的概率约 99% | 上述各数 |

换股票池后最先受影响的是亮点第 3 条，第 5.1、5.2、6.2、7.1、7.3、8 节中关于五个公开模型的说法。
