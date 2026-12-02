"""
Passive properties and recording conditions across the rheo+40 excitability regimes.

Inputs: output/ephys/passive_properties.csv (alps.ephys.passive) and the rheo+40 regimes,
UMAP coordinates and types of the regimes in use (published by default, see alps.paths.REGIMES).

Outputs (output/analysis/passive/):
  passive_by_regime.csv      median (IQR) of each property per regime
  passive_tests.csv          Kruskal-Wallis across regimes, overall and inside Sst, Pvalb, Vip,
                             with epsilon^2 = H / (n - 1) (share of rank variance explained)
  passive_pairs.csv          regular vs transient and regular vs strongly transient inside Sst and Vip
                             (Mann-Whitney, medians), the contrasts behind the "firing failure vs
                             recording quality" question
  passive_umap_rheo40.png    the rheo+40 map coloured by each property
  passive_box_rheo40.png     distributions per regime, all neurons and per type

    python -m alps.analysis.passive_regimes
"""
from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm, Normalize  # noqa: E402
from scipy.stats import kruskal, mannwhitneyu  # noqa: E402
from statsmodels.stats.multitest import multipletests  # noqa: E402

from ..paths import EPHYS_DIR  # noqa: E402
from .common import CLU, OUT_ROOT  # noqa: E402

OUT = OUT_ROOT / "passive"
NAMES = {0: "regular", 1: "fast-spiking", 2: "transient", 3: "strongly transient", 4: "late-spiking"}
ORDER = [1, 0, 2, 3, 4]
PROPS = {"v_rest_mV": ("resting potential (mV)", False), "r_in_MOhm": ("input resistance (MΩ)", True),
         "tau_ms": ("membrane time constant (ms)", True), "sag": ("sag ratio", False),
         "bridge_balance_MOhm": ("bridge balance / access (MΩ)", False),
         "bias_current_pA": ("bias current (pA)", False)}
# The lab-notebook "Bath Temperature" channel reads ~0 (+/- 0.2) instead of the 34 degC of the protocol:
# it was not logging temperature, so it is not analysed.
TYPES = ("Sst", "Pvalb", "Vip")


def load() -> pd.DataFrame:
    p = pd.read_csv(EPHYS_DIR / "passive_properties.csv").set_index("specimen_id")
    a = pd.read_csv(CLU / "ls_rheo40" / "assignments.csv").set_index("specimen_id")[["umap1", "umap2", "subclass", "era"]]
    lab = pd.read_csv(CLU / "ls_rheo40" / "leiden_k_assignments.csv").set_index("specimen_id")["leiden_k5"]
    d = a.join(lab.rename("regime"), how="inner").join(p, how="left")
    d.loc[d.tau_ms <= 0, "tau_ms"] = np.nan
    d.loc[d.r_in_MOhm <= 0, "r_in_MOhm"] = np.nan
    return d


def kw(d: pd.DataFrame, col: str) -> dict:
    g = [x[col].dropna().values for _, x in d.groupby("regime") if x[col].notna().sum() >= 10]
    n = sum(len(x) for x in g)
    if len(g) < 2:
        return dict(n=n, H=np.nan, p=np.nan, epsilon2=np.nan)
    H, pv = kruskal(*g)
    return dict(n=n, H=H, p=pv, epsilon2=H / (n - 1))


def main() -> None:
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    d = load()
    props = [c for c in PROPS if c in d and d[c].notna().sum() > 50]
    print("neurons", len(d), {c: int(d[c].notna().sum()) for c in props})

    # medians per regime
    rows = []
    for c in props:
        for r in ORDER:
            x = d.loc[d.regime == r, c].dropna()
            rows.append(dict(property=c, regime=NAMES[r], n=len(x), median=x.median(), q25=x.quantile(.25), q75=x.quantile(.75)))
    pd.DataFrame(rows).to_csv(OUT / "passive_by_regime.csv", index=False)

    # Kruskal-Wallis overall and within type
    tests = []
    for c in props:
        tests.append(dict(property=c, group="all", **kw(d, c)))
        for t in TYPES:
            tests.append(dict(property=c, group=t, **kw(d[d.subclass == t], c)))
    T = pd.DataFrame(tests)
    T["q"] = multipletests(T.p.fillna(1), method="fdr_bh")[1]
    T.to_csv(OUT / "passive_tests.csv", index=False)
    print(T.round(4).to_string(index=False))

    # regular vs (strongly) transient inside Sst and Vip
    pairs = []
    for t in ("Sst", "Vip"):
        for b in (2, 3):
            for c in props:
                x = d[(d.subclass == t) & (d.regime == 0)][c].dropna()
                y = d[(d.subclass == t) & (d.regime == b)][c].dropna()
                if min(len(x), len(y)) < 10:
                    continue
                pairs.append(dict(type=t, contrast=f"regular vs {NAMES[b]}", property=c, n_a=len(x), n_b=len(y),
                                  median_a=x.median(), median_b=y.median(), p=mannwhitneyu(x, y).pvalue))
    P = pd.DataFrame(pairs)
    P["q"] = multipletests(P.p, method="fdr_bh")[1]
    P.to_csv(OUT / "passive_pairs.csv", index=False)
    print(P.round(4).to_string(index=False))

    # map coloured by each property
    n = len(props) + 1
    fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(4.2 * ((n + 1) // 2), 8.2))
    axes = axes.ravel()
    ax = axes[0]
    for r in ORDER:
        m = d.regime == r
        ax.scatter(d.umap1[m], d.umap2[m], s=2, color=plt.cm.tab10.colors[r], rasterized=True)
        ax.text(d.umap1[m].median(), d.umap2[m].median(), NAMES[r], fontsize=8, weight="bold", ha="center",
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
    ax.set_title("rheo+40 excitability regimes", fontsize=10)
    for ax, c in zip(axes[1:], props):
        m = d[c].notna()
        lo, hi = np.nanpercentile(d[c], [2, 98])
        norm = LogNorm(max(lo, 1e-3), hi) if PROPS[c][1] else Normalize(lo, hi)
        ax.scatter(d.umap1[~m], d.umap2[~m], s=2, color="#dddddd", rasterized=True)
        sc = ax.scatter(d.umap1[m], d.umap2[m], c=d.loc[m, c], s=2, cmap="viridis", norm=norm, rasterized=True)
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        ax.set_title(PROPS[c][0], fontsize=10)
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "passive_umap_rheo40.png", dpi=130)
    plt.close(fig)

    # distributions per regime: all neurons and per type
    groups = [("all", d)] + [(t, d[d.subclass == t]) for t in TYPES]
    fig, axes = plt.subplots(len(props), len(groups), figsize=(3.6 * len(groups), 2.3 * len(props)), squeeze=False)
    for i, c in enumerate(props):
        for j, (gname, g) in enumerate(groups):
            ax = axes[i, j]
            data, labels = [], []
            for r in ORDER:
                x = g.loc[g.regime == r, c].dropna()
                if len(x) >= 10:
                    data.append(x.values), labels.append(f"{NAMES[r].replace('strongly ', 'str. ')}\n({len(x)})")
            if data:
                ax.boxplot(data, labels=labels, showfliers=False, widths=0.6)
                if PROPS[c][1]:
                    ax.set_yscale("log")
            row = T[(T.property == c) & (T.group == gname)]
            eps = row.epsilon2.iloc[0] if len(row) else np.nan
            ax.set_title(f"{gname}: ε² = {eps:.2f}", fontsize=8.5)
            ax.tick_params(axis="x", labelsize=6.5)
            if j == 0:
                ax.set_ylabel(PROPS[c][0], fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "passive_box_rheo40.png", dpi=120)
    plt.close(fig)
    print("->", OUT)


if __name__ == "__main__":
    main()
