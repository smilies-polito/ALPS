"""
Stage 09: the figures and Table 2 of the paper, written to figures/paper/.

  fig1_feature_anatomy     the dynamic features on one Sst neuron (Methods)
  fig2_regime_gallery      the five rheo+40 regimes, most central neuron of each
  fig3_same_type_pair      two Sst neurons with the same standard features, different dynamics
  fig4_umap_regimes_types  the map of the dynamic features, by regime and by type
  fig5_type_by_regime      one type, several regimes (Sst, Pvalb, Vip)
  fig6_de_within_type      differential expression between regimes inside a type
  fig7_channel_genes       ion-channel (and other) genes across regimes and types
  fig8_cross_type          the same contrast between regimes measured in two types
  table2_type_by_regime    share of each type in each rheo+40 regime (%)

    python -m alps.figures.paper            # all
    python -m alps.figures.paper fig7 fig8  # some
"""
from __future__ import annotations

import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

from ..ephys.build_tables import lowpass  # noqa: E402
from ..ephys.features.phaseplane import RAPIDITY_DVDT, derivatives, per_spike_table  # noqa: E402
from ..ephys.features.poincare import poincare_lag  # noqa: E402
from ..ephys.prep import LS_WINDOWS, prepare_ls  # noqa: E402
from ..paths import ANALYSIS_DIR, CLUSTERS_DIR, DYN_DIR, FIG_DIR, PAPER_FIG_DIR, TAG, ensure  # noqa: E402
from ..rna.ephys_de import load  # noqa: E402
from ..rna.within_type_de import OUT as DE_DIR  # noqa: E402

DYN = DYN_DIR / TAG
CLU = CLUSTERS_DIR
CLASSES = ("Pvalb", "Sst", "Vip", "Lamp5", "Sncg")
SUBCOL = {"Sst": "#e08a1e", "Pvalb": "#c0392b", "Vip": "#7d5ba6", "Lamp5": "#2e8b57", "Sncg": "#d4699a",
          "Serpinf1": "#8c6d4f", "NA": "#bdbdbd", "Meis2": "#bdbdbd", "L2/3": "#bdbdbd"}
WINCOL = {"pre": "#d9d9d9", "onset": "#fdd0a2", "early": "#c6dbef", "late": "#c7e9c0", "post": "#e5e5e5",
          "approach": "#dadaeb", "recruitment": "#fdd0a2"}
ANATOMY_NEURON = 834690397          # the Sst neuron of Figure 1
SIGNALS = ("ls_rheo", "ls_rheo40", "ramp", "joint")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 10, "axes.titleweight": "bold", "figure.dpi": 100,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})

sel: pd.DataFrame = pd.DataFrame()      # filled by load_inputs()
allmeta: pd.DataFrame = pd.DataFrame()


def load_inputs() -> None:
    global sel, allmeta
    sel = pd.read_csv(DYN / "selection.csv").set_index("specimen_id")
    allmeta = pd.concat([pd.read_csv(CLU / s / "assignments.csv") for s in SIGNALS]) \
        .drop_duplicates("specimen_id").set_index("specimen_id")


CNAME = {
    "ls_rheo40": {0: "regular", 1: "fast-spiking", 2: "transient", 3: "strongly transient", 4: "late-spiking"},
    "ls_rheo": {0: "immediate single spike", 1: "delayed single spike", 2: "early burst", 3: "delayed repetitive",
                4: "sustained firing", 5: "long latency", 6: "delayed short burst"},
}

ORDER = {"ls_rheo40": [1, 0, 2, 3, 4], "ls_rheo": [0, 1, 2, 6, 3, 4, 5]}

K = {"ls_rheo40": 5, "ls_rheo": 7}

NPZ = {"ls_rheo40": "rheo40_npz_path", "ls_rheo": "rheo_npz_path"}

SIGN = {"ls_rheo40": "LS rheo+40", "ls_rheo": "LS rheobase"}

G07 = {"Sst": [1, 0, 2, 3], "Pvalb": [1, 2, 3], "Vip": [0, 2, 3]}

SHORT = {"ls_rheo40": {0: "regular", 1: "fast", 2: "transient", 3: "str. trans.", 4: "late"},
         "ls_rheo": {0: "imm. 1", 1: "del. 1", 2: "burst", 3: "del. rep.", 4: "sustained", 5: "long lat.",
                     6: "del. burst"}}

CH_PREFIX = ("Kcn", "Scn", "Cacn", "Hcn", "Gabr", "Gri", "Chrn", "Htr", "Pvalb", "Sst")

CHANNELS = [("Kv3", [("Kcnc1", "Kv3.1"), ("Kcnc2", "Kv3.2"), ("Kcnc3", "Kv3.3")]),
            ("Kv1", [("Kcna1", "Kv1.1"), ("Kcna2", "Kv1.2")]),
            ("Kv7", [("Kcnq3", "Kv7.3"), ("Kcnq5", "Kv7.5")]),
            ("KCa", [("Kcnn2", "SK2")]),
            ("Other channels", [("Kcnh7", "Kv11.3"), ("Gabra1", "GABA-A α1")]),
            ("HCN", [("Hcn1", "HCN1"), ("Hcn2", "HCN2")]),
            ("Nav", [("Scn1a", "Nav1.1"), ("Scn2a1", "Nav1.2")]),
            ("Cav", [("Cacna1e", "Cav2.3"), ("Cacna1g", "Cav3.1"), ("Cacna1i", "Cav3.3")]),
            ("Not channels", [("Pvalb", "parvalbumin"), ("Sst", "somatostatin"), ("Eya4", ""), ("Hpse", ""),
                              ("Pde1a", "")])]
# Removed 2026-11-16 (no or redundant within-type differences): Kcna6, Kcnq2, Kcnq4, Kcnn1, Kcnn3, Scn8a, Scn1b, Cacna1d
# within-class contrasts tested per gene: (class, regimes a, regimes b)

CH_TESTS = {"ls_rheo40": [("Sst", [1], [0]), ("Pvalb", [1], [2, 3]), ("Sst", [2], [0]), ("Vip", [0], [3])],
            "ls_rheo": [("Sst", [0], [1]), ("Vip", [0], [1])]}


def shade(ax, p, wins):
    for w in wins:
        if w in p.windows:
            i0, i1 = p.windows[w]
            ax.axvspan(p.t[i0], p.t[i1 - 1], color=WINCOL[w], alpha=0.6, lw=0)


def trace(ax, p, lo, hi, wins=None, lw=0.5, c="k", label_windows=False):
    if p.kind == "ramp":  # never draw past the end of acquisition (padding)
        hi = min(hi, p.meta.get("recorded_after_first_spike_s", hi))
    if wins:
        shade(ax, p, wins)
    m = (p.t >= lo) & (p.t <= hi)
    ax.plot(p.t[m], p.v[m] + p.baseline_mV, lw=lw, c=c)
    if label_windows and wins:
        for w in wins:
            if w in p.windows:
                i0, i1 = p.windows[w]
                ax.text((p.t[i0] + p.t[i1 - 1]) / 2, 1.02, w, transform=ax.get_xaxis_transform(), ha="center",
                        fontsize=7, color="#555")


def save(fig, name, dpi=130):
    fig.savefig(ensure(PAPER_FIG_DIR) / f"{name}.png", dpi=dpi)
    plt.close(fig)


def clusters(s):
    lk = pd.read_csv(CLU / s / "leiden_k_assignments.csv").set_index("specimen_id")[f"leiden_k{K[s]}"]
    return lk.rename("cluster")


def has_npz(sid, col):
    return sid in sel.index and isinstance(sel.loc[sid, col], str)


def phase(ax, p, nmax=10, lw=0.9):
    """Phase plane of spikes 1..nmax in the step, coloured by spike number (dark = first)."""
    d1, _ = derivatives(p.v, p.fs)
    vv = p.v + p.baseline_mV
    if "threshold_t" not in p.spikes:
        ax.text(0.5, 0.5, "no spikes", transform=ax.transAxes, ha="center", fontsize=8, color="#777")
        return 0
    spk = p.spikes[(p.spikes.threshold_t >= 0) & (p.spikes.threshold_t < 1)].head(nmax)
    n = len(spk)
    for k, (_, s) in enumerate(spk.iterrows()):
        b0 = int(s.threshold_index) - int(0.5e-3 * p.fs)
        b1 = int(s.fast_trough_index) if np.isfinite(s.fast_trough_index) else int(s.threshold_index) + int(3e-3 * p.fs)
        ax.plot(vv[b0:b1], d1[b0:b1], lw=lw, c=plt.cm.viridis(k / max(nmax - 1, 1)))
    ax.set_xlabel("V (mV)", fontsize=7.5)
    ax.set_ylabel("dV/dt (V/s)", fontsize=7.5)
    ax.tick_params(labelsize=7)
    return n


def returnmap(ax, p, win="early", lag_ms=2.0, c="#2c7fb8"):
    i0, i1 = p.windows[win]
    x = lowpass(p.v, p.fs, 5000.0)[i0:i1]
    m = int(round(lag_ms * 1e-3 * p.fs))
    ax.plot(x[:-m], x[m:], lw=0.4, c=c, alpha=0.85)
    lim = [x.min() - 2, x.max() + 2]
    ax.plot(lim, lim, c="#999", lw=0.6, ls="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("V(t)  mV re baseline", fontsize=7.5)
    ax.set_ylabel(f"V(t + {lag_ms:g} ms)", fontsize=7.5)
    ax.tick_params(labelsize=7)


def neuron_row(axes, sid, s, title, color="k", win="early"):
    p = prepare_ls(sel.loc[sid, NPZ[s]])
    trace(axes[0], p, -0.1, 1.1, LS_WINDOWS, c=color, lw=0.5)
    axes[0].set_ylabel("mV", fontsize=7.5)
    axes[0].tick_params(labelsize=7)
    axes[0].set_title(title, fontsize=8)
    returnmap(axes[1], p, win=win, c=color)
    n = phase(axes[2], p)
    axes[1].set_title(f"return map, {win} window, lag 2 ms", fontsize=8)
    axes[2].set_title(f"phase plane, spikes 1–{min(n, 10)}", fontsize=8)


def fig_feature_anatomy():
    sid = ANATOMY_NEURON
    p = prepare_ls(sel.loc[sid, "rheo40_npz_path"])
    fs = p.fs
    v_lp = lowpass(p.v, fs, 5000.0)
    d1, d2 = derivatives(p.v, fs)
    fig = plt.figure(figsize=(13, 10.5))
    gs = GridSpec(3, 4, figure=fig, height_ratios=[1.0, 1.15, 1.25], hspace=0.55, wspace=0.35)
    ax = fig.add_subplot(gs[0, :])
    trace(ax, p, -0.1, 1.1, LS_WINDOWS, label_windows=True)
    ax.set_title(f"A  Response to LS rheo+40 ({p.meta['amp_pA']:.0f} pA), Sst neuron {sid}: windows", pad=14)
    ax.set_xlabel("s from step onset")
    ax.set_ylabel("mV")
    # Poincaré, early window
    i0, i1 = p.windows["early"]
    x = v_lp[i0:i1]
    for j, lag in enumerate((0.1, 0.5, 2.0, 10.0)):
        m = int(round(lag * 1e-3 * fs))
        f = poincare_lag(x, m)
        a = fig.add_subplot(gs[1, j])
        a.plot(x[:-m], x[m:], ",", c="#2c7fb8", alpha=0.6)
        lim = [x.min() - 2, x.max() + 2]
        a.plot(lim, lim, c="#999", lw=0.7, ls="--")
        a.set_xlim(lim)
        a.set_ylim(lim)
        a.set_aspect("equal")
        a.set_title(f"{'B  ' if j == 0 else ''}lag {lag:g} ms", fontsize=9)
        a.text(0.03, 0.97, f"r = {f['r']:.3f}\nPI = {f['PI']:.0f} %\nCCM = {f['CCM']:.3f}", transform=a.transAxes,
               va="top", fontsize=7.5, family="monospace", bbox=dict(fc="white", ec="none", alpha=0.8))
        a.set_xlabel("v(t)  mV re baseline", fontsize=7)
        if j == 0:
            a.set_ylabel("v(t + lag)", fontsize=8)
    # phase plane
    a = fig.add_subplot(gs[2, :2])
    spk = p.spikes[(p.spikes.threshold_t >= 0) & (p.spikes.threshold_t < 1)]
    tab = per_spike_table(p.v + p.baseline_mV, d1, d2, spk, fs)
    n = len(spk)
    for k, (_, s) in enumerate(spk.iterrows()):
        b0 = int(s.threshold_index) - int(0.5e-3 * fs)
        b1 = int(s.fast_trough_index) if np.isfinite(s.fast_trough_index) else int(s.threshold_index) + int(3e-3 * fs)
        a.plot(p.v[b0:b1] + p.baseline_mV, d1[b0:b1], lw=0.8, c=plt.cm.viridis(k / max(n - 1, 1)))
    s0 = spk.iloc[0]
    th, pk = int(s0.threshold_index), int(s0.peak_index)
    imax = th + int(np.argmax(d1[th:pk + 1]))
    tr = int(s0.fast_trough_index)
    imin = pk + int(np.argmin(d1[pk:tr + 1]))
    vv = p.v + p.baseline_mV
    a.plot(vv[th], d1[th], "o", c="#c0392b", ms=6)
    a.annotate("threshold", (vv[th], d1[th]), xytext=(0.03, 0.30), textcoords="axes fraction", fontsize=8,
               arrowprops=dict(arrowstyle="->", lw=0.7))
    a.plot(vv[imax], d1[imax], "^", c="#c0392b", ms=7)
    a.annotate("max dV/dt (upstroke)", (vv[imax], d1[imax]), xytext=(10, 5), textcoords="offset points", fontsize=8)
    a.plot(vv[imin], d1[imin], "v", c="#c0392b", ms=7)
    a.annotate("min dV/dt (downstroke)", (vv[imin], d1[imin]), xytext=(12, 8), textcoords="offset points", fontsize=8)
    rise = np.arange(th, pk)
    k20 = rise[np.argmax(d1[rise] >= RAPIDITY_DVDT)]
    slope = tab.rapidity.iloc[0]
    vx = np.array([vv[k20] - 3, vv[k20] + 3])
    a.plot(vx, RAPIDITY_DVDT + slope * (vx - vv[k20]), c="#c0392b", lw=1.5)
    a.annotate(f"onset rapidity = slope at 20 V/s\n({slope:.0f} /ms)", (vv[k20], RAPIDITY_DVDT), xytext=(0.03, 0.62),
               textcoords="axes fraction", fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.7))
    a.set_xlabel("V (mV)")
    a.set_ylabel("dV/dt (V/s)")
    a.set_title(f"C  Phase plane, {n} spikes coloured by spike number (dark = 1st)", fontsize=9)
    # spike train
    a = fig.add_subplot(gs[2, 2:])
    st = spk.threshold_t.values
    edges = np.arange(0, 1.0001, 0.05)
    a.bar(edges[:-1], np.histogram(st, edges)[0] / 0.05, width=0.05, align="edge", color="#c6dbef", ec="white",
          label="PSTH (50 ms bins)")
    if len(st) > 1:
        a.plot(st[1:], 1 / np.diff(st), "o-", c="#08519c", ms=3, lw=1, label="instantaneous rate")
    a.set_xlim(0, 1)
    a.set_xlabel("s from step onset")
    a.set_ylabel("Hz")
    isi = np.diff(st)
    ad = np.mean(np.diff(isi) / (isi[1:] + isi[:-1])) if len(isi) > 1 else np.nan
    a.set_title(f"D  Spike train: latency {st[0] * 1e3:.0f} ms, adaptation index {ad:.2f}", fontsize=9)
    a.legend(fontsize=7, frameon=False)
    save(fig, "fig1_feature_anatomy", dpi=120)


def fig_gallery(s):
    lab = clusters(s)
    P = pd.read_csv(CLU / s / "pc_scores.csv").set_index("specimen_id")
    d = P.join(lab, how="inner").join(allmeta[["subclass", "t_type"]])
    pcs = [c for c in P.columns if c.startswith("PC")]
    order = ORDER[s]
    fig, axes = plt.subplots(len(order), 3, figsize=(12.5, 2.35 * len(order)),
                             gridspec_kw=dict(width_ratios=[2.4, 1, 1]))
    for r, c in enumerate(order):
        x = d[d.cluster == c]
        cen = x[pcs].mean().values
        cand = x.iloc[np.argsort(((x[pcs].values - cen) ** 2).sum(1))].index
        sid = next(i for i in cand if has_npz(i, NPZ[s]))
        comp = x.subclass.value_counts(normalize=True).head(2)
        title = (f"C{c} {CNAME[s][c]}  (n = {len(x)}; " + ", ".join(f"{k} {100 * v:.0f} %" for k, v in comp.items())
                 + f")  ·  central neuron, {allmeta.loc[sid, 'subclass']}")
        neuron_row(axes[r], sid, s, title, color=plt.cm.tab10.colors[c])
    fig.tight_layout(h_pad=1.2)
    save(fig, "fig2_regime_gallery")


def fig_static_vs_dynamic(cls="Sst"):
    raw = pd.read_csv(DYN / "features_ls_rheo40.csv").set_index("specimen_id")
    width = 1e3 * raw[[c for c in raw.columns if c.startswith("F3vec__width_b")]].mean(1)
    static = pd.DataFrame({"rheobase (pA)": sel.rheo_amp_pA, "rate at rheo+40 (Hz)": raw.F3__rate_hz,
                           "AP width (ms)": width, "upstroke, median (V/s)": raw.F2sp__dvdt_max_median,
                           "threshold, median (mV)": raw.F2sp__thr_v_median, "adaptation index": raw.F3__adapt})
    J = pd.read_csv(CLU / "joint" / "pc_scores.csv").set_index("specimen_id")
    ids = [i for i in allmeta.index[allmeta.subclass == cls]
           if i in J.index and i in static.dropna().index and has_npz(i, "rheo40_npz_path")
           and raw.loc[i, "F3__n_spikes"] >= 8]
    S = static.loc[ids]
    Z = (S - S.median()) / (S.quantile(0.75) - S.quantile(0.25))
    D = J.loc[ids].values
    norm = np.linalg.norm(D - D.mean(0), axis=1)
    keep = norm < np.quantile(norm, 0.9)
    Zv, Dv, idv = Z.values[keep], D[keep], np.array(ids)[keep]
    ds = np.abs(Zv[:, None, :] - Zv[None, :, :]).max(2)
    dd = np.linalg.norm(Dv[:, None, :] - Dv[None, :, :], axis=2)
    cand = np.where(ds <= 0.25, dd, -1)
    i, j = np.unravel_index(np.argmax(cand), cand.shape)
    pair = (idv[i], idv[j])
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.6), gridspec_kw=dict(width_ratios=[2.2, 1, 1]))
    for r, (sid, col) in enumerate(zip(pair, ("#2c7fb8", "#d7301f"))):
        tt = allmeta.loc[sid, "t_type"]
        neuron_row(axes[r], sid, "ls_rheo40", f"{cls} neuron {sid} ({tt})", color=col)
    txt = static.loc[list(pair)].T.round(2)
    txt.columns = ["blue", "red"]
    fig.text(0.01, -0.02, "Static features   " + "   ".join(f"{k}: {v.blue:g} / {v.red:g}" for k, v in txt.iterrows()),
             fontsize=8, family="monospace")
    fig.tight_layout()
    save(fig, "fig3_same_type_pair")
    pd.DataFrame({"specimen_id": pair}).to_csv(ensure(FIG_DIR) / "fig3_pair.csv", index=False)


def fig_umap():
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10.5))
    for r, s in enumerate(("ls_rheo40", "ls_rheo")):
        A = pd.read_csv(CLU / s / "assignments.csv").set_index("specimen_id")[["umap1", "umap2", "subclass"]]
        d = A.join(clusters(s), how="inner")
        ax = axes[r, 0]
        for c in ORDER[s]:
            m = d.cluster == c
            ax.scatter(d.umap1[m], d.umap2[m], s=3, color=plt.cm.tab10.colors[c], rasterized=True)
            ax.text(d.umap1[m].median(), d.umap2[m].median(), f"C{c} {CNAME[s][c]}", fontsize=8, weight="bold",
                    ha="center", bbox=dict(fc="white", ec="none", alpha=0.75, pad=1))
        ax.set_title(f"{'AC'[r]}  {SIGN[s]}: excitability regimes", fontsize=10)
        ax = axes[r, 1]
        for cl in ("Sst", "Vip", "Sncg", "Lamp5", "Pvalb"):
            m = d.subclass == cl
            ax.scatter(d.umap1[m], d.umap2[m], s=3, color=SUBCOL[cl], label=f"{cl} ({m.sum()})", rasterized=True)
        ax.legend(fontsize=8, markerscale=4, frameon=False, loc="best")
        ax.set_title(f"{'BD'[r]}  {SIGN[s]}: inhibitory type of the same neurons", fontsize=10)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel("UMAP 1", fontsize=8)
            ax.set_ylabel("UMAP 2", fontsize=8)
    fig.tight_layout()
    save(fig, "fig4_umap_regimes_types")


def fig_class_gallery():
    """Per class, the most central neuron of each LS rheo+40 cluster that the class spans (>= 40 neurons)."""
    lab = clusters("ls_rheo40")
    P = pd.read_csv(CLU / "ls_rheo40" / "pc_scores.csv").set_index("specimen_id")
    pcs = [c for c in P.columns if c.startswith("PC")]
    d = P.join(lab, how="inner").join(allmeta[["subclass", "t_type"]])
    n_rows = sum(len(v) for v in G07.values())
    fig, axes = plt.subplots(n_rows, 3, figsize=(12.5, 2.15 * n_rows), gridspec_kw=dict(width_ratios=[2.4, 1, 1]))
    r, rows = 0, []
    for cls, cl in G07.items():
        for c in cl:
            x = d[(d.subclass == cls) & (d.cluster == c)]
            cen = x[pcs].mean().values
            cand = x.iloc[np.argsort(((x[pcs].values - cen) ** 2).sum(1))].index
            sid = next(i for i in cand if has_npz(i, "rheo40_npz_path"))
            share = len(x) / (d.subclass == cls).sum()
            ttl = (f"{cls} in C{c} {CNAME['ls_rheo40'][c]} ({len(x)} neurons, {100 * share:.0f} % of {cls})\n"
                   f"central neuron {sid}, {allmeta.loc[sid, 't_type']}")
            neuron_row(axes[r], sid, "ls_rheo40", ttl, color=SUBCOL[cls])
            rows.append(dict(cls=cls, cluster=c, n=len(x), share=share, specimen_id=sid,
                             t_type=allmeta.loc[sid, "t_type"]))
            r += 1
    fig.tight_layout(h_pad=0.8)
    save(fig, "fig5_type_by_regime")
    pd.DataFrame(rows).to_csv(ensure(FIG_DIR) / "fig5_type_by_regime.csv", index=False)


def fig_de_heatmap(n_top=6):
    ad, _, _ = load()
    ad = ad[~ad.obs.rna_bad]
    col = "ls_rheo40__leiden_k5"
    fig, axes = plt.subplots(1, 3, figsize=(14, 9), gridspec_kw=dict(width_ratios=[4, 3, 3]))
    for ax, cls in zip(axes, ("Sst", "Pvalb", "Vip")):
        de = pd.read_csv(DE_DIR / f"de_{cls}_ls_rheo40_leiden_k5_up.csv")
        cl = [c for c in ORDER["ls_rheo40"] if c in G07[cls]]
        genes, seen, marks = [], set(), []
        for c in cl:
            d = de[de.group == f"C{c}"].sort_values("scores", ascending=False)
            top = [g for g in d.names if g not in seen][:n_top]
            seen |= set(top)
            genes += top
            marks.append((c, len(d), len(top)))
        sa = ad[(ad.obs.subclass == cls) & ad.obs[col].isin([f"C{c}" for c in cl])]
        X = pd.DataFrame(sa.raw[:, genes].X.toarray(), columns=genes, index=sa.obs[col].astype(str).values)
        M = X.groupby(level=0).mean().reindex([f"C{c}" for c in cl])[genes]
        Z = (M - M.mean()) / M.std()
        im = ax.imshow(Z.T.values, cmap="RdBu_r", vmin=-1.5, vmax=1.5, aspect="auto")
        ax.set_xticks(range(len(cl)))
        ax.set_xticklabels([f"{SHORT['ls_rheo40'][c]}\n{n} up" for c, n, _ in marks], fontsize=8)
        ax.set_yticks(range(len(genes)))
        ax.set_yticklabels(genes, fontsize=8, style="italic")
        for lab, g in zip(ax.get_yticklabels(), genes):
            if g.startswith(CH_PREFIX):
                lab.set_weight("bold")
        y = -0.5
        for _, _, k in marks[:-1]:
            y += k
            ax.axhline(y, color="k", lw=0.7)
        ax.set_title(f"{cls}", fontsize=11, color=SUBCOL[cls])
    fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01, label="mean expression (z across clusters of the type)")
    save(fig, "fig6_de_within_type")


def fig_channels(s, paper=False):
    from scipy.stats import kruskal, mannwhitneyu
    ad, _, _ = load()
    ad = ad[~ad.obs.rna_bad]
    genes = [g for _, fam in CHANNELS for g, _ in fam]
    X = pd.DataFrame(ad.raw[:, genes].X.toarray(), index=ad.obs.specimen_id.values, columns=genes)
    d = X.join(ad.obs.set_index("specimen_id")[["subclass"]].astype(str)).join(clusters(s), how="inner")
    d = d[d.subclass.isin(CLASSES)]
    order = ORDER[s]
    off = np.linspace(-0.28, 0.28, len(CLASSES))
    if paper:   # compact: genes flow through a 5-column grid, family in the title, legend in the last cell
        cells = [(fam, g, nm) for fam, m in CHANNELS for g, nm in m]
        ncol = 6
        nrow = int(np.ceil((len(cells) + 1) / ncol))
        pos = [(i // ncol, i % ncol) for i in range(len(cells))]
    else:       # one family per row
        ncol = max(len(m) for _, m in CHANNELS)
        nrow = len(CHANNELS)
        cells, pos = [], []
        for r, (fam, members) in enumerate(CHANNELS):
            for j, (g, nm) in enumerate(members):
                cells.append((fam, g, nm))
                pos.append((r, j))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.9 * ncol, 2.35 * nrow) if paper else (3.6 * ncol, 2.75 * nrow),
                             sharex=True)
    used = set(pos)
    for r in range(nrow):
        for j in range(ncol):
            if (r, j) not in used:
                axes[r, j].axis("off")
    rows = []
    for (fam, g, nm), (r, j) in zip(cells, pos):
            ax = axes[r, j]
            for k, cls in enumerate(CLASSES):
                q = d[d.subclass == cls]
                xs, ms, es, ns, groups = [], [], [], [], []
                for i, c in enumerate(order):
                    v = q.loc[q.cluster == c, g]
                    if len(v) >= 15:
                        xs.append(i + off[k])
                        ms.append(v.mean())
                        es.append(v.std() / np.sqrt(len(v)))
                        ns.append(len(v))
                        groups.append(v.values)
                        rows.append(dict(gene=g, channel=nm, subclass=cls, cluster=c, regime=CNAME[s][c], n=len(v),
                                         mean=v.mean(), sem=es[-1], frac_expr=float((v > 0).mean())))
                if xs:
                    ax.errorbar(xs, ms, yerr=es, fmt="-", color=SUBCOL[cls], lw=0.8, alpha=0.6, zorder=1)
                    ax.scatter(xs, ms, s=np.clip(np.array(ns) / 4, 8, 120), color=SUBCOL[cls], zorder=2,
                               label=cls if (r, j) == (0, 0) else None, edgecolor="white", lw=0.4)
                    if len(groups) >= 2:
                        rows[-1]["kruskal_p"] = float(kruskal(*groups).pvalue)
            lab = f"{g} ({nm})" if nm else g
            ax.set_xticks(range(len(order)))
            if paper:
                ax.set_title(f"{fam}: {lab}" if fam not in ("Not channels", "Other channels") else lab, fontsize=10.5,
                             style="italic")
                bottom = (r + 1, j) not in used
                ax.set_xticklabels([SHORT[s][c].replace(". ", ".\n") for c in order], fontsize=8)
                ax.tick_params(axis="x", labelbottom=bottom)
                if j == 0:
                    ax.set_ylabel("log CPM", fontsize=9)
                ax.tick_params(axis="y", labelsize=8)
            else:
                ax.set_title(lab, fontsize=10, style="italic")
                ax.set_xticklabels([f"C{c}\n{SHORT[s][c]}" for c in order], fontsize=6.5)
                ax.tick_params(axis="x", labelbottom=True)
                ax.set_ylabel("log CPM (mean ± s.e.m.)", fontsize=7.5)
                ax.tick_params(axis="y", labelsize=7)
    h, l = axes[0, 0].get_legend_handles_labels()
    lax = axes[nrow - 1, ncol - 1] if paper else axes[0, ncol - 1]
    lax.legend(h, l, fontsize=10 if paper else 9, frameon=False, loc="center", title="Type",
               title_fontsize=10 if paper else None)
    if not paper:
        fig.suptitle(f"{SIGN[s]} clusters: channel genes within each class (dot size = number of neurons; "
                     "cluster x class cells with < 15 neurons omitted)", fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.98 if not paper else 1))
    if paper:
        save(fig, "fig7_channel_genes")
    else:
        fig.savefig(ensure(FIG_DIR) / f"channel_genes_by_regime_{s}.png", dpi=130)
        plt.close(fig)
    out = ensure(ANALYSIS_DIR / "channels")
    pd.DataFrame(rows).to_csv(out / f"channel_genes_by_regime_{s}.csv", index=False)
    # per-gene tests within class (Mann-Whitney, BH over the genes of the panel, per contrast)
    from statsmodels.stats.multitest import multipletests
    st = []
    for cls, A, B in CH_TESTS[s]:
        q = d[d.subclass == cls]
        a, b = q[q.cluster.isin(A)], q[q.cluster.isin(B)]
        ps = []
        for g in genes:
            p = mannwhitneyu(a[g], b[g]).pvalue
            ps.append(p)
            st.append(dict(contrast=f"{cls}: {'/'.join(CNAME[s][c] for c in A)} vs {'/'.join(CNAME[s][c] for c in B)}",
                           gene=g, n_a=len(a), n_b=len(b), mean_a=a[g].mean(), mean_b=b[g].mean(),
                           diff=a[g].mean() - b[g].mean(), p=p))
        qv = multipletests(ps, method="fdr_bh")[1]
        for k in range(len(genes)):
            st[-len(genes) + k]["q"] = qv[k]
    S = pd.DataFrame(st)
    if s == "ls_rheo40":
        # does fast-spiking Sst move towards fast-spiking Pvalb?
        pv = d[(d.subclass == "Pvalb") & (d.cluster == 1)][genes].mean()
        sr = d[(d.subclass == "Sst") & (d.cluster == 0)][genes].mean()
        sf = d[(d.subclass == "Sst") & (d.cluster == 1)][genes].mean()
        S = S.merge(pd.DataFrame(dict(gene=genes, pvalb_fast=pv.values, towards_pvalb=(np.sign(sf - sr) ==
                                                                                     np.sign(pv - sr)).values)),
                    on="gene", how="left")
    S.to_csv(out / f"channel_genes_by_regime_{s}_tests.csv", index=False)


def fig_coherence_paper():
    CO = ANALYSIS_DIR / "pairwise_de"
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.0))
    panels = ((axes[0], "C1", "C2", "Pvalb", "Sst", "fast-spiking minus transient",
               ["Pvalb", "Sst", "Eya4", "Zfp804a", "Runx2", "Kcnc1", "Kcnh7", "Trpc3", "Dscam", "Lypd6", "Cemip"]),
              (axes[1], "C0", "C2", "Sst", "Vip", "regular minus transient",
               ["Grm7", "Opcml", "Cdh4", "Zbtb20", "Npy", "Adamts17", "Cntnap4", "Gabrg3", "Pcsk5", "Kcnq5", "Cntn5",
                "Ryr3"]),
              (axes[2], "C0", "C3", "Sst", "Vip", "regular minus strongly transient",
               ["Grm7", "Opcml", "Cdh4", "Zbtb20", "Kcnn2", "Grik2", "Hpse", "Pcsk5", "Cntn5"]))
    for k, (ax, a, b, c1, c2, name, lab) in enumerate(panels):
        tag = f"ls_rheo40__leiden_k5__{a}_vs_{b}"
        d1 = pd.read_csv(CO / f"de_{tag}__{c1}.csv.gz", index_col=0)
        d2 = pd.read_csv(CO / f"de_{tag}__{c2}.csv.gz", index_col=0)
        g = d1.index.intersection(d2.index)
        d1, d2 = d1.loc[g], d2.loc[g]
        both = (d1.q < 0.05) & (d2.q < 0.05)
        same = both & (np.sign(d1.raw) == np.sign(d2.raw))
        opp = both & ~same
        ax.scatter(d1.raw[~both], d2.raw[~both], s=2, color="#cccccc", rasterized=True)
        ax.scatter(d1.raw[same], d2.raw[same], s=16, color="#0e6b74", label=f"DE in both, same direction ({same.sum()})")
        ax.scatter(d1.raw[opp], d2.raw[opp], s=16, color="#d7301f",
                   label=f"DE in both, opposite direction ({opp.sum()})")
        for gname in lab:
            if gname in d1.index and both[gname]:
                ax.annotate(gname, (d1.raw[gname], d2.raw[gname]), fontsize=7.5, style="italic", xytext=(3, 3),
                            textcoords="offset points")
        ax.axhline(0, color="#999", lw=0.6)
        ax.axvline(0, color="#999", lw=0.6)
        ax.set_xlabel(f"{c1}: {name} (log CPM)", fontsize=8.5)
        ax.set_ylabel(f"{c2}: {name} (log CPM)", fontsize=8.5)
        ax.set_title(f"{'ABC'[k]}  {c1} and {c2}: {name}", fontsize=9.5)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "fig8_cross_type")


def table_type_by_regime() -> None:
    """Table 2: share of each type in each rheo+40 regime (rows = types, % of the type)."""
    d = allmeta[["subclass"]].join(clusters("ls_rheo40"), how="inner")
    d = d[d.subclass.isin(CLASSES)]
    ct = pd.crosstab(d.subclass, d.cluster).reindex(index=list(CLASSES), columns=ORDER["ls_rheo40"]).fillna(0)
    T = (100 * ct.div(ct.sum(1), axis=0)).round(0).astype(int)
    T.columns = [CNAME["ls_rheo40"][c] for c in T.columns]
    T.to_csv(ensure(PAPER_FIG_DIR) / "table2_type_by_regime.csv")
    print(T.to_string())


STEPS = {"fig1": fig_feature_anatomy, "fig2": lambda: fig_gallery("ls_rheo40"), "fig3": fig_static_vs_dynamic,
         "fig4": fig_umap, "fig5": fig_class_gallery, "fig6": fig_de_heatmap,
         "fig7": lambda: fig_channels("ls_rheo40", paper=True), "fig8": fig_coherence_paper,
         "table2": table_type_by_regime}


def main() -> None:
    warnings.simplefilter("ignore")
    load_inputs()
    only = sys.argv[1:]
    for name, f in STEPS.items():
        if not only or name in only:
            f()
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
