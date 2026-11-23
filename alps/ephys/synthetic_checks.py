"""
Synthetic-signal checks of the feature code. Exits non-zero on failure.

    python -m alps.ephys.synthetic_checks
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from .common import FS_TARGET
from .features.phaseplane import derivatives, hjorth, per_spike_table
from .features.poincare import increment, poincare_lag
from .features.spiketrain import binned_vectors, train_scalars
from .select_sweeps import detect_spikes

FS = FS_TARGET
rng = np.random.default_rng(0)
results = []


def check(name: str, ok: bool, detail: str) -> None:
    results.append((name, bool(ok), detail))


# 1. Differenced white noise: lag-1 autocorrelation of the increment is -0.5.
w = rng.standard_normal(200_000)
r = poincare_lag(np.diff(w), 1)["r"]
check("white-noise increment r(1) = -0.5", abs(r + 0.5) < 0.01, f"r = {r:.4f}")

# 2. Poincaré identities on an AR(1) process in mV units.
x = np.zeros(200_000)
for k in range(1, len(x)):
    x[k] = 0.95 * x[k - 1] + w[k]
x *= 3.0
for m in (1, 5, 25):
    f = poincare_lag(x, m, with_sd=True)
    s = x.std()
    e1 = abs(f["SD1"] - s * np.sqrt(1 - f["r"])) / f["SD1"]
    e2 = abs(f["SD2"] - s * np.sqrt(1 + f["r"])) / f["SD2"]
    check(f"SD1/SD2 identities at m={m}", max(e1, e2) < 0.01, f"rel err {e1:.1e}, {e2:.1e}")
    check(f"AR(1) r({m}) = 0.95^m", abs(f["r"] - 0.95 ** m) < 0.01, f"r = {f['r']:.4f}")

# 3. Asymmetry: symmetric noise gives PI ~ GI ~ 50; a sawtooth with fast rise and
#    slow fall puts most points below the line (PI high) but most distance above (GI high).
f = poincare_lag(w, 1)
check("symmetric noise PI, GI ~ 50", abs(f["PI"] - 50) < 1 and abs(f["GI"] - 50) < 1,
      f"PI {f['PI']:.1f}, GI {f['GI']:.1f}")
saw = np.tile(np.r_[np.linspace(0, 1, 5, endpoint=False), np.linspace(1, 0, 20, endpoint=False)], 2000)
f = poincare_lag(saw, 1)
check("fast-rise sawtooth: PI = 80 %, GI = 50 %", abs(f["PI"] - 80) < 0.5 and abs(f["GI"] - 50) < 0.5,
      f"PI {f['PI']:.1f}, GI {f['GI']:.1f}")
# GI weights distance, so with equal total rise and fall it is 50 % whatever the
# timing; asymmetry in GI needs unequal summed up/down excursions (drift).
f = poincare_lag(np.cumsum(np.abs(w)), 1)
check("monotone rise: PI = 0, GI = 100", f["PI"] == 0 and f["GI"] == 100, f"PI {f['PI']}, GI {f['GI']}")

# 4. CCM: a straight line has zero triangle area; noise does not.
f = poincare_lag(np.linspace(0, 1, 10_000) + 1e-9 * w[:10_000], 1)
check("CCM ~ 0 on a line", f["CCM"] < 1e-3, f"CCM {f['CCM']:.2e}")
f_noise = poincare_lag(w, 1)["CCM"]
f_smooth = poincare_lag(x, 1)["CCM"]
check("CCM larger for white noise than AR(1)", f_noise > f_smooth, f"{f_noise:.3f} vs {f_smooth:.3f}")

# 5. Synthetic spike train: Hodgkin-Huxley-like spikes (double exponential), known times.
t = np.arange(int(1.2 * FS)) / FS
v = np.full_like(t, -70.0)
spike_t = np.array([0.15, 0.30, 0.42, 0.52, 0.61, 0.69, 0.76, 0.82, 0.87])
for ts in spike_t:
    tt = t - ts
    m = tt >= 0
    v[m] += 100 * (1 - np.exp(-tt[m] / 0.0002)) * np.exp(-tt[m] / 0.0008)
i = np.zeros_like(t)
i[int(0.1 * FS):int(1.1 * FS)] = 100.0
spk = detect_spikes(t, v, i, 0.1, 1.1)
check("IPFX finds all synthetic spikes", len(spk) == len(spike_t), f"{len(spk)} of {len(spike_t)}")
if len(spk) == len(spike_t):
    sp = spk.copy()
    sp["threshold_t"] = sp["threshold_t"] - 0.1
    vec = binned_vectors(sp, 0.0, 1.0)
    psth = np.array([vec[f"psth_b{b:02d}"] for b in range(20)])
    expected = np.histogram(spike_t - 0.1, bins=np.linspace(0, 1, 21))[0] / 0.05
    # spikes are detected at threshold, slightly before the waveform's nominal time
    check("PSTH counts match", np.allclose(psth, expected), f"{psth.sum() * 0.05:.0f} spikes binned")
    sc = train_scalars(sp, 0.0, 1.0)
    isi = np.diff(spike_t)
    exp_adapt = np.mean(np.diff(isi) / (isi[1:] + isi[:-1]))
    check("adaptation index", abs(sc["adapt"] - exp_adapt) < 0.01, f"{sc['adapt']:.3f} vs {exp_adapt:.3f}")
    d1, d2 = derivatives(v, FS)
    tab = per_spike_table(v, d1, d2, spk, FS)
    true_max = np.max(np.gradient(v, 1000 / FS)[int(0.15 * FS) - 50:int(0.15 * FS) + 100])
    err = abs(tab["dvdt_max"].iloc[0] - spk["upstroke"].iloc[0]) / spk["upstroke"].iloc[0]
    check("matched dV/dt vs IPFX upstroke within 10 %", err < 0.10,
          f"ours {tab['dvdt_max'].iloc[0]:.0f}, IPFX {spk['upstroke'].iloc[0]:.0f}, "
          f"unfiltered {true_max:.0f} V/s")
    check("rapidity and loop area finite", tab[["rapidity", "loop_area"]].notna().all().all(),
          f"rapidity {tab['rapidity'].iloc[0]:.2f}/ms, area {tab['loop_area'].iloc[0]:.0f}")

# 6. Hjorth on a sinusoid: mobility = omega (1/ms), complexity = 1.
f0 = 50.0
s = np.sin(2 * np.pi * f0 * t)
d1, d2 = derivatives(s, FS)
h = hjorth(s, d1, d2)
om = 2 * np.pi * f0 / 1000.0
check("Hjorth mobility = omega, complexity = 1",
      abs(h["mobility"] - om) / om < 0.01 and abs(h["complexity"] - 1) < 0.01,
      f"mobility {h['mobility']:.4f} (expect {om:.4f}), complexity {h['complexity']:.4f}")

df = pd.DataFrame(results, columns=["check", "pass", "detail"])
print(df.to_string(index=False))
sys.exit(0 if df["pass"].all() else 1)
