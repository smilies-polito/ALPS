# Dynamic features

Definitions of the features computed in stage 04 (`alps/ephys/`). The paper summarises them in
Section 3.2 and Table 1; this document is the full reference.

## 1. Sweep selection (`alps/ephys/select_sweeps.py`, `alps/ephys/best_ramp.py`)

| Signal | Rule |
|---|---|
| Long square (LS) | Every sweep whose stimulus code is an IPFX "Long Square", with a detected 1 s step. Amplitude: median command current over the central 80 % of the step. |
| LS QC | Pre-step window 100 ms: standard deviation <= 0.5 mV and baseline in [-100, -45] mV; no NaN from 100 ms before to 100 ms after the step; the trace extends 100 ms past the offset and is not truncated (no trailing constant fill, which NWB appends to the commanded length). |
| Spikes | IPFX `SpikeFeatureExtractor` with `dv_cutoff=20`, `thresh_frac=0.05`, `min_peak=-30`, `filter=10` kHz. |
| Rheobase | The lowest depolarising QC-passing step with at least one spike. |
| Rheo+40 | The QC-passing step nearest to rheobase + 40 pA, within +/- 10 pA. |
| Ramp | QC on the ramp sweeps (stage 02: duration after onset >= 0.2 s, 5-95 % voltage range >= 6 mV, not dying late), then the QC-passing sweep with the lowest current at the first spike (stage 03). |

## 2. Preparation and windows (`alps/ephys/prep.py`)

Signals are resampled to 50 kHz (zero-phase anti-alias filter) and kept in mV relative to the
pre-stimulus baseline (no z-scoring). The trailing padding of truncated recordings is removed.

| Signal | t = 0 | Windows |
|---|---|---|
| LS | step onset | pre [-0.1, 0), onset [0, 0.1), early [0.1, 0.5), late [0.5, 1.0), post [1.0, 1.1) s |
| Ramp | first-spike threshold | approach [-2, 0) s (clipped at ramp onset), recruitment [0, 5th spike) |

Each feature is computed per window, plus the differences late - early and early - onset (LS) and
recruitment - approach (ramp). The windows were fixed in advance and follow the population response
at rheo+40 (`python -m alps.analysis.window_rationale`): 99 % of the firing neurons fire first within
the onset window (median latency 26 ms), the mean rate falls from 29 to 15 Hz during the early window
and changes little in the late one. The ramp stops at the 5th spike because the newer ramp protocol
stops recording there; the older protocol is cut at the same point so that the two eras are pooled.

## 3. Features

Column names are `<family>__<window or d_a_b>__<feature>` for windowed features, and `<family>__<feature>`
otherwise. Families: `F1`, `F2hj`, `F2sp`, `F3`, `F3vec`. `meta__*` and `check__*` columns are not
features.

### 3.1 F1 — lagged Poincaré (`alps/ephys/features/poincare.py`)

For a segment `x` (mV) and lag `m`, the plot is the cloud `(x[n], x[n+m])`. The lags are **0.1, 0.5, 2
and 10 ms** (5, 25, 100 and 500 samples). They span the AP rise (median 0.46 ms), the AP width and
afterhyperpolarisation, and the inter-spike scale.

| Feature | Definition | Source |
|---|---|---|
| `v_mean`, `v_std` | mean and std of the segment (mV) | — |
| `v_r_<lag>` | autocorrelation at lag m | lagged Poincaré, e.g. [arXiv 1802.10289](https://arxiv.org/pdf/1802.10289) |
| `v_PI_<lag>` | **Porta's index:** 100 · #{x[n+m] < x[n]} / #{x[n+m] ≠ x[n]}, i.e. the % of off-line points **below** the identity line | Porta et al. 2008, *Am J Physiol Regul Integr Comp Physiol*. Convention as restated in [Yan et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5607847/) (Eq. 3). |
| `v_GI_<lag>` | **Guzik's index:** 100 · Σ_{above} D / Σ_{off-line} D, with D = \|x[n+m] − x[n]\|/√2 (the √2 cancels) | Guzik et al. 2006, *Biomed Tech*; Yan et al. 2017 (Eqs. 4–5) |
| `v_CCM_<lag>` | **Complex correlation measure:** the mean \|A\| over all overlapping triangles of three Poincaré points, divided by π·SD1·SD2 | Karmakar et al. 2009, [BioMed Eng OnLine 8:17](https://pmc.ncbi.nlm.nih.gov/articles/PMC2743693), Eqs. 5 and 7 (read from the published equation images) |
| `dv_*` | the same set on the increment d[n] = x[n+k] − x[n], k = 0.1 ms (without `dv_mean`) | increment Poincaré, generalised from lag 1 |

**CCM as published.**

- Area of a triangle (Eq. 5): A = ½ · det [[x₁, y₁, 1], [x₂, y₂, 1], [x₃, y₃, 1]]. A is signed, and its
  sign gives the orientation of the three points.
- CCM (Eq. 7): CCM(m) = 1 / (Cₙ (N − 2)) · Σ ‖A(i)‖, with Cₙ = π · SD1 · SD2, the area of the fitted
  ellipse.
- In heart-rate data the three points are consecutive beats.

**Our generalisation.** The three points of each triangle are P_n, P_{n+m}, P_{n+2m}, where
P_n = (x[n], x[n+m]). This makes the triangle's time scale match the lag, rather than sitting at 20 µs;
at m = 1 it equals the published definition. The mean is over all N − 3m triangles.

**Dropped, with reasons.**

- **SD1(m), SD2(m).** With physical units, SD1(m)² = σ²(1 − r(m)) and SD2(m)² = σ²(1 + r(m)), up to end
  effects. Both are determined by `v_std` and `v_r_<lag>`; the synthetic check gives relative error
  < 4·10⁻⁵.
- **Ellipse area, SD1/SD2 ratio.** These are functions of the same two quantities.
- **Lag 1 (20 µs).** It is saturated in our data (r = 0.9999).
- **Increment mean.** It equals the net change divided by the number of samples, and is already in the
  window means.

**Expected behaviour on our signals** (from the synthetic checks, section 5):

- **PI** is the timing asymmetry. A fast rise followed by a slow fall puts most points below the line:
  a 1:4 sawtooth gives PI = 80 %.
- **GI** only departs from 50 % when the summed rises and falls differ. On a window that starts and ends
  at the same voltage it is 50 %, whatever the spike shape. It therefore mostly encodes **net drift
  relative to total variation** (sag, depolarisation block, ramp depolarisation). It is kept for that
  reason, not as a spike-shape asymmetry.
- **CCM** measures point-to-point curvature of the trajectory in the plot. It is 0 on a straight line and
  higher for irregular signals. Karmakar shows it depends on the autocorrelation at lags m−2 … m+2, so at
  the four lags used here it is a non-linear combination of local autocorrelation.

### 3.2 F2 — phase plane (`alps/ephys/features/phaseplane.py`)

**Derivative.** The derivative uses a Savitzky–Golay filter of order 3 with a **0.25 ms window**
(13 samples), with first and second derivatives in mV/ms (= V/s) and mV/ms². A wider window (3 ms)
would reduce the maximum upstroke to 9–15 % of its value.

**Validation.** On synthetic spikes the matched filter is within 2 % of the IPFX upstroke (335 vs
340 V/s).

**Per spike** (spikes with threshold in [0, 1) s after the alignment point, ordered by number):

| Feature | Definition | Source |
|---|---|---|
| `dvdt_max` | max dV/dt from threshold to peak (V/s) | classical phase plane |
| `dvdt_min` | min dV/dt from peak to fast trough (V/s; fast trough missing → peak + 2 ms) | classical phase plane |
| `thr_v` | IPFX threshold (mV, absolute) | IPFX |
| `rapidity` | **onset rapidity**: the slope of the phase plot, d(dV/dt)/dV = (d²V/dt²)/(dV/dt), at the first rising crossing of 20 V/s (1/ms) | Naundorf et al. 2006 (slope of the phase plot at onset); the 20 V/s reference level is our choice |
| `loop_area` | area enclosed by the (V, dV/dt) trajectory from threshold to fast trough, closed by a straight line (shoelace; mV·V/s) | — |

**Summaries.** For each per-spike feature: **first**, **median**, **last**, and **slope** per spike
index (least squares, needs ≥ 3 spikes). These are 20 columns per signal, and they track how spike shape
evolves along the train.

**Hjorth parameters, per window** (columns `F2hj`):

- activity = var(x) (mV²);
- mobility = √(var(x′)/var(x)) (1/ms);
- complexity = mobility(x′)/mobility(x).

They are computed on the matched derivative and in physical units.

### 3.3 F3 — spike-train time course (`alps/ephys/features/spiketrain.py`)

**Ramp.** Because of the 5-spike censoring, the ramp uses spike-indexed features, not time bins:

- `isi_1_ms` … `isi_4_ms`;
- `n_spikes` (≤ 5), `isi_cv`, `adapt`;
- `i_at_first_spike_pA` (ramp rheobase);
- `di_to_last_pA`: the extra current from the 1st to the last kept spike.

The ramp rate is 25 pA/s in both recording eras, so time and current are interchangeable.

**LS binned vectors** come from `ipfx.feature_vectors`, the Allen / Gouwens et al. 2019 time-course
features. Each uses **20 bins of 50 ms** over the 1 s step:

- `psth`
- `inst_freq`
- `spike_feature_vector` for `upstroke`, `downstroke`, `peak_v`, `fast_trough_v`, `threshold_v`, `width`

Allen's defaults are 50 ms for the PSTH and 20 ms for the others. 50 ms is used throughout to keep the
number of columns comparable to the other families: 160 per signal.

The spike-feature vectors use a local copy of IPFX's binning: the mean of unclipped spikes per bin, with
empty bins interpolated. It also drops NaN values and returns NaN for a sweep with no usable spike;
IPFX itself raises an error in that case.

**Scalars:**

- `n_spikes`, `rate_hz`, `latency_s`, `first_isi_ms`;
- `isi_cv`;
- `adapt` (Allen: mean of (ISI[n+1] − ISI[n]) / (ISI[n+1] + ISI[n]));
- `count_<window>` for every window.

### 3.4 Feature counts per signal

| Family | LS (4 windows + 2 deltas) | Ramp (2 windows + 1 delta) |
|---|---|---|
| F1 (18 on v + 17 on Δv) | 6 × 35 = 210 | 3 × 35 = 105 |
| F2hj | 6 × 3 = 18 | 3 × 3 = 9 |
| F2sp | 20 | 20 |
| F3 scalars | 6 + 4 | 9 |
| F3vec | 160 | — |
| **Total** | **418** | **143** |

These are raw counts. Clustering (stage 05) removes one feature of each pair with |ρ| > 0.9 and uses PCA.

## 4. Not included, by decision

- **catch22.** Excluded by decision.
- **Nonlinear embedding measures** (correlation dimension, Lyapunov exponents, recurrence). Out of scope
  for this phase.
- **3-D trajectory geometry descriptors** (hull, bounding box). They reduce to second-order statistics.

## 5. Synthetic checks (`python -m alps.ephys.synthetic_checks`)

| Check | Result |
|---|---|
| differenced white noise r(1) = −0.5 | −0.503 |
| SD1/SD2 identities at m = 1, 5, 25 (AR(1), mV) | relative error ≤ 4·10⁻⁵ |
| AR(1) r(m) = 0.95^m | within 0.001 |
| symmetric noise PI, GI ≈ 50 | 50.1, 50.0 |
| 1:4 sawtooth PI = 80, GI = 50 | 80.0, 50.0 |
| monotone rise PI = 0, GI = 100 | exact |
| CCM ≈ 0 on a line; white noise > AR(1) | 1.4·10⁻⁴; 0.37 > 0.07 |
| IPFX finds 9/9 synthetic spikes; PSTH counts and adaptation index match | exact |
| matched dV/dt vs IPFX upstroke | 335 vs 340 V/s (unfiltered 431) |
| Hjorth on a 50 Hz sinusoid: mobility = ω, complexity = 1 | 0.3142 / 0.9999 |

