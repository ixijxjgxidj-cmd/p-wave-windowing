# Online Resource 5: Marginal L1 position-geometry decomposition, multi-threshold PhaseNet trade-offs, and training-design ablations

This resource gives the constant-pick comparisons, the terms in Eq. (5), the static PhaseNet threshold series on five panels and the dynamic series on BR fixed windows. The last section compares training sessions and checkpoint selection.

## 1. Waveform-independent constant and evaluation-only oracle baselines

Constant predictors map every window to one fixed time $c$, isolating the L1 error achievable from arrival-position geometry alone. Across 95,921 CRLBD training records (8,350 earthquakes), Strategy A medians equal `15.00 s` (event-weighted, matching the center) and `14.99 s` (unweighted). Strategy B medians equal `15.06 s` (event-weighted) and `15.04 s` (unweighted). Table S5.1 compares these constants against the evaluation-only L1 oracle $c^*$ minimizing $R(c) = \sum_j w_j |t_j - c|$. Oracle MAE is reported continuously and snapped onto the 250-candidate grid (`7 + 12k` samples plus `2,993`).

On `BR_fixed`, the 15.00 s center reaches `7.434 s` MAE (MedAE `7.446 s`, Q95 `14.175 s`, 0.5 s hit `3.76%`, gross $>5\text{ s}$ `66.09%`). It matches the evaluation-only oracle (`15.007 s`, `7.434 s` MAE) within `0.003 ms` and outperforms Strategy B across every model. On `PNSN`, origin-anchored windowing shifts the oracle to `22.350 s` (`3.779 s` MAE versus `8.565 s` for 15.00 s). On `BR_dense`, the oracle shifts to `20.000 s` (`9.818 s` versus `10.078 s`). Because $c^*$ is fitted on evaluation labels, it is strictly an evaluation-only reference rather than a deployable baseline, and no single constant generalizes across shifted schedules.

### Table S5.1 Waveform-independent constant and evaluation-only oracle MAE across six panels (s)

| Panel | Fixed 15.00 s (= Train A event) | Train B event (15.06 s) | Train A unwt. (14.99 s) | Train B unwt. (15.04 s) | Eval-only oracle $c^*$ (s) | Oracle MAE (s) | Snapped grid $c^*$ (s) | Best grid MAE (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BR_fixed` | 7.434 | 7.434 | 7.434 | 7.434 | 15.007 | 7.434 | 14.95 | 7.434 |
| `BR_dense` | 10.078 | 10.075 | 10.080 | 10.076 | 20.000 | 9.818 | 19.99 | 9.818 |
| `CRLBD_A` (restricted) | 6.011 | 6.011 | 6.011 | 6.011 | 15.040 | 6.011 | 15.07 | 6.011 |
| `CRLBD_B` (expanded) | 7.388 | 7.388 | 7.388 | 7.388 | 15.200 | 7.387 | 15.19 | 7.387 |
| `CEED` | 7.431 | 7.432 | 7.431 | 7.432 | 14.996 | 7.431 | 14.95 | 7.432 |
| `PNSN` | 8.565 | 8.520 | 8.572 | 8.535 | 22.350 | 3.779 | 22.39 | 3.779 |

*Note.* Largest MAE shift from snapping any of the six constants onto the 250-candidate grid is `0.037 s` (PNSN 15.00 s center).

## 2. Exact marginal L1 geometry versus pairing gain ($\Delta M = \Delta S - \Delta G$)

For one strategy and one seed, the error on the original pairs is $M = \sum_i w_i |p_i - t_i|$. Define $R(c) = \sum_j w_j |t_j - c|$. Independent draws from the pick and arrival distributions give $S = \sum_i w_i R(p_i) = \sum_{i,j} w_i w_j |p_i - t_j|$. The pairing gain $G = S - M$ is zero for a constant predictor. We computed all three quantities for each seed and averaged over seeds. Equivalently, each separate pick carries weight $w_i/3$ and each reference arrival in the marginal distribution carries weight $w_j$. Averaging pick times before taking absolute errors would give a different loss. Subtracting A from B gives

$$\Delta M = M_B - M_A = \Delta S - \Delta G,$$

where $\Delta S = S_B - S_A$ and $\Delta G = G_B - G_A$. On the centisecond grid $c_k = 0.01k\text{ s}$ ($k = 0, \dots, 3000$), define symmetric radial risk $R_{\text{even}}(c) = [R(c) + R(30 - c)] / 2$. Define antisymmetric directional risk as $R_{\text{odd}}(c) = [R(c) - R(30 - c)] / 2$. Here $R_{\text{even}}(c)$ is convex and nondecreasing in $|c - 15|$. Taking expectations gives $\Delta S_{\text{rad}} = \mathbb{E}_B[R_{\text{even}}(P)] - \mathbb{E}_A[R_{\text{even}}(P)]$ and $\Delta S_{\text{dir}} = \mathbb{E}_B[R_{\text{odd}}(P)] - \mathbb{E}_A[R_{\text{odd}}(P)]$. These terms satisfy $\Delta S_{\text{rad}} + \Delta S_{\text{dir}} = \Delta S$ and $\Delta S_{\text{rad}} + \Delta S_{\text{dir}} - \Delta G = \Delta M$ exactly.

On the BR fixed grid the ratio $\Delta S/\Delta M$ was 94.2%–117.9% for the five primary models and 92.7%–117.9% for all 11 rows in Table S5.2. The directional term was about 0.009 s or less. On the dense grid a negative directional term offset part of the radial term. For dynamic PhaseNet the dense-grid ratio was 90.6% and $\Delta G = -0.156$ s. On expanded CRLBD and the two US grids, the additional pairing gain for B exceeded its marginal cost for the primary models. The earlier CEED C fit without time illustrates a different case (Table S5.3).

Prediction position distributions distinguish edge avoidance from constant collapse (Table S5.4). On `BR_fixed`, Strategy A does not collapse near 15 s (`CZ` SD `8.152 s`, mean $|p - 15| = 7.409\text{ s}$). Its central `[10, 20)` share is `28.97%` versus `33.91%` for observed truth. Instead, Strategy A stays inside `[3, 27)` (`98.26%` for `CZ`-A, `99.62%` for `PhaseNet_full`-A, `99.83%` for dynamic PhaseNet-A; trailing $\ge 27\text{ s}$ only `0.76%`, `0.26%`, and `0.11%`). Strategy B places `35.02%` (`CZ`-B), `46.73%` (`PhaseNet_full`-B), and `58.94%` (dynamic PhaseNet-B) of picks at $\ge 27\text{ s}$. For `CZ`, the distance-from-center gap equals `+2.435 s` (`[+1.864, +3.037] s`) and the interior share gap equals `-42.71 pp` (`[-51.20, -34.93] pp`).

The original pairs share the waveform, event, station, crop and signal quality. Independent pairing breaks all these links together. A ratio above 100% means that the difference in pairing gain offsets part of the marginal cost. Small MAE differences make this ratio sensitive to its denominator, as for C and Z on the dense grid.

### Table S5.2 Exact $\Delta M = \Delta S_{\text{rad}} + \Delta S_{\text{dir}} - \Delta G$ decomposition on `BR_fixed` and `BR_dense` (95% CIs, s)

| Panel and model | $\Delta M$ [95% CI] | $\Delta S$ [95% CI] | $\Delta S_{\text{rad}}$ [95% CI] | $\Delta S_{\text{dir}}$ [95% CI] | $\Delta G$ [95% CI] | $\Delta S / \Delta M$ |
|---|---|---|---|---|---|---:|
| `BR_fixed` `CZ` (`CZ40`) | +1.768 [+1.308, +2.312] | +1.726 [+1.342, +2.156] | +1.721 [+1.343, +2.119] | +0.006 [−0.041, +0.069] | −0.042 [−0.313, +0.246] | 97.6% |
| `BR_fixed` `C` (`C40`) | +1.662 [+1.325, +2.031] | +1.578 [+1.371, +1.811] | +1.576 [+1.373, +1.798] | +0.003 [−0.020, +0.030] | −0.084 [−0.279, +0.101] | 95.0% |
| `BR_fixed` `Z` (`Z40`) | +1.709 [+1.255, +2.193] | +1.941 [+1.652, +2.286] | +1.936 [+1.654, +2.265] | +0.006 [−0.039, +0.056] | +0.233 [−0.016, +0.511] | 113.6% |
| `BR_fixed` `CZ_static` | +2.043 [+1.495, +2.573] | +1.939 [+1.582, +2.344] | +1.934 [+1.586, +2.323] | +0.005 [−0.031, +0.051] | −0.104 [−0.429, +0.287] | 94.9% |
| `BR_fixed` `CZ_match` | +2.050 [+1.546, +2.608] | +1.901 [+1.521, +2.321] | +1.895 [+1.524, +2.301] | +0.006 [−0.037, +0.060] | −0.149 [−0.411, +0.137] | 92.7% |
| `BR_fixed` `C_no_time` | +1.858 [+1.548, +2.195] | +1.731 [+1.541, +1.947] | +1.726 [+1.545, +1.926] | +0.005 [−0.033, +0.048] | −0.127 [−0.333, +0.088] | 93.2% |
| `BR_fixed` `CZ_no_time` | +1.611 [+1.069, +2.237] | +1.877 [+1.471, +2.335] | +1.874 [+1.472, +2.316] | +0.004 [−0.031, +0.051] | +0.267 [+0.005, +0.531] | 116.6% |
| `BR_fixed` `PhaseNet_full` | +2.261 [+1.631, +2.944] | +2.666 [+2.137, +3.285] | +2.658 [+2.142, +3.270] | +0.009 [−0.058, +0.082] | +0.406 [+0.193, +0.644] | 117.9% |
| `BR_fixed` `PhaseNet_restricted` | +2.260 [+1.631, +2.944] | +2.665 [+2.136, +3.284] | +2.657 [+2.140, +3.268] | +0.009 [−0.058, +0.082] | +0.405 [+0.193, +0.643] | 117.9% |
| `BR_fixed` `PhaseNet_250` | +2.258 [+1.638, +2.926] | +2.655 [+2.128, +3.271] | +2.646 [+2.133, +3.253] | +0.009 [−0.058, +0.082] | +0.397 [+0.183, +0.635] | 117.6% |
| `BR_fixed` Dynamic PhaseNet (`restricted`) | +3.214 [+2.548, +3.987] | +3.026 [+2.506, +3.632] | +3.018 [+2.510, +3.601] | +0.008 [−0.060, +0.087] | −0.188 [−0.413, +0.015] | 94.2% |
| `BR_dense` `CZ` (`CZ40`) | +0.674 [+0.351, +0.978] | +0.846 [+0.777, +0.915] | +1.370 [+1.078, +1.635] | −0.524 [−0.786, −0.196] | +0.173 [−0.116, +0.456] | 125.6% |
| `BR_dense` `C` (`C40`) | +0.220 [−0.007, +0.460] | +0.908 [+0.848, +0.965] | +1.263 [+1.107, +1.411] | −0.354 [−0.475, −0.208] | +0.688 [+0.461, +0.897] | 413.1% |
| `BR_dense` `Z` (`Z40`) | +0.368 [−0.002, +0.691] | +0.978 [+0.864, +1.098] | +1.509 [+1.281, +1.751] | −0.531 [−0.665, −0.396] | +0.610 [+0.280, +0.941] | 265.5% |
| `BR_dense` Dynamic PhaseNet (`restricted`) | +1.662 [+1.220, +2.138] | +1.506 [+1.263, +1.776] | +2.190 [+1.835, +2.583] | −0.684 [−0.814, −0.566] | −0.156 [−0.415, +0.093] | 90.6% |

*Note.* All intervals use the unified 10,000-draw fixed-base-weight crossed schedule (canonical BR seed 2026121702; `br_marginal_geometry_10k.csv`). For each draw, the marginal risk uses that draw's weights for picks and references. Fixed-grid gains for A and B were 2.591 and 2.549 s for CZ, 1.502 and 1.907 s for static PhaseNet, and 1.650 and 1.462 s for dynamic PhaseNet. Dense dynamic gains were 1.800 and 1.644 s. Archived keys `CZ_static` and `CZ_match` denote Full CZ (matched session) and CZ, interior-augmented B (halved edge weight), respectively.

### Table S5.3 Exact $\Delta M = \Delta S - \Delta G$ decomposition across `CRLBD_B`, `CRLBD_A`, `CEED`, and `PNSN` (s)

| Panel | Model | $\Delta M$ [CI] | $\Delta S$ | $\Delta G$ |
|---|---|---|---:|---:|
| `CRLBD_B` | `CZ` / `C` / `Z` | −0.540 [−0.663, −0.415] / −0.630 [−0.780, −0.494] / −0.493 [−0.617, −0.372] | +0.261 / +0.381 / +0.276 | +0.800 / +1.011 / +0.769 |
| `CRLBD_B` | `CZ_static` / `CZ_match` | −0.562 [−0.692, −0.437] / −0.575 [−0.709, −0.449] | +0.262 / +0.268 | +0.824 / +0.843 |
| `CRLBD_B` | `C_no_time` / `CZ_no_time` | −0.617 [−0.763, −0.478] / −0.408 [−0.519, −0.303] | +0.397 / +0.246 | +1.014 / +0.653 |
| `CRLBD_B` | `PhaseNet_full` / `PhaseNet_restricted` / `PhaseNet_250` | −0.498 [−0.613, −0.396] / −0.499 [−0.612, −0.397] / −0.501 [−0.614, −0.400] | +0.319 / +0.320 / +0.322 | +0.817 / +0.819 / +0.823 |
| `CRLBD_B` | Dynamic PhaseNet (restricted) | −0.506 [−0.622, −0.401] | +0.317 | +0.823 |
| `CRLBD_A` | `CZ` / `C` / `Z` / `PhaseNet_full` / Dynamic PN | +0.033 / +0.074 / +0.048 / +0.077 / +0.050 | +0.039 / +0.070 / +0.046 / +0.049 / +0.039 | +0.005 / −0.004 / −0.002 / −0.028 / −0.011 |
| `CEED` | `CZ` / `C` / `Z` | −0.837 [−0.952, −0.720] / −0.138 [−0.218, −0.060] / −0.728 [−0.828, −0.632] | +0.316 / +0.382 / +0.287 | +1.153 / +0.520 / +1.015 |
| `CEED` | `CZ_static` / `CZ_match` / `CZ_no_time` | −0.805 / −0.792 / −0.601 | +0.328 / +0.311 / +0.264 | +1.133 / +1.103 / +0.864 |
| `CEED` | Earlier `C_no_time` / Dynamic PhaseNet | +0.4545 [+0.349, +0.558] / −0.395 [−0.487, −0.301] | +0.457 / +0.403 | +0.002 / +0.798 |
| `PNSN` | `CZ` / `C` / `Z` | −0.621 [−0.769, −0.504] / −0.367 [−0.513, −0.249] / −0.535 [−0.680, −0.418] | +0.096 / +0.350 / +0.196 | +0.717 / +0.717 / +0.731 |
| `PNSN` | `CZ_static` / `CZ_match` / `C_no_time` / `CZ_no_time` / Dynamic PN | −0.464 / −0.500 / −0.397 / −0.405 / −0.334 | +0.235 / +0.201 / +0.331 / +0.209 / +0.382 | +0.699 / +0.701 / +0.728 / +0.614 / +0.716 |

*Note.* All 95% intervals use the unified 10,000-draw fixed-base-weight crossed schedule (canonical PCG64 seeds 2026121701 for CRLBD, 2026121703 for CEED, and 2026121704 for PNSN; `table_s5_3_unified_10k.csv`). The earlier conventional fit without time differs from the matched C session in Table S5.7. Complete CRLBD contrasts for both PhaseNet decoders and the matched-session analyses appear in `crossed_results.csv` (Online Resource 3). Archived keys `CZ_static` and `CZ_match` denote Full CZ (matched session) and CZ, interior-augmented B (halved edge weight), respectively.

### Table S5.4 Predicted pick position distributions showing edge avoidance versus constant collapse

| Panel | Model and arm | SD (s) | Mean $\lvert p - 15\rvert$ (s) | Interior $[3, 27)$ (%) | Central $[10, 20)$ (%) | Leading $<3$ (%) | Trailing $\ge 27$ (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `BR_fixed` | Observed truth | 8.605 | 7.434 | 80.16 | 33.91 | 10.06 | 9.78 |
| `BR_fixed` | `CZ` A / B | 8.152 / 10.078 | 7.409 / 9.844 | 98.26 / 55.54 | 28.97 / 21.46 | 0.98 / 9.44 | 0.76 / 35.02 |
| `BR_fixed` | `C` A / B | 7.313 / 9.584 | 6.717 / 9.099 | 98.90 / 63.21 | 36.36 / 25.64 | 0.21 / 7.32 | 0.89 / 29.48 |
| `BR_fixed` | `Z` A / B | 7.679 / 10.185 | 6.822 / 9.744 | 98.14 / 55.46 | 35.40 / 21.97 | 1.11 / 10.51 | 0.75 / 34.02 |
| `BR_fixed` | `PhaseNet_full` A / B | 6.320 / 8.457 | 6.168 / 10.304 | 99.62 / 49.99 | 40.27 / 19.48 | 0.12 / 3.28 | 0.26 / 46.73 |
| `BR_fixed` | Dynamic PhaseNet A / B | 6.523 / 8.392 | 6.872 / 11.352 | 99.83 / 37.64 | 33.15 / 15.37 | 0.07 / 3.42 | 0.11 / 58.94 |
| `BR_fixed` | Pretrained PN orig / INST | 10.026 / 9.968 | 9.209 / 9.832 | 61.77 / 54.19 | 23.73 / 23.40 | 12.34 / 7.07 | 25.89 / 38.74 |
| `BR_dense` | Observed truth | 10.650 | 10.078 | 57.90 | 15.79 | 13.15 | 28.95 |
| `BR_dense` | `CZ` A / B | 8.519 / 10.083 | 8.050 / 10.821 | 97.47 / 46.98 | 23.73 / 14.86 | 1.15 / 9.12 | 1.38 / 43.90 |
| `BR_dense` | Dynamic PhaseNet A / B | 6.577 / 8.079 | 7.456 / 12.045 | 99.65 / 31.26 | 27.79 / 10.91 | 0.05 / 3.56 | 0.29 / 65.19 |
| `CRLBD_B` | Observed truth | 8.548 | 7.388 | 80.82 | 34.76 | 9.26 | 9.91 |
| `CRLBD_B` | `CZ` A / B | 8.063 / 8.541 | 7.004 / 7.377 | 88.91 / 80.85 | 36.39 / 35.23 | — | 3.62 / 9.91 |
| `CEED` | Observed truth | 8.485 | 7.431 | 78.25 | 46.69 | 6.21 | 15.53 |
| `CEED` | `CZ` A / B | 7.933 / 8.578 | 6.908 / 7.572 | 90.95 / 77.66 | 46.96 / 44.72 | — | 6.04 / 16.03 |
| `PNSN` | Observed truth | 6.697 | 8.565 | 84.99 | 2.66 | 5.56 | 9.45 |
| `PNSN` | `CZ` A / B | 6.678 / 6.993 | 8.009 / 8.529 | 94.08 / 83.28 | 6.83 / 5.58 | — | 3.01 / 11.01 |

*Note.* Observed-truth segment shares for `BR_dense` (`13.15%` leading, `57.90%` interior, `28.95%` trailing) are binned on realized 100 Hz sample-rounded arrival times (`p_rel_ns`, where $\pm 5\text{ ms}$ rounding splits nominal `3.0 s` and `27.0 s` targets across the `3 s` and `27 s` boundaries), whereas Online Resource 4 (Table S4.2) and main-text Section 4.3 / Fig. 5a–b group `BR_dense` by nominal target offsets (`10.53%` leading, `57.91%` interior, `31.56%` trailing).

## 3. Probability thresholds and timing

We read the earliest full-window P maximum and its probability for each window, strategy and seed. We compared the saved single-precision value with each threshold in the same precision. For seed $k$, let $D_k$ be the weight of accepted picks, $U_k$ the weight accepted within 0.5 s and $A_k$ the weighted sum of absolute errors on accepted picks. Detection and unconditional success are the means of $D_k$ and $U_k$. The conditional hit rate is $\sum_k U_k / \sum_k D_k$. Conditional MAE is the mean of the three ratios $A_k/D_k$. This mean requires a detection in every seed. Conditional medians and Q95 pool detected-window errors across seeds at equal-seed normalized weights $w_i / (3 D_k)$ (Table S3.4). All windows contained a reference arrival.

Table S5.5 gives both training regimes at all 14 thresholds on 11,640 BR windows. For static PhaseNet, B gave higher detection and unconditional success, a lower conditional hit rate and higher conditional MAE at each of the 12 thresholds through 0.70. Under the unified 10,000-draw fixed-base crossed schedule (`br_14threshold_10k_crossed.csv`), detection intervals were positive through 0.70 and unconditional success intervals through 0.60, where the success interval was [+0.13, +0.86] percentage points. At 0.30, the conditional hit difference was −5.42 [−13.97, +0.09] percentage points. Its interval at 0.15 lay below zero ([−10.53, −0.04] percentage points), whereas the interval at 0.45 spanned zero ([−23.92, +0.08] percentage points). Conditional MAE intervals included zero at 0.40 ([−0.018, +2.586] s), 0.45 ([−0.254, +2.882] s), and 0.70 ([−0.271, +10.304] s).

For dynamic PhaseNet the four directions coincided at 0.10, 0.15, and 0.70. At 0.30, B minus A was +0.84 [−1.40, +2.63] percentage points for detection, −0.21 [−1.00, +0.42] for unconditional success, and −6.71 [−16.19, −0.34] for conditional hit rate. The conditional MAE difference was +2.429 s [+1.430, +3.694]. At 0.60, B had a higher conditional hit rate (67.11% versus 66.52%). Only the conditional metrics use detections as their denominator. The fixed-grid pairing gains in Table S5.2 use forced picks, with $\Delta G$ of +0.405 s for static and −0.188 s for dynamic PhaseNet.

For static PhaseNet at 0.30 the interior contributed 9,305 windows. Here the conditional hit rates for A and B were 50.97% and 42.43%, and the conditional MAEs were 2.078 and 3.663 s. B had higher conditional hit rates at the leading edge (10.80% to 35.95%, 1,204 windows) and the trailing edge (26.07% to 50.48%, 1,131 windows).

**Matched-detection-rate operating curves on BR fixed windows.** Because fixed-$\tau$ comparisons mix probability calibration differences with pick quality, we also compared A and B at matched detection rates using both closely matched discrete pairs from the 14-threshold grid (`br_matched_detection_pairs_10k.csv`, 17 pairs) and exact quantile-matched continuous curves across 18 detection levels from $D = 2\%$ to $50\%$ (`br_matched_detection_continuous_10k.csv`, setting each arm’s threshold to the upper $D$-quantile of its three-seed event-weighted peak P probabilities with weights $w_i/3$; 10,000 fixed-base crossed draws). For static PhaseNet, unconditional 0.5 s success and conditional 0.5 s hit rate cross near $D \approx 7.0\%$ (at $D = 7.0\%$, $\Delta$ success = −0.01 percentage points [−0.64, +0.56], $\Delta$ conditional hit = −0.05 percentage points). Above $D \approx 7\%$, static B leads static A in both unconditional success and conditional hit rate at matched detection (for example, discrete `A@0.10` [34.06%] versus `B@0.15` [34.51%]: success 7.84% versus 9.02%, $\Delta = +1.18$ percentage points [+0.07, +2.57]; conditional hit 23.01% versus 26.14%, +3.13 percentage points [−2.40, +6.02]; exact $D = 34.0\%$: +1.15 percentage points [+0.06, +2.53] in success and +3.39 percentage points [−2.17, +6.33] in hit rate; exact $D = 50.0\%$: +1.24 percentage points [+0.04, +2.71] in success), while static B’s conditional MAE remains higher at all 18 levels (+0.295 to +1.785 s; +1.274 s [+0.553, +2.566] for `A@0.10` vs `B@0.15` and +1.213 s [+0.500, +2.488] at $D = 34.0\%$). Only below $D \le 6\%$ (`A@0.40` [4.54%] vs `B@0.50` [4.22%]: success 2.65% vs 2.35%, conditional hit 58.39% vs 55.75%, conditional MAE 1.800 vs 2.611 s) does static A lead on all three metrics. For dynamic PhaseNet, A leads B on all three metrics across the entire 2%–50% range: at matched `A@0.40` vs `B@0.40` (both 4.83% detection), B minus A is −0.19 percentage points [−0.82, +0.31] in success, −3.92 percentage points [−15.00, +3.47] in conditional hit rate and +1.813 s [+0.824, +3.526] in conditional MAE; at $D = 34.0\%$ the gaps reach −1.09 percentage points [−2.44, +0.15], −3.20 percentage points [−9.22, +0.93] and +3.644 s [+2.087, +5.625]; at $D = 50.0\%$ they reach −1.35 percentage points [−2.53, −0.14], −2.71 percentage points [−7.44, +0.62] and +3.707 s [+2.155, +5.615] (Table S5.5c; Fig. 6c).

At 0.80, static A detected four arrivals in two seeds, none within 0.5 s. Static B detected 28 in three seeds. Its unconditional success rate was 0.004%, its conditional hit rate 6.84% and the mean of its seed-specific hit rates 3.76%. Its conditional MAE was 9.944 s. Pooling the detected weights across active seeds instead gives 2.449 s for A and 9.311 s for B. At 0.90, A detected nothing and B detected two arrivals in one seed. Neither was within tolerance. The single active seed gave 17.433 s MAE.

Dynamic A and B had five and seven detections at 0.80, distributed over all three seeds. Neither had a success within 0.5 s. Of 10,000 draws, 6,263 gave a paired conditional hit rate and 1,828 gave a paired conditional MAE. At 0.90 neither strategy detected an arrival. A dash denotes an undefined quantity. Zero denotes an observed rate of zero.

The original E5 decoder summary at 0.30 pooled errors and detected weights, $\sum_k A_k/\sum_k D_k$. For static A and B this gave 2.513 and 3.685 s; for dynamic A and B it gave 2.297 and 4.896 s. Table S5.5 gives each seed equal weight. The two calculations use the same picks (`BR_E5_threshold030_estimand_comparison.csv`).

For static PhaseNet, B had higher detection and unconditional success at all 14 thresholds on CEED, PNSN and expanded CRLBD (Table S5.6). At the highest threshold there were no static A detections in the trailing segment of expanded CRLBD. All timing scores in this section refer to windows containing P. Continuous-stream precision additionally depends on detections in windows without a reference arrival.

### Table S5.5 Detection, timing and matched-detection-rate operating points on the fixed BR grid

*(a) Static PhaseNet*

| $\tau$ | Detection (%) | Success (%) | Hit among detections (%) | Conditional MAE (s) | Detections (active seeds) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 58.39 / 77.98 | 9.49 / 11.76 | 16.25 / 15.08 | 6.393 / 9.212 | 20,360 (3) / 27,742 (3) |
| 0.10 | 34.06 / 51.63 | 7.84 / 10.24 | 23.01 / 19.83 | 5.285 / 7.931 | 12,285 (3) / 18,877 (3) |
| 0.15 | 22.16 / 34.51 | 6.66 / 9.02 | 30.07 / 26.14 | 4.297 / 6.559 | 8,258 (3) / 13,032 (3) |
| 0.20 | 15.72 / 24.28 | 5.79 / 7.89 | 36.83 / 32.47 | 3.541 / 5.431 | 5,951 (3) / 9,436 (3) |
| 0.25 | 11.56 / 18.09 | 4.91 / 6.80 | 42.45 / 37.58 | 3.031 / 4.523 | 4,400 (3) / 7,157 (3) |
| 0.30 | 8.53 / 13.43 | 4.11 / 5.74 | 48.15 / 42.73 | 2.530 / 3.751 | 3,312 (3) / 5,446 (3) |
| 0.35 | 6.21 / 10.34 | 3.33 / 4.90 | 53.62 / 47.36 | 2.086 / 3.142 | 2,442 (3) / 4,265 (3) |
| 0.40 | 4.54 / 7.76 | 2.65 / 3.95 | 58.39 / 50.91 | 1.800 / 2.732 | 1,756 (3) / 3,244 (3) |
| 0.45 | 3.21 / 5.82 | 1.98 / 3.07 | 61.62 / 52.72 | 1.649 / 2.599 | 1,213 (3) / 2,446 (3) |
| 0.50 | 2.17 / 4.22 | 1.37 / 2.35 | 63.21 / 55.75 | 1.222 / 2.611 | 812 (3) / 1,770 (3) |
| 0.60 | 0.77 / 1.68 | 0.495 / 0.92 | 64.34 / 55.08 | 0.841 / 2.959 | 304 (3) / 714 (3) |
| 0.70 | 0.137 / 0.398 | 0.054 / 0.135 | 39.73 / 33.81 | 1.227 / 4.650 | 59 (3) / 169 (3) |
| 0.80 | 0.008 / 0.054 | 0.000 / 0.004 | 0.000 / 6.84 | — / 9.944 | 4 (2) / 28 (3) |
| 0.90 | 0.000 / 0.003 | 0.000 / 0.000 | — / 0.000 | — / — | 0 (0) / 2 (1) |

*(b) Dynamic PhaseNet*

| $\tau$ | Detection (%) | Success (%) | Hit among detections (%) | Conditional MAE (s) | Detections (active seeds) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 55.24 / 77.66 | 10.40 / 10.29 | 18.82 / 13.24 | 6.302 / 10.672 | 19,611 (3) / 27,522 (3) |
| 0.10 | 30.73 / 47.69 | 8.39 / 8.59 | 27.31 / 18.01 | 4.858 / 9.673 | 11,333 (3) / 17,317 (3) |
| 0.15 | 20.63 / 29.49 | 7.06 / 7.16 | 34.24 / 24.30 | 3.948 / 8.309 | 7,824 (3) / 10,890 (3) |
| 0.20 | 15.22 / 19.21 | 6.20 / 5.98 | 40.75 / 31.15 | 3.210 / 6.872 | 5,876 (3) / 7,205 (3) |
| 0.25 | 11.44 / 13.19 | 5.34 / 5.09 | 46.72 / 38.60 | 2.715 / 5.513 | 4,510 (3) / 5,022 (3) |
| 0.30 | 8.76 / 9.60 | 4.48 / 4.27 | 51.15 / 44.44 | 2.280 / 4.709 | 3,451 (3) / 3,648 (3) |
| 0.35 | 6.70 / 6.89 | 3.67 / 3.51 | 54.85 / 50.99 | 1.789 / 3.911 | 2,614 (3) / 2,611 (3) |
| 0.40 | 4.83 / 4.83 | 2.90 / 2.71 | 60.06 / 56.14 | 1.501 / 3.315 | 1,861 (3) / 1,827 (3) |
| 0.45 | 3.29 / 3.23 | 2.17 / 2.02 | 66.01 / 62.55 | 1.347 / 2.540 | 1,286 (3) / 1,236 (3) |
| 0.50 | 2.20 / 2.22 | 1.49 / 1.41 | 67.74 / 63.47 | 1.276 / 2.381 | 846 (3) / 865 (3) |
| 0.60 | 0.73 / 0.83 | 0.483 / 0.56 | 66.52 / 67.11 | 1.052 / 1.853 | 288 (3) / 329 (3) |
| 0.70 | 0.157 / 0.204 | 0.077 / 0.092 | 48.90 / 45.30 | 1.070 / 2.880 | 62 (3) / 84 (3) |
| 0.80 | 0.009 / 0.017 | 0.000 / 0.000 | 0.000 / 0.000 | 1.802 / 4.799 | 5 (3) / 7 (3) |
| 0.90 | 0.000 / 0.000 | 0.000 / 0.000 | — / — | — / — | 0 (0) / 0 (0) |

*(c) Matched-detection-rate operating points on BR fixed windows (10,000 crossed draws)*

| Regime and match | Detection (%) A / B | Success (%) A / B | $\Delta$ success [95% interval] (pp) | Cond. hit (%) A / B | Cond. MAE (s) A / B ($\Delta$) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static: A@0.10 vs B@0.15 | 34.06 / 34.51 | 7.84 / 9.02 | +1.18 [+0.07, +2.57] | 23.01 / 26.14 | 5.285 / 6.559 (+1.274) |
| Static: A@0.40 vs B@0.50 | 4.54 / 4.22 | 2.65 / 2.35 | −0.30 [−1.11, +0.24] | 58.39 / 55.75 | 1.800 / 2.611 (+0.810) |
| Dynamic: A@0.40 vs B@0.40 | 4.83 / 4.83 | 2.90 / 2.71 | −0.19 [−0.82, +0.31] | 60.06 / 56.14 | 1.501 / 3.315 (+1.813) |
| Dynamic: A@0.45 vs B@0.45 | 3.29 / 3.23 | 2.17 / 2.02 | −0.15 [−0.72, +0.33] | 66.01 / 62.55 | 1.347 / 2.540 (+1.193) |
| Static (exact $D = 4.5\%$) | 4.51 / 4.50 | 2.64 / 2.48 | −0.15 [−0.96, +0.44] | 58.47 / 55.13 | 1.806 / 2.599 (+0.793) |
| Static (exact $D = 7.0\%$) | 7.00 / 7.00 | 3.61 / 3.61 | −0.01 [−0.64, +0.56] | 51.59 / 51.54 | 2.258 / 2.670 (+0.412) |
| Static (exact $D = 20.0\%$) | 20.01 / 20.00 | 6.44 / 7.20 | +0.76 [−0.06, +1.84] | 32.20 / 36.02 | 4.076 / 4.849 (+0.773) |
| Static (exact $D = 34.0\%$) | 34.00 / 34.00 | 7.84 / 8.99 | +1.15 [+0.06, +2.53] | 23.05 / 26.44 | 5.284 / 6.498 (+1.213) |
| Static (exact $D = 50.0\%$) | 50.00 / 50.00 | 8.92 / 10.16 | +1.24 [+0.04, +2.71] | 17.84 / 20.31 | 6.093 / 7.819 (+1.726) |
| Dynamic (exact $D = 4.83\%$) | 4.83 / 4.83 | 2.90 / 2.71 | −0.19 [−0.82, +0.31] | 60.01 / 56.14 | 1.504 / 3.315 (+1.810) |
| Dynamic (exact $D = 20.0\%$) | 20.00 / 20.00 | 6.99 / 6.09 | −0.90 [−2.13, +0.06] | 34.93 / 30.42 | 3.891 / 6.958 (+3.067) |
| Dynamic (exact $D = 34.0\%$) | 34.00 / 34.00 | 8.66 / 7.57 | −1.09 [−2.44, +0.15] | 25.46 / 22.26 | 5.155 / 8.799 (+3.644) |
| Dynamic (exact $D = 50.0\%$) | 50.00 / 50.00 | 10.08 / 8.73 | −1.35 [−2.53, −0.14] | 20.17 / 17.46 | 6.062 / 9.769 (+3.707) |

*Note.* Entries are A / B. Detection and unconditional success use all eligible windows. Conditional hit rate uses the ratio of the two means. Conditional MAE gives equal weight to each of the three seed-specific means. In parts (a)–(b), counts sum the three seeds; parentheses give the number with at least one detection. Rates use event-equal weights. `br_14threshold_10k_crossed.csv` provides the unified 10,000-draw fixed-base crossed limits (PCG64 seed 2026121702) for parts (a)–(b). Part (c) summarizes discrete matched-detection threshold pairs (`br_matched_detection_pairs_10k.csv`) and exact quantile-matched operating levels (`br_matched_detection_continuous_10k.csv`) on the same 10,000-draw schedule; $\Delta$ denotes B minus A (pp = percentage points). A draw enters a contrast only when both arms supply all required denominators. At 0.70, 9,315 static and 9,172 dynamic draws of 10,000 supplied both conditional MAEs.

### Table S5.6 Static PhaseNet on CEED, PNSN and the two CRLBD panels

| Panel (windows) | $\Delta$ Det across `0.05–0.90` | $\Delta$ Succ $\le 0.5\text{ s}$ across `0.05–0.90` | $\Delta$ Cond. hit crossover | $\Delta$ Cond. MAE crossover | Key $\tau = 0.30$ contrasts ($\Delta$ Det / Succ / Cond. MAE) |
|---|---|---|---|---|---|
| CEED (141,842) | B 14/14 (+1.32 to +14.78 pp) | B 14/14 (+1.29 to +14.37 pp) | B 0.05–0.60; A 0.70–0.90 | B 0.05–0.50; A 0.60–0.90 | +12.50 pp / +13.22 pp / −0.038 s |
| PNSN (71,508) | B 14/14 (+1.20 to +10.16 pp) | B 14/14 (+1.17 to +10.04 pp) | B 0.05–0.50; A 0.60–0.90 | B 0.05–0.30 and 0.90; A 0.35–0.80 | +9.75 pp / +9.99 pp / −0.004 s |
| `CRLBD_A` (7,979) | B 0.05–0.60 and 0.90; A 0.70–0.80 | A 0.05–0.45 and 0.70–0.80; B 0.50–0.60 and 0.90 | A 0.05–0.80 (−0.51 to −0.19 pp); B 0.90 | A 0.05–0.80 (+0.024 to +0.063 s); B 0.90 | +0.01 pp / −0.27 pp / +0.029 s |
| `CRLBD_B` (7,979) | B 14/14 | B 14/14 | B 0.05–0.70 and 0.90; A 0.80 (−0.030 pp) | B 14/14 | +11.57 pp / +12.40 pp / −0.050 s |

*Note.* Letters indicate the strategy with the higher rate or lower MAE. Differences use unrounded values; pp denotes percentage points. In both US datasets the 95% intervals for the high-threshold conditional changes favoring A included zero. The US detection and unconditional success intervals were positive at all 14 thresholds. All five panels use the unified 10,000-draw fixed-base-weight crossed schedule (95% pointwise intervals; `e3_14threshold_nonbr_unified_10k.csv` and `br_14threshold_10k_crossed.csv`).

## 4. Training-design ablations and dynamic cropping diagnostics

### 4.1 Single-session explicit-time ablation

We define $\delta_{\text{time}} = \Delta_{\text{no-time}} - \Delta_{\text{full}}$ for fits from the same session. In CEED the conventional C contrast changed by +0.582 s [+0.483, +0.682]. MAE increased by 0.698 s for B and 0.116 s for A. The interior accounted for +0.432 s [+0.353, +0.512] at 78.25% weight. The leading and trailing edges contributed +0.188 and −0.038 s (Fig. S3a).

Full C in the matched session gave −0.015 s [−0.085, +0.052]. With and without time, respectively, the three seed contrasts were −0.046 and −0.124 s, −0.135 and +0.514 s, and +0.137 and +1.311 s. Only the second changed sign. The earlier cross-session estimate was +0.592405 s. It equals the matched shift (+0.581809 s) plus the change in full C (+0.123040 s) minus the change in the reduced model (+0.112444 s).

For CRLBD the rule interaction was −0.728 s [−0.882, −0.585] with time and −0.695 s [−0.841, −0.561] without it. The paired change was +0.033 s [−0.068, +0.134]. All three seeds reversed rank across evaluation rules in both fits. The sum of the two expanded-window edge contributions moved from −0.71346 to −0.68744 s. Its reduction, 100 times one minus the reduced-to-full ratio, was 3.65% [−6.21%, +12.96%]. This calculation uses $K_L + K_T$ under expanded evaluation, distinct from the paired change $H_L + H_T$ in Eq. (3).

### Table S5.7 Single-session explicit-time ablation across five panels (MAE in s)

| Panel | Full C A / B | Full $\Delta$ [95% interval] | No time A / B | No-time $\Delta$ [95% interval] | $\delta_{\text{time}}$ [95% interval] (positive seeds) |
|---|---:|---|---:|---|---|
| `CRLBD_A` | 0.411 / 0.487 | +0.077 [+0.025, +0.147] | 0.426 / 0.504 | +0.079 [+0.028, +0.151] | +0.002 [−0.047, +0.052] (1/3) |
| `CRLBD_B` | 1.282 / 0.630 | −0.651 [−0.804, −0.507] | 1.250 / 0.634 | −0.616 [−0.760, −0.479] | +0.035 [−0.051, +0.125] (2/3) |
| `CEED` | 1.716 / 1.701 | −0.015 [−0.085, +0.052] | 1.832 / 2.399 | +0.567 [+0.447, +0.686] | +0.582 [+0.483, +0.682] (2/3) |
| `PNSN` | 1.599 / 1.227 | −0.372 [−0.524, −0.247] | 1.655 / 1.255 | −0.400 [−0.575, −0.258] | −0.028 [−0.093, +0.030] (2/3) |
| `BR_fixed` | 6.222 / 7.742 | +1.520 [+1.162, +1.915] | 6.046 / 8.242 | +2.196 [+1.838, +2.578] | +0.677 [+0.366, +0.949] (2/3) |

*Note.* All five rows use the unified 95% pointwise crossed schedule (fixed Eq. (1) base weights, 10,000 canonical draws per dataset; `unified_e8_ablation_10k.csv`). Table S5.7 uses the matched C fits throughout. The data field `H_s` stores the quantity denoted here by $\delta_{\text{time}}$.

### 4.2 Dynamic per-epoch PhaseNet cropping, expanded-B checkpoint selection, and CZ ablations

The interaction $I$ is the expanded minus restricted change in the strategy contrast. With restricted validation, static and dynamic PhaseNet gave −0.576 s [−0.706, −0.464] and −0.555 s [−0.671, −0.451]. Their difference $J = I_{\text{dynamic}} - I_{\text{static}}$ was +0.020 s [−0.070, +0.119]. Expanded validation changed 11 of 12 epochs. The interactions were then −0.383 s [−0.491, −0.295] and −0.406 s [−0.506, −0.319], with $J = -0.023$ s [−0.097, +0.060]. All intervals use 10,000 paired crossed draws. Table S5.8 gives the panel-specific contrasts, where $D$ means dynamic minus static within one evaluation rule.

In the unified single-session 40-epoch TCN suite (18 runs, 720 checkpoints; 10,000 canonical crossed draws across all five panels), full 40-epoch expanded validation changed all 18 epochs and preserved the Corinth Rift reversal across C, Z and CZ (`TCN_40ep_crossed_crlbd.csv`). The paired interaction $I$ moved from −0.653 s [−0.808, −0.511] to −0.642 s [−0.782, −0.518] for C (paired shift +0.011 s [−0.100, +0.110]; edge share 101.4%), from −0.472 s [−0.588, −0.364] to −0.298 s [−0.397, −0.209] for Z (+0.174 s [+0.078, +0.275]; edge share 100.6%) and from −0.592 s [−0.724, −0.469] to −0.350 s [−0.457, −0.255] for CZ (+0.242 s [+0.136, +0.341]; edge share 105.0%), mirroring the narrowing in both PhaseNet regimes. On the external grids (`TCN_40ep_panel_contrasts.csv`, `TCN_40ep_per_seed_contrasts.csv`), BR penalties widened for C (+1.409 to +2.208 s, shift +0.798 s [+0.554, +1.037]), Z (+1.527 to +1.842 s, +0.314 s [+0.044, +0.585]) and CZ (+1.693 to +2.901 s, +1.208 s [+0.817, +1.589]), while CZ and Z stayed negative on CEED (−0.383 s [−0.459, −0.308] and −0.247 s [−0.300, −0.196]) and PNSN (−0.262 s [−0.377, −0.167] and −0.117 s [−0.207, −0.039]), and C stayed negative on PNSN (−0.369 s [−0.508, −0.251]). Only near-boundary CEED C reversed sign, moving from −0.217 s [−0.293, −0.146] to +0.172 s [+0.096, +0.247] (paired shift +0.390 s [+0.322, +0.456]; per-seed shifts from −0.213, −0.160 and −0.279 s to +0.173, +0.300 and +0.044 s) as early-stopped A lowered CEED MAE from 1.947 to 1.589 s and the interior contribution (+0.418 s) outweighed the combined edge contribution (−0.246 s). Applying the legacy two-budget rule inside the same 18 trajectories missed all 18 full 40-epoch optima and shifted CEED C in the opposite direction to −0.394 s (`TCN_40ep_legacy_two_budget_comparison.csv`).

For matched CZ, removing time changed the interaction from −0.604 s [−0.733, −0.482] to −0.440 s [−0.548, −0.338]. The difference was +0.164 s [+0.069, +0.258]. CZ, interior-augmented B (halved edge weight; archived key `CZ_match` / `CZ_matched_count`) gave −0.601 s [−0.740, −0.469], a shift of +0.003 s [−0.061, +0.055]. That arm simultaneously increased interior-crop records (77,053 to 95,921), updates per epoch (+19.7%) and halved edge-crop weights (Online Resource 2). Its restricted contrast was positive for two seeds and −0.677 ms for the third. In BR the conditional interior difference moved from +2.606 to +2.566 s (−0.040 s [−0.257, +0.174]; 10,000 crossed draws, `cz_match_br_interior_unified_10k.csv`).

In CEED, PNSN and BR, respectively, the changes from the baseline to the matched full-feature fit were +0.123, −0.004 and −0.142 s for C and +0.032, +0.157 and +0.274 s for CZ (`session_contrasts.csv`). The largest difference between the displayed Table 3 entries is +0.275 s; the unrounded change is +0.274410 s.

### Table S5.8 Dynamic PhaseNet interactions, expanded-B checkpoint selection, and CZ ablations ($\Delta$ in s)

| Comparison | `CRLBD_A` | `CRLBD_B` | `CEED` | `PNSN` | `BR_fixed` | `BR_dense` |
|---|---:|---:|---:|---:|---:|---:|
| Dynamic minus static PhaseNet, $D$ | −0.02747 | −0.00698 | +0.156 | +0.120 | +0.954 | +0.947 |
| Static PhaseNet (expanded-B 40-ep. selection) | +0.050 | −0.332 | — | — | +2.431 | — |
| Dynamic PhaseNet (expanded-B 40-ep. selection) | +0.026 | −0.380 | — | — | +2.930 | — |
| Full CZ (matched session; `CZ_static`) | +0.042 | −0.562 | −0.805 | −0.464 | +2.043 | — |
| CZ without time (`CZ_no_time`) | +0.032 | −0.408 | −0.601 | −0.405 | +1.611 | — |
| CZ, interior-augmented B (halved edge weight; `CZ_match`) | +0.026 | −0.575 | −0.792 | −0.500 | +2.050 | — |
| C (40-ep. session, restricted-A ref.) | +0.062 | −0.592 | −0.217 | −0.354 | +1.409 | — |
| C (40-ep. session, expanded-B 40-ep.) | +0.050 | −0.592 | +0.172 | −0.369 | +2.208 | — |
| Z (40-ep. session, restricted-A ref.) | +0.046 | −0.426 | −0.651 | −0.405 | +1.527 | — |
| Z (40-ep. session, expanded-B 40-ep.) | +0.024 | −0.274 | −0.247 | −0.117 | +1.842 | — |
| CZ (40-ep. session, restricted-A ref.) | +0.036 | −0.556 | −0.824 | −0.490 | +1.693 | — |
| CZ (40-ep. session, expanded-B 40-ep.) | +0.030 | −0.321 | −0.383 | −0.262 | +2.901 | — |
| C (legacy 2-budget baseline check, 9 checkpoints) | +0.074 | −0.639 | — | — | +1.905 | — |
| CZ (legacy 2-budget baseline check, 10 checkpoints) | +0.043 | −0.506 | — | — | +1.885 | — |

## 5. Supplementary figure descriptions

- **Fig. S3** gives the matched C shifts for CEED and BR and the PhaseNet differences by selection rule. Expanded-validation bars refer to dynamic PhaseNet on the three panels evaluated under both rules.
- **Fig. S4** gives detection and conditional MAE for static PhaseNet in CEED and PNSN.

## 6. Accompanying CSV table directory

- `E1_oracle_constant_reference.csv`, `E1_AB_decomposition.csv`, `E1_position_distribution.csv`, `br_marginal_geometry_10k.csv`, `table_s5_3_unified_10k.csv`, and `phasenet_gap_closures.json`: constants, positions, pairing gains, and unified 10,000-draw marginal-geometry intervals (Tables S5.2–S5.3).
- `BR_static_dynamic_14threshold_main.csv`, `BR_static_dynamic_14threshold_per_seed.csv`, `BR_static_dynamic_14threshold_summary.csv`, `br_14threshold_10k_crossed.csv`, and `e3_14threshold_nonbr_unified_10k.csv`: whole-grid, per-seed, and segment estimates with unified 10,000-draw fixed-base crossed limits across all five panels.
- `br_matched_detection_pairs_10k.csv`, `br_matched_detection_pairs_per_seed.csv` and `br_matched_detection_continuous_10k.csv`: discrete matched-detection threshold pairs (pooled and per-seed) and continuous 18-level quantile-matched operating curves on BR fixed windows (10,000 fixed-base crossed draws).
- `E3_multithreshold_summary.csv` and `E3_multithreshold_bootstrap.csv`: static PhaseNet on five panels. `E5_static_dynamic_interactions.csv` and `E5_bootstrap_results.csv` retain the original decoder and pooled-ratio results. Table S5.5 uses the equal-seed conditional MAE.
- `unified_e8_ablation_10k.csv`, `cz_match_br_interior_unified_10k.csv`, `E8_same_platform_ablation.csv`, `session_contrasts.csv`, `expanded_validation_selection.csv`, `TCN_40ep_panel_contrasts.csv`, `TCN_40ep_crossed_crlbd.csv`, `TCN_40ep_per_seed_contrasts.csv` and `TCN_40ep_legacy_two_budget_comparison.csv`: unified 10,000-draw matched C comparisons, historical limits, session differences, legacy two-budget TCN selection and full 40-epoch symmetric TCN expanded-validation contrasts, crossed interactions, per-seed breakdowns and two-budget diagnostics. See Online Resource 3 for the 95% crossed CRLBD limits.

![Fig. S3](figures/FigS3.png)

**Fig. S3** Training comparisons. **(a)** Change in the C contrast after removing time coordinates, $\delta_{\text{time}} = \Delta_{\text{no-time}} - \Delta_{\text{full}}$. Bars give the total and the three additive terms for CEED and BR. **(b)** Static and dynamic PhaseNet with restricted validation. Hatched bars give dynamic PhaseNet with expanded validation on restricted CRLBD, expanded CRLBD and BR fixed windows.

![Fig. S4](figures/FigS4.png)

**Fig. S4** Static PhaseNet at 14 thresholds. **(a, b)** Detection in CEED (141,842 windows) and PNSN (71,508 windows). **(c, d)** Conditional MAE on the same grids. Table S5.6 summarizes the directions. `E3_multithreshold_summary.csv` gives the individual rates.
