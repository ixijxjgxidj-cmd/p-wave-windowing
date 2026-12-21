# Online Resource 3: Paired MAE contrasts and uncertainty

`crossed_results.csv` contains the paired changes in Section 4.1. `holm_126_family.csv` contains one row per distinct test. `paired.csv` retains all 144 original rows, including unsupported segments and duplicate labels.

## 1. Scoring conventions, arrival bins, and weighting

Strategy A restricts training P arrivals to $[3, 27)\text{ s}$, whereas Strategy B expands them across $[0.07, 29.93]\text{ s}$. Model inputs include conventional features (C), frozen SeisLM-base representations (Z), fused features (CZ), static PhaseNet, and dynamic per-epoch PhaseNet. All paired comparisons score Strategies A and B on identical windows. Metrics average per-seed errors equally across seeds `20261106`, `20261107`, and `20261108`. Contrasts follow $\Delta = \text{MAE}(B) - \text{MAE}(A)$ in seconds. Negative values favor Strategy B for timing errors, whereas positive values favor Strategy B for hit, detection, and success rates.

Within each evaluation panel, hierarchical event-equal weights assign $w_i = 1 / (E R_e W_{er})$ to window $i$ of record $r$ from earthquake $e$. Every earthquake therefore receives equal weight regardless of station count or dual-window repetition. Reference arrivals fall into six bins: leading edge $[0.07, 3)\text{ s}$, trailing edge $[27, 29.93]\text{ s}$, and four interior intervals. The interior bins span $[3, 4)$, $[4, 8)$, $[8, 12)$, and $[12, 27)\text{ s}$. Conditional bin metrics recompute hierarchical weights strictly within subset $g$. Full-sample additive contributions $K_g = \sum_{i \in g} w_i d_i$ retain original full-sample weights so $\sum_g K_g = \Delta$ exactly.

For 15 s overlapping pairs, each model's two picks map onto a common absolute time axis before taking their absolute difference per seed and averaging across seeds. California renormalizes full-sample record weights across its 70,562 complete pairs. Recomputing strict event-equal pair weights across California's 19,073 paired earthquakes shifts 40-epoch CZ $\Delta$ by only $-0.616\text{ ms}$. Brazil uses strict event-equal pair weights across its 5,792 pairs from 1,292 earthquakes.

## 2. Original comparisons and the 126-test Holm analysis

The two prespecified comparisons concerned C and CZ at 40 epochs on expanded CRLBD windows. They used 5,000 paired samples of 696 earthquakes drawn with replacement. The 1.25th and 98.75th percentiles gave Bonferroni 97.5% limits for each of the two contrasts: C −0.630 s [−0.719, −0.543] and CZ −0.540 s [−0.632, −0.456]. The original restricted-window summaries used the same levels (`pooled_results.csv`).

The later multiplicity analysis was exploratory. Its protocol defined the family after the main results were known and before the supplementary calculation (`PROTOCOL.md`; `Statistics_EN.md`). It compares B with A for C, CZ and Z at 20 and 40 epochs. Expanded CRLBD, CEED, PNSN, BR fixed and BR dense each contribute six models times four contrasts: overall, leading, interior and trailing. Restricted CRLBD contributes six overall comparisons. Its interior duplicates the overall sample and its two edges are empty. Thus $5 \times 6 \times 4 + 6 = 126$ distinct tests enter one family. PhaseNet, the change across rules, the ablations and other endpoints lie outside this family.

For each MAE contrast we tested a zero difference using the centered two-sided bootstrap (Davison and Hinkley 1997). Let $k$ count draws with $|\Delta^* - \Delta| \ge |\Delta|$. The raw probability is $(1+k)/(1+m)$, where $m$ counts valid draws. All 126 tests had $m = 10,000$. We ordered the raw probabilities from smallest to largest. At rank $j$ we multiplied the probability by $127-j$, took the running maximum and capped it at one (Holm 1979). The family-wise level was 0.05. The table gives the two MAEs, difference, pointwise interval, $m$, $k$, raw and adjusted probabilities and decision for every test.

In all, 101 of the 126 adjusted probabilities were at most 0.05. The following counts refer to that family:

- **CRLBD, overall.** All six expanded comparisons met the criterion (adjusted $p = 0.0126$ each), compared with none of the six restricted comparisons ($p = 0.3114$–0.4016). At 40 epochs the expanded pointwise 95% intervals were [−0.663, −0.415] s for CZ and [−0.780, −0.494] s for C. On restricted windows CZ gave +0.033 s [−0.001, +0.080] ($p = 0.4016$) and C gave +0.074 s [+0.024, +0.143] ($p = 0.3264$).
- **External fixed grids.** All 18 overall comparisons met the criterion. Adjusted $p$ was 0.0126 for each PNSN and BR comparison and for five CEED comparisons. It was 0.0310 for CEED C at 40 epochs. In the BR trailing segment CZ at 40 epochs gave −4.074 s [−5.859, −1.585] with adjusted $p = 0.0525$.
- **BR dense grid.** All six overall estimates were positive. Both CZ budgets had adjusted $p = 0.0126$. For C and Z the adjusted values ranged from 0.0924 to 0.4016. The table includes the remaining segment comparisons as well as these overall results.

## 3. Resampling by analysis

For crossed resampling, let $u_e$ and $v_s$ be independent Poisson(1) counts for earthquakes and stations. We shared the counts across all quantities in each paired comparison. CEED has 19,108 catalog keys in 19,087 groups at 1,098 stations. Potential aliases share an earthquake count. Only the 71,508 ground-motion windows enter the primary PNSN estimate. Including 375 voltage-channel windows changed CZ by +1.293 ms [−5.783, +5.752].

**Fixed base weights (unified primary schedule).** We formed $a_i = w_i u_e v_s$ and divided by the sum of $a_i$ over the sample. We defined the sample and calculated $R_e$ and $W_{er}$ before drawing counts. A conditional comparison starts with weights for its own subset; an additive contribution uses the full-panel denominator. For standardized estimates we normalized the draw weights within each supported bin before applying the target shares. A valid draw supplies positive mass for every required denominator and a finite contrast (for $p^*$, draws that fail to cross in $[0, 1]$ are mapped to $>100\%$ or $<0\%$ in the unconditional intervals of Table 5 and Online Resource 4). We kept the valid draws without replacing empty draws and interpolated linearly between ordered values for percentile limits.

**Historical within-earthquake normalization (archived for provenance).** Earlier US transfer scripts (`E7_phasenet_external_bootstrap.csv`, `E8_ablation_bootstrap.csv`, `E3_multithreshold_bootstrap.csv`) counted each represented record once weighted by its station multiplier, assigning window mass $u_e v_s/(D_e W_{er})$ where $D_e$ sums those counts within earthquake $e$. All primary tables and figures in this revision (Table 4, all seven rows of Fig. 3b, Tables S3.2–S3.3, and Table S5.7) have been recomputed from saved window-level predictions onto the unified 10,000-draw fixed-base-weight schedule so that every network and row shares one consistent rule.

**Reading the intervals.** The 95% limits are pointwise percentiles, conditional on the fitted checkpoints. Holm adjustment applies to the test probabilities. The principal schedules are as follows:

- **Unified 10,000 crossed draws with fixed base weights.** The 126 tests, CRLBD contrasts in Sections 4.1–4.2 and Tables S3.1–S3.2, all rows of Table 4, all seven rows of Fig. 3b, Fig. 4a, Tables S3.2, S3.3 and S5.7, BR distance–SNR groups, reweighting (including unconditional $p^*$ intervals), station omissions, and the BR matched-detection-rate curves and discrete pairs (Fig. 6c; Table S5.5c). The canonical PCG64 seeds are 2026121701 (CRLBD), 2026121702 (BR), 2026121703 (CEED) and 2026121704 (PNSN). Each within-station interval uses earthquake counts alone.
- **Retained legacy series.** The BR marginal-geometry intervals (Table S5.2), 14-threshold fixed-$\tau$ Table S5.5a–b bootstrap (`BR_threshold_intervals.csv`), overlapping-pair BR intervals (Table S4.3) and Fig. S2 retain the original 2,000 crossed draws with fixed base weights (`br_14threshold_10k_crossed.csv` additionally provides the 10,000-draw fixed-$\tau$ series on BR). The six BR C position intervals use PCG64 seeds 2026121306–2026121311.
- **Earlier CRLBD series.** `old_vs_crossed_intervals.csv` pairs the historical and current limits. `older_E5_event_paired_intervals.csv` and `older_E8_event_paired_intervals.csv` retain 5,000-draw earthquake-only results at 95% and 97.5%. The historical geometry and threshold summaries in Online Resource 5 identify their original levels. The 10,000-draw CRLBD comparisons use the same earthquake and station counts for the two evaluation windows.

**Endpoint and coverage checks.**

Alternative interval schemes (crossed multinomial, one-axis Poisson, and two-way cluster variance CGM) appear in `alternative_intervals.csv`. For California 20-epoch Z at $[27, 29.93]\text{ s}$ (23,017 windows, $\Delta = -4.571\text{ s}$), the 10,000-draw lower limit was $-4.774\text{ s}$. Independent 2,000-draw and 100,000-draw resamples yielded a lower limit of $-4.751\text{ s}$ and an interval of $[-4.769, -4.274]\text{ s}$, respectively. All four endpoint $z$ scores stayed below the 160-endpoint threshold of 3.605, attributing the gap to Monte Carlo variance.

Simulation calibration across 300 synthetic datasets on observed earthquake–station graphs (400 inner draws per replicate) assessed nominal-95% coverage. Empirical coverage reached 89.3% in California (`record_donors`), 94.7% in PNSN (`weighted_margin`), and 92.0% for BR centered feature contrasts (`centered_cells`). Conditional descriptive intervals therefore reflect cluster structure and do not guarantee exact 95% coverage on sparse-station panels.

## 4. Matched-record CRLBD interior-versus-edge decomposition (Layers 1–4)

All 7,979 held-out CRLBD records (696 earthquakes, 77 stations) pair 1-to-1 across restricted ($R$) and expanded ($E$) rules with identical event-equal weights ($w_{R,r} = w_{E,r}$). Partitioning by expanded-rule arrival segment yields 6,451 matched interior records ($E \in [3, 27)\text{ s}$; 80.82% weight). The remaining 1,528 matched edge records ($E \notin [3, 27)\text{ s}$; 19.18% weight) comprise 735 leading and 793 trailing records. Four analytical layers decompose the window-rule interaction across all eight evaluated models (Table S3.1):

1. **Interior.** A had lower MAE under both rules in all eight models and all 24 seed comparisons. After recomputing weights on the 6,451 records, the change ranged from −0.025 to +0.021 s. Each interval included zero.
2. **Edges.** For the same 1,528 records, the restricted difference ranged from +0.072 to +0.145 s and the expanded difference from −3.664 to −2.511 s. The paired change ranged from −3.572 to −2.862 s in the five primary models and from −3.810 to −2.598 s in all eight. For the 793 trailing and 735 leading records the ranges were −5.067 to −3.347 s and −2.206 to −0.398 s, respectively.
3. **Standardization.** All 12 bins contained arrivals under both rules: 518–566 records per bin under R and 504–599 under E. Bin weights ranged from 7.73% to 8.98% under R and 7.65% to 9.39% under E. Maximum multipliers were 1.090 for equal weights and 1.077 for the empirical average (effective sample sizes 4,769–4,783). The largest change from uniform standardization was 0.002524 s. Standardized interactions ranged from −0.025 to +0.022 s. All eight intervals included zero and the ranking stayed the same in all 24 seed comparisons.
4. **Full-sample decomposition.** With the full record weights, $H_L + H_I + H_T = I_{\text{all}}$ (Eq. 3). The edge share ranged from 96.33% to 102.86% across models and from 94.81% to 105.31% across individual fits. The interior share ranged from −2.86% to +3.67%. Its interval included zero for each model. Each recrop changes both arrival position and the visible signal.

### Table S3.1 Matched CRLBD comparisons and contributions to the change in ranking

| Model | Interior change [95% interval] (s) | 12-bin change (ms) | Edge change (s) | Leading (%) | Interior (%) | Trailing (%) | Both edges (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C (40 epochs) | +0.005 [−0.076, +0.081] | +2.52 | −3.572 | +31.22 | −0.68 | +69.45 | 100.68 |
| CZ (40 epochs) | +0.018 [−0.033, +0.071] | −0.58 | −2.993 | +11.55 | −2.55 | +91.00 | 102.55 |
| Z (40 epochs) | +0.021 [−0.030, +0.081] | +0.63 | −2.871 | +9.88 | −2.86 | +92.99 | 102.86 |
| Static PhaseNet | −0.025 [−0.079, +0.021] | +0.51 | −2.881 | +30.64 | +3.67 | +65.69 | 96.33 |
| Dynamic PhaseNet | −0.004 [−0.047, +0.039] | −0.68 | −2.862 | +40.10 | +0.56 | +59.33 | 99.44 |
| C (20 epochs) | −0.001 [−0.075, +0.072] | +0.80 | −3.810 | +31.16 | +0.13 | +68.71 | 99.87 |
| CZ (20 epochs) | +0.015 [−0.029, +0.062] | −0.07 | −2.806 | +7.62 | −2.40 | +94.78 | 102.40 |
| Z (20 epochs) | +0.011 [−0.044, +0.073] | +0.20 | −2.598 | +7.76 | −1.91 | +94.15 | 101.91 |

*Note.* The interior and edge columns use separate subsets (6,451 and 1,528 records). The 12-bin column is the standardized minus unstandardized interior interaction in milliseconds. The final four columns divide full-sample contributions by the interaction for all 7,979 records. The interval is pointwise, from 10,000 crossed draws. Totals use unrounded terms.

## 5. Complete static and dynamic PhaseNet external contrasts

We searched samples 7–2,993 and, separately, all 3,001 samples (Table S3.2). The largest change in the strategy contrast was 0.0022 s for dynamic PhaseNet on the fixed BR grid. Static B had lower MAE in each seed in CEED (−0.476, −0.662, −0.515 s) and PNSN (−0.366, −0.540, −0.457 s). In CEED, Q95 fell from 10.340 to 5.898 s and the forced 0.5 s hit rate rose from 78.29% to 88.94%. Errors over 5 s fell from 8.95% to 5.44%.

In PNSN, Q95 fell from 8.500 to 5.023 s and the hit rate rose from 78.30% to 86.99%. Errors over 5 s fell from 8.91% to 4.98%. The US static PhaseNet series averages the three seed-specific quantiles. The reweighted distributions in Online Resource 4 pool errors with weight $w'_i/3$ before taking quantiles.

Dynamic cropping lowered MAE for both strategies on CRLBD, CEED and PNSN. The difference narrowed from −0.551 to −0.395 s in CEED and from −0.454 to −0.334 s in PNSN. In BR it widened from +2.260 to +3.214 s on the fixed grid and from +0.715 to +1.662 s on the dense grid.

With static crops, B lowered MAE at both edges in CEED and PNSN. Interior MAE rose by 0.169 and 0.072 s, respectively (Table S3.3). In the four interior bins, in order of increasing arrival time, the differences were +0.466, +0.349, +0.250 and +0.069 s in CEED. In PNSN they were −0.150, +0.027, +0.205 and +0.076 s. At the leading edge, Q95 rose from 23.41 to 27.21 s in CEED and from 21.76 to 27.84 s in PNSN. At $\tau = 0.30$, B increased detection, unconditional success and conditional hit rate in both networks and reduced conditional MAE (Table S3.4).

### Table S3.2 Static and dynamic PhaseNet forced-pick MAE across all six panels (s)

| Panel (windows) | Decoder | Static A | Static B | Static $\Delta$ [95% interval] | Dynamic A | Dynamic B | Dynamic $\Delta$ [95% interval] |
|---|---|---:|---:|---|---:|---:|---|
| CRLBD restricted (7,979) | `[7, 2993]` | 0.267 | 0.344 | +0.077 [+0.031, +0.143] | 0.247 | 0.297 | +0.050 [+0.017, +0.092] |
| CRLBD restricted (7,979) | `[0, 3000]` | 0.267 | 0.344 | +0.077 [+0.031, +0.143] | 0.247 | 0.297 | +0.050 [+0.017, +0.092] |
| CRLBD expanded (7,979) | `[7, 2993]` | 0.899 | 0.400 | −0.499 [−0.612, −0.397] | 0.844 | 0.339 | −0.506 [−0.622, −0.401] |
| CRLBD expanded (7,979) | `[0, 3000]` | 0.898 | 0.400 | −0.498 [−0.613, −0.396] | 0.844 | 0.339 | −0.505 [−0.621, −0.401] |
| CEED fixed (141,842) | `[7, 2993]` | 1.494 | 0.944 | −0.551 [−0.635, −0.467] | 1.285 | 0.890 | −0.395 [−0.487, −0.301] |
| CEED fixed (141,842) | `[0, 3000]` | 1.496 | 0.944 | −0.552 [−0.636, −0.467] | 1.286 | 0.891 | −0.395 [−0.487, −0.301] |
| PNSN fixed (71,508) | `[7, 2993]` | 1.320 | 0.866 | −0.454 [−0.581, −0.353] | 1.100 | 0.765 | −0.334 [−0.445, −0.242] |
| PNSN fixed (71,508) | `[0, 3000]` | 1.320 | 0.866 | −0.454 [−0.580, −0.353] | 1.100 | 0.766 | −0.335 [−0.445, −0.242] |
| BR fixed (11,640) | `[7, 2993]` | 7.643 | 9.903 | +2.260 [+1.631, +2.944] | 7.842 | 11.056 | +3.214 [+2.548, +3.987] |
| BR fixed (11,640) | `[0, 3000]` | 7.643 | 9.904 | +2.261 [+1.631, +2.944] | 7.842 | 11.058 | +3.216 [+2.550, +3.989] |
| BR dense (37,715) | `[7, 2993]` | 8.822 | 9.538 | +0.715 [+0.234, +1.166] | 8.675 | 10.337 | +1.662 [+1.220, +2.138] |
| BR dense (37,715) | `[0, 3000]` | 8.822 | 9.538 | +0.716 [+0.234, +1.168] | 8.675 | 10.338 | +1.663 [+1.221, +2.138] |

*Note.* All estimates use restricted validation. Every row uses the unified 10,000-draw crossed earthquake-by-station schedule with fixed Eq. (1) base weights (`Table_S3_2_CRLBD_crossed.csv` for CRLBD; `unified_table_s3_2_10k.csv` for CEED, PNSN, BR fixed and BR dense). Brackets give 95% pointwise intervals.

### Table S3.3 Static PhaseNet segment decomposition on CEED and PNSN (primary `[7, 2993]` decoder)

| Panel | Segment (windows) | Cond. MAE A / B (s) | Cond. $\Delta$ [95% interval] (s) | Global $K_A$ / $K_B$ (s) | Additive $K_g$ (s) |
|---|---|---:|---|---:|---:|
| CEED | Leading $[0.07, 3)$ (10,764) | 5.552 / 2.697 | −2.855 [−3.137, −2.570] | 0.366 / 0.185 | −0.181 |
| CEED | Interior $[3, 27)$ (108,061) | 0.589 / 0.758 | +0.169 [+0.123, +0.218] | 0.494 / 0.620 | +0.126 |
| CEED | Trailing $[27, 29.93]$ (23,017) | 4.296 / 0.912 | −3.383 [−3.634, −3.145] | 0.634 / 0.139 | −0.496 |
| PNSN | Leading $[0.07, 3)$ (5,943) | 6.060 / 2.578 | −3.482 [−3.916, −3.073] | 0.322 / 0.128 | −0.193 |
| PNSN | Interior $[3, 27)$ (57,195) | 0.714 / 0.786 | +0.072 [+0.027, +0.115] | 0.609 / 0.681 | +0.072 |
| PNSN | Trailing $[27, 29.93]$ (8,370) | 3.934 / 0.583 | −3.351 [−3.708, −3.011] | 0.389 / 0.056 | −0.333 |

*Note.* Within each panel, the three additive contributions $K_g$ sum to overall $\Delta$ (−0.551 s in CEED; −0.454 s in PNSN). Conditional $\Delta$ intervals use the unified 10,000-draw crossed schedule with fixed Eq. (1) base weights (`unified_table_s3_3_10k.csv`).

### Table S3.4 Static PhaseNet thresholded picking on CEED and PNSN ($\tau = 0.30$ over `[0, 3000]`)

| Panel (windows) | Metric | Strategy A | Strategy B | $\Delta = B - A$ |
|---|---|---:|---:|---:|
| CEED (141,842) | Detection rate (%) | 75.87 | 88.37 | +12.50 pp |
| CEED (141,842) | Unconditional success $\le 0.5\text{ s}$ (%) | 70.51 | 83.74 | +13.22 pp |
| CEED (141,842) | Conditional hit $\le 0.5\text{ s}$ (%) | 92.94 | 94.75 | +1.82 pp |
| CEED (141,842) | Conditional MAE / MedAE / Q95 (s) | 0.479 / 0.040 / 1.382 | 0.441 / 0.034 / 0.629 | −0.038 / −0.006 / −0.753 |
| PNSN (71,508) | Detection rate (%) | 76.20 | 85.95 | +9.75 pp |
| PNSN (71,508) | Unconditional success $\le 0.5\text{ s}$ (%) | 70.84 | 80.83 | +9.99 pp |
| PNSN (71,508) | Conditional hit $\le 0.5\text{ s}$ (%) | 92.96 | 94.04 | +1.08 pp |
| PNSN (71,508) | Conditional MAE / MedAE / Q95 (s) | 0.433 / 0.050 / 1.203 | 0.429 / 0.043 / 0.927 | −0.004 / −0.007 / −0.277 |

## 6. Error decomposition above 1 s

For 40-epoch CZ on expanded CRLBD windows, the change in $\max(x-1,0)$ was −0.4795 s and the change in $\min(x,1)$ was −0.0602 s. Together they give −0.5397 s. MedAE fell from 0.090 to 0.080 s and Q95 from 4.020 to 0.880 s. On restricted windows, five of the six TCN configurations gave MedAE of 0.080 s for both strategies. In the BR fixed-grid interior the two terms were +2.056 and +0.026 s (total +2.082 s; Fig. S1). Across the BR dense grid they were +0.7102 and −0.0366 s (total +0.6736 s).

## 7. Accompanying CSV table directory

- `unified_table4_primary_10k.csv`, `unified_table_s3_2_10k.csv` and `unified_table_s3_3_10k.csv`: unified 10,000-draw fixed-base-weight crossed intervals for Table 4, Fig. 3b (primary rows), Table S3.2 (external rows) and Table S3.3.
- `paired.csv`, `by_seed.csv` and `holm_126_family.csv`: raw errors, counts, tail measures, contributions and the complete multiplicity analysis. `check.json` gives the original checksums.
- `crossed_results.csv`, `Table_S3_2_CRLBD_crossed.csv`, `per_seed_and_pooled_points.csv` and `old_vs_crossed_intervals.csv`: current CRLBD estimates and earlier intervals. The ablation labels `ablation_H_R` and `ablation_H_E` in the data correspond to $\delta_{\text{time}}$ for the restricted and expanded rules when time channels are removed.
- `E10_all_subsets_summary.csv` and `E10_full_record_additive_decomposition.csv`: matched comparisons and shares. `E7_phasenet_external_summary.csv` and `E7_phasenet_external_bootstrap.csv` retain the historical within-earthquake-normalized external static PhaseNet series. Online Resource 5 contains the joint static and dynamic estimates.
- `pooled_results.csv`, `position_results.csv`, `seed_results.csv`, `BR_C_position_seeds.csv` and `BR_arm_intervals.csv`: original timing estimates by position and seed.
- `alternative_intervals.csv`, `CEED_endpoint_check.csv` and `simulation_checks.csv`: alternative methods, the 100,000-draw check and coverage simulations.
