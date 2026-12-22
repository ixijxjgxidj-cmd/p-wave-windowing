# Online Resource 4: External benchmarks, evaluation-weight sensitivity, overlapping consistency, and BR station-level stability

This resource compares the external references, locates the BR error contributions and gives the position and station weights used in Section 4.3. Figures S1 and S2 show the distance–SNR groups and the repeated picks, respectively.

## 1. Pretrained PhaseNet external benchmarks

Two off-the-shelf PhaseNet models (Zhu and Beroza 2019) from SeisBench 0.12.3 (Woollam et al. 2022) provide deterministic external references on identical windows without retraining. They comprise PhaseNet original and PhaseNet INSTANCE (Michelini et al. 2021; Münchmeyer et al. 2022). On the native 100 Hz grid (`[7, 2993]`), overall event-equal MAE equals `0.484 s` (original) and `0.633 s` (INSTANCE) in California (CEED). Corresponding values are `0.526 s` and `0.839 s` in the Pacific Northwest (PNSN) and `6.352 s` and `7.341 s` in BR. Matched 250-candidate grid comparisons also cover CEED and BR; PNSN carries native-grid references only.

Post hoc paired contrasts compare 40-epoch fused CZ Strategy B against each deterministic PhaseNet model across 213,350 western U.S. windows (141,842 CEED, 71,508 PNSN). Four selections—all windows, `[27, 29.93]`, `[4, 8)`, and `[8, 12)` s—yield 24 paired contrasts. On the native grid, fused CZ Strategy B gives higher MAE than PhaseNet original in CEED (`+0.410 s`, 95% interval `[+0.334, +0.463] s`). It also gives higher MAE in PNSN (`+0.210 s`, `[+0.141, +0.283] s`). Against PhaseNet INSTANCE, fused CZ Strategy B incurs higher MAE in CEED (`+0.262 s`, `[+0.217, +0.316] s`) but lower MAE in PNSN (`-0.103 s`, `[-0.171, -0.034] s`). Accompanying calibration simulations use 300 outer replicates and 400 inner draws across 30 blocks in CEED and 300 in PNSN.

## 2. BR additive position contributions and distance-by-SNR stratification

On the 11,640 BR fixed windows, $K_g = \sum_{i \in g} w_i d_i$ retains the original weights and $\sum_g K_g = \Delta$. The rate $K_g/W_g$ preserves relative weights within a segment. Rebuilding the earthquake–record–window hierarchy within that segment can give a different conditional mean.

For 40-epoch fused CZ at the trailing edge `[27, 29.93]` s (`9.78%` full-sample weight), the conditional difference equals `4.083 - 8.157 = -4.074 s`. Under full-sample weights, the trailing-edge contribution equals `0.451 - 0.807 = -0.356 s`, differing from the naive product `0.0978 × -4.074 = -0.399 s`. The four interior bins (`[3, 4)`, `[4, 8)`, `[8, 12)`, `[12, 27)` s) contribute `+0.131`, `+0.578`, `+0.447`, and `+0.538 s`, summing to `+1.694 s` (`80.16%` weight). Adding the leading-edge contribution (`+0.430 s`, `10.06%` weight) and trailing contribution (`-0.356 s`) recovers the overall contrast `+1.768 s` (`7.148` to `8.916 s`). For conventional input C, leading, interior, and trailing contributions equal `+0.176`, `+1.783`, and `-0.296 s`, summing to `+1.662 s`.

The 9,305 BR fixed-grid interior windows (40-epoch CZ) are partitioned into nine groups by distance and signal quality. Groups cross three epicentral distance bands (`<=10°`, `(10°, 20°]`, `(20°, 30°]`) with three unfiltered broadband vertical SNR bands (`<0`, `[0, 6)`, `>=6 dB`). Broadband vertical SNR is computed once per demeaned continuous parent vertical trace (requested as 150 s and screened to retain at least 45 s before P, rather than truncating inside the 30 s evaluation window), comparing signal RMS over `[0, 3)` s against noise RMS over `[-5, -0.5)` s, and is sensitive to ocean microseisms. Across 10,000 crossed resamples, conditional $\Delta$ is positive in all 9 groups, with 7 of 9 unadjusted 95% intervals above zero.

The distant low-SNR group `(20°, 30°], <0 dB` (1,605 windows) gives conditional $\Delta = +2.735\text{ s}$ versus $+2.036\text{ s}$ across the other eight groups (7,700 windows). Their paired contrast is $+0.699\text{ s}$ (95% interval `[-0.014, +1.351] s`). Under full-sample weights, `(20°, 30°], <0 dB` contributes `+0.431 s` (`25.5%` of `+1.694 s`), while `(20°, 30°], [0, 6) dB` contributes `+0.525 s` (Fig. S1).

## 3. Evaluation-weight sensitivity, `S4`/`S4b` standardization, and nonlinear quantile reweighting

For $i$ in segment $g$, assign weight $w'_i = w_i q_g/W_g$. The MAE difference becomes $\Delta(q) = q_L\mu_L + q_I\mu_I + q_T\mu_T$ (Eq. 4). A segment with positive target weight needs observed support. Restricted CRLBD thus enters only schedules supported on the interior. For fixed-grid CZ in BR the rates $K_g/W_g$ were +4.278, +2.113 and −3.638 s. The corresponding conditional differences were +4.639, +2.082 and −4.074 s. Weight concentration is given by $\text{HHI} = \sum_i (w'_i)^2$ and effective sample size by $1/\text{HHI}$.

We fixed $r_L = W_L/(W_L+W_I)$ and $r_I = 1-r_L$. With $\mu_{\text{non-tail}} = r_L\mu_L+r_I\mu_I$, the crossing is $p^* = \mu_{\text{non-tail}}/(\mu_{\text{non-tail}}-\mu_T)$. In resampling draws where $\mu_{\text{non-tail}} > 0$ and $\mu_T \ge 0$, Strategy A remains favored at all trailing weights up to 100%, so no finite crossing exists in $[0, 1]$; discarding those draws biases the 97.5th percentile downward. We therefore map $(\mu_{\text{non-tail}} > 0, \mu_T \ge 0)$ to $>100\%$ ($+\infty$) and $(\mu_{\text{non-tail}} \le 0, \mu_T < 0)$ to $<0\%$ ($-\infty$) and compute unconditional 2.5th and 97.5th percentiles over all 10,000 draws (`unconditional_p_star_e9.csv`, `unconditional_p_star_e11_loso.csv`). On the BR fixed grid, 15 of 10,000 draws (0.15%) for C and 95 (0.95%) for CZ map to $>100\%$, shifting the CZ upper bound from 66.8% (conditional) to 72.1% (unconditional) and the C upper bound from 58.9% to 59.2%; Z and both PhaseNet models have zero non-crossing draws. On the BR dense grid, CZ has 15/10,000 draws above 100% (`[36.73%, 53.69%]` unconditional versus `[36.73%, 53.40%]` conditional). Across all 432 BR leave-one-station-out folds (fixed and dense grids, both weighting modes), at most 185/10,000 draws (1.85%) fail to cross, so every unconditional upper bound remains finite. The archived E9 files retain the earlier conditional-on-crossing intervals alongside `p_star_boot_valid_frac` for provenance. In the full three-weight diagram we computed the shortest $L_1$ and $L_2$ distances to the line $\Delta(q) = 0$.

We compared the observed schedule (S1), interior only (S2), equal segments (S3), uniform time by segment (S4) or finer bins (S4b), and trailing shares of 25%, 50%, 75% and 100% (S5a, S5b, S5c and S6). Only the trailing-share series holds the empirical leading-to-interior ratio fixed as the trailing weight changes. In particular, S3 and S4 have their own ratios.

### 3.1 Uniform time weights and proximity to the transition

The dense grid gives 10.53%, 57.91% and 31.56% of the weight to the leading edge, interior and trailing edge. The fixed grid gives 10.06%, 80.16% and 9.78%. From fixed to dense, the three CZ rates changed from (+4.278, +2.113, −3.638) to (+4.207, +2.395, −3.663) s. The corresponding triples were (+3.618, +2.909, −4.455) and (+3.560, +2.770, −4.004) s for static PhaseNet and (+4.546, +3.864, −3.484) and (+4.270, +3.904, −3.321) s for dynamic PhaseNet.

Under S4, the interior receives $24/29.86 = 80.38\%$ of the weight. Its CZ contribution was +1.698 s in BR, +0.097 s in CEED and +0.024 s in PNSN. For static PhaseNet these values were +2.338, +0.129 and +0.068 s. The leading contribution also changed sign (`common_weight_contributions.csv`). Under S2 all 24 comparisons in expanded CRLBD, CEED and PNSN favored A.

In the original 39 S4 comparisons and the added static PhaseNet dense comparison, only CEED C at 40 epochs changed sign. Its estimate moved from −0.138 s to +0.017 s [−0.048, +0.081]. S4b gave +0.152 s [+0.069, +0.232]. On the fixed-ratio line the estimated crossing was 11.02% [9.03%, 13.05%] versus a trailing share of 15.53%. The three seeds gave 10.65%–12.14%. The margin was −4.52 percentage points. The distances to the zero line were 0.089 and 0.060 in the two norms. The separate matched-session C estimate was −0.015 s on the observed grid. The transition applies to the baseline fit.

### Table S4.1 MAE differences under observed and uniform time weights in BR (s)

| Model | `BR_dense` `S1` (emp.) | `BR_dense` `S4` | `BR_fixed` `S4` | `BR_dense` `S4b` (19-bin) | `BR_fixed` `S4b` (15-bin) | `BR_fixed` `S1` (emp.) | $p^*$ fixed / dense (%) |
|---|---:|---:|---:|---:|---:|---:|---|
| CZ (40 epochs) | +0.674 | +1.978 | +1.761 | +1.752 | +1.751 | +1.768 | 39.29 / 42.19 |
| C (40 epochs) | +0.220 | +1.466 | +1.662 | +1.534 | +1.653 | +1.662 | 41.74 / 35.46 |
| Z (40 epochs) | +0.368 | +1.769 | +1.704 | +1.696 | +1.691 | +1.709 | 33.84 / 37.08 |
| Static PhaseNet | +0.715 | +2.183 | +2.256 | +2.250 | +2.240 | +2.260 | 40.15 / 41.94 |
| Dynamic PhaseNet | +1.662 | +3.231 | +3.210 | +3.284 | +3.190 | +3.214 | 53.07 / 54.39 |

*Note.* S4b weights each bin by its width divided by 29.86 s. The fixed grid has 15 bins with boundaries at even seconds and endpoints 0.07 and 29.93 s. The dense grid uses midpoints between targets within each segment, with boundaries at 3 and 27 s. For static PhaseNet the dense estimate was +2.250 s [+1.595, +2.944] and the fixed estimate +2.240 s [+1.623, +2.912]. The unrounded difference was 9.958 ms. For CZ the difference was 0.903 ms. For static and dynamic PhaseNet the absolute differences under S4 were 73.1 and 20.5 ms, respectively.

### 3.2 Exact nonlinear weighted MedAE and Q95 reweighting

We sorted absolute errors and took the first values at cumulative weights 0.50 and 0.95, using $w'_i/3$ for each seed. Different metrics can change rank at different weights. For example, on the fixed BR grid with 25% trailing weight, CZ had a higher 0.5 s hit rate and lower MedAE under B, while MAE and Q95 favored A. With 100% trailing weight, Q95 still favored A for the three 40-epoch TCNs. The two PhaseNet estimates favored B. On the dense grid at 100%, Q95 favored A for C and Z and B for CZ and both PhaseNet variants.

### Table S4.2 Exact nonlinear MedAE and Q95 reweighting versus linear MAE across BR target schedules

| Panel and model | Schedule ($q_T$) | $\Delta_{\text{MAE}}$ (s) | $\Delta_{\text{MedAE}}$ (s) | $\Delta_{\text{Q95}}$ (s) | $\Delta_{\text{hit@0.5s}}$ (pp) |
|---|---|---:|---:|---:|---:|
| `BR_fixed` `CZ40` ($p^* = 39.29\%$) | `S1` (9.78%) | +1.768 | +1.401 | +4.366 | +0.07 |
| `BR_fixed` `CZ40` | `S5a` (25.0%) | +0.856 | −0.163 | +3.603 | +4.18 |
| `BR_fixed` `CZ40` | `S3` (33.3%) | +0.918 | −1.505 | +3.623 | +8.64 |
| `BR_fixed` `CZ40` | `S5b` (50.0%) | −0.642 | −2.393 | +2.264 | +10.93 |
| `BR_fixed` `CZ40` | `S6` (100%) | −3.638 | −4.204 | +0.881 | +24.45 |
| `BR_fixed` `C40` ($p^* = 41.74\%$) | `S3` (33.3%) | +0.313 | −2.579 | +3.805 | +8.82 |
| `BR_fixed` `C40` | `S6` (100%) | −3.030 | −4.732 | +0.928 | +25.96 |
| `BR_fixed` `Z40` ($p^* = 33.84\%$) | `S3` (33.3%) | +0.359 | −2.872 | +4.003 | +8.40 |
| `BR_fixed` `Z40` | `S6` (100%) | −4.700 | −6.342 | +0.407 | +23.71 |
| `BR_fixed` Static PhaseNet ($p^* = 40.15\%$) | `S1` (9.78%) | +2.260 | +1.392 | +6.080 | +1.36 |
| `BR_fixed` Static PhaseNet | `S5a` (25.0%) | +1.127 | −0.866 | +5.833 | +4.71 |
| `BR_fixed` Static PhaseNet | `S3` (33.3%) | +0.691 | −2.521 | +5.061 | +8.43 |
| `BR_fixed` Static PhaseNet | `S5b` (50.0%) | −0.733 | −4.222 | +5.165 | +10.21 |
| `BR_fixed` Static PhaseNet | `S6` (100%) | −4.455 | −6.170 | −3.051 | +21.21 |
| `BR_fixed` Dynamic PhaseNet ($p^* = 53.07\%$) | `S1` (9.78%) | +3.214 | +3.664 | +5.550 | −1.35 |
| `BR_fixed` Dynamic PhaseNet | `S5a` (25.0%) | +2.084 | +1.230 | +5.510 | +2.87 |
| `BR_fixed` Dynamic PhaseNet | `S3` (33.3%) | +1.642 | −0.580 | +4.445 | +7.81 |
| `BR_fixed` Dynamic PhaseNet | `S5b` (50.0%) | +0.228 | −2.649 | +5.451 | +9.81 |
| `BR_fixed` Dynamic PhaseNet | `S6` (100%) | −3.484 | −3.646 | −5.092 | +23.68 |
| `BR_dense` `CZ40` ($p^* = 42.19\%$) | `S1` (31.56%) | +0.674 | −1.158 | +3.678 | +4.16 |
| `BR_dense` `CZ40` | `S5b` (50.0%) | −0.495 | −2.263 | +3.163 | +8.75 |
| `BR_dense` `CZ40` | `S6` (100%) | −3.663 | −3.899 | −0.414 | +21.21 |
| `BR_dense` `C40` ($p^* = 35.46\%$) | `S1` (31.56%) | +0.220 | −1.423 | +3.560 | +4.62 |
| `BR_dense` `C40` | `S6` (100%) | −3.643 | −4.797 | +0.333 | +25.62 |
| `BR_dense` `Z40` ($p^* = 37.08\%$) | `S1` (31.56%) | +0.368 | −2.185 | +4.021 | +3.63 |
| `BR_dense` `Z40` | `S6` (100%) | −4.200 | −6.025 | +0.358 | +20.06 |
| `BR_dense` Static PhaseNet | S1 (31.56%) | +0.715 | −3.073 | +5.677 | +4.96 |
| `BR_dense` Static PhaseNet | S4 (9.81%) | +2.183 | +0.289 | +5.253 | +0.24 |
| `BR_dense` Static PhaseNet | S4b (9.81%) | +2.250 | +1.131 | +6.079 | +1.05 |
| `BR_dense` Static PhaseNet | S5b (50.00%) | −0.556 | −4.731 | +5.261 | +8.61 |
| `BR_dense` Static PhaseNet | S6 (100.00%) | −4.004 | −5.680 | −2.005 | +18.51 |
| `BR_dense` Dynamic PhaseNet ($p^* = 54.39\%$) | `S1` (31.56%) | +1.662 | −1.161 | +4.645 | +3.12 |
| `BR_dense` Dynamic PhaseNet | `S5b` (50.0%) | +0.319 | −3.167 | +4.836 | +7.66 |
| `BR_dense` Dynamic PhaseNet | `S6` (100%) | −3.321 | −3.614 | −4.191 | +19.95 |

*Note.* Negative timing differences and positive hit-rate differences favor B. For CZ the changes in gross-error rates above 1 and 2 s were −5.34 and −5.12 percentage points on the fixed grid under S5a. On the dense grid under S1 they were −6.31 and −7.15 points. All schedules are in `E9_extended_metrics_reweighted.csv` and `static_weighting_schedules.csv`.

## 4. BR 19-position dense shifts and overlapping-window consistency

We recropped 1,986 BR records at 19 targets (37,715 windows, 961 earthquakes). For CZ, at 1 and 2 s the MAE rose from 13.997 to 18.207 s, a conditional difference of +4.210 s [+1.529, +6.611]. At interior targets (3–26.5 s) it rose from 6.844 to 9.239 s, a difference of +2.395 s [+1.674, +3.115]. At trailing targets (27–29.5 s) it fell from 8.051 to 4.386 s, a difference of −3.665 s [−5.239, −1.517]. Intervals use the unified 10,000 crossed draws (`br_dense_groups_10k.csv`).

Conventional C repeats this profile (`+1.622`, `+2.071`, and `-3.646 s`). Mean signed errors for Strategy B (`CZ40`) show late-window pull. Bias reaches `+18.990 s` at 1.0 s (mean pick `19.990 s`) and `-4.429 s` at 29.5 s (mean pick `25.071 s`). At 20.0 s, signed bias is `-0.188 s` despite `5.898 s` MAE.

For the models in Table S4.3, the average drift fell under B in CEED and rose in BR. The last two rows compare each noncentral crop with the 15 s target on the same record. All 1,986 records have a center crop. The remaining 35,729 windows each contribute one pair.

### Table S4.3 Mean absolute between-window pick drift across overlapping window pairs (s)

| Panel (pairs / events) | Model | Strategy A | Strategy B | $\Delta = B - A$ [95% CI] |
|---|---|---:|---:|---|
| CEED 15 s (70,562 / 19,073) | CZ (40 epochs) | 3.012 | 1.314 | −1.699 [−1.885, −1.580] |
| CEED 15 s (70,562 / 19,073) | C (40 epochs) | 3.122 | 2.703 | −0.420 [−0.554, −0.327] |
| CEED 15 s (70,562 / 19,073) | Static PhaseNet | 2.627 | 1.391 | −1.236 [−1.377, −1.146] |
| CEED 15 s (70,562 / 19,073) | Dynamic PhaseNet | 2.249 | 1.264 | −0.986 [−1.132, −0.888] |
| BR 15 s (5,792 / 1,292) | CZ (40 epochs) | 11.448 | 12.920 | +1.472 [+0.825, +2.133] |
| BR 15 s (5,792 / 1,292) | C (40 epochs) | 10.038 | 11.812 | +1.774 [+1.210, +2.362] |
| BR 15 s (5,792 / 1,292) | Static PhaseNet | 12.716 | 13.056 | +0.340 [−0.041, +0.734] |
| BR 15 s (5,792 / 1,292) | Dynamic PhaseNet | 12.827 | 13.797 | +0.971 [+0.396, +1.621] |
| BR dense (35,729 / 961) | Static PhaseNet | 9.436 | 9.578 | +0.142 [−0.204, +0.498] |
| BR dense (35,729 / 961) | Dynamic PhaseNet | 9.186 | 10.004 | +0.818 [+0.562, +1.109] |

*Note.* Limits are pointwise 95% crossed intervals (10,000 draws across all panels; `br_overlapping_pairs_10k.csv`). PhaseNet uses samples 7–2,993. CEED CZ uses renormalized weights for the complete pairs. Rebuilding event weights on the paired sample changes the contrast by −0.616 ms.

## 5. Thirteen-station BR LOSO stability, individual stations, and `BR.ITTB` omission

We omitted each of the 13 stations from each of the eight models on BR fixed, BR dense and BR pairs. We rebuilt the event weights after omission and repeated the calculation with the original weights normalized on the remaining sample. The largest difference between weighting methods was 0.068 s (CZ, overlapping pairs). The summary counts refer to one weighting method at a time.

All 312 pooled estimates retained their full-sample signs. Of 936 seed-specific estimates, three changed sign under each weighting method. All three came from static PhaseNet, seed 20261107, on the dense grid. With all stations its difference was −0.05480 s. With recomputed weights the differences were +0.06668 s without BR.IPMB, +0.00085 s without BR.SMTB and +0.12329 s without BR.SNDB. The previous 23 comparisons contributed 299 pooled and 897 seed-specific folds, with no reversals. Adding the 13 static dense folds accounts for the three exceptions.

For static PhaseNet on the dense grid, A and B gave MAEs of 8.822 and 9.538 s. Both the station analysis and unified Table S3.2 gave +0.715 s [+0.234, +1.166] with 10,000 fixed-base crossed draws. Omitting BR.ARAG gave the smallest difference (+0.609 s) and omitting BR.SNDB the largest (+0.898 s). The alternative weights gave +0.615 to +0.894 s. The transition was 41.94% [35.40%, 46.82%] (zero non-crossing draws) and ranged from 40.80% to 43.89% across omissions.

With recomputed weights, all 13 intervals for the fixed grid lay above zero for each model. On the dense grid the counts were 13 for both PhaseNet variants, both CZ budgets and Z20, seven for C20, four for C40 and two for Z40. For overlapping pairs the counts were 13 for each TCN and dynamic PhaseNet and two for static PhaseNet. In each panel, omitting BR.SNDB left one zero-mass draw, giving 9,999 valid draws for the difference. The other omissions each gave 10,000. The transition weights exceeded the respective trailing shares in every fixed and dense fold. The smallest margins were 22.16 and 3.32 percentage points, respectively.

The individual-station estimates use equal weights for earthquakes at a site and equal weights for windows of the same earthquake. Their intervals use 10,000 earthquake-only Poisson draws. On the fixed grid BR.GUAJ carried 19.53% of the weight (119 events recorded only there) and BR.SNDB 12.43% (median vertical SNR 4.79 dB). Omitting either station gave the largest increases in the contrast. BR.ARAG (10.54%, 1.65 dB) and BR.SALV (10.07%, 1.82 dB) gave the largest decreases. Table S4.5 reports the changes after removing BR.ITTB.

### Table S4.4 Individual-station sign consistency across the 13 surviving BR stations (within-station weights)

| Model | `BR_fixed` stations > 0 (range, s) | `BR_fixed` 95% CIs > 0 | `BR_dense` stations > 0 | `BR_pairs` stations > 0 |
|---|---|---:|---:|---:|
| C (40 epochs) | 13 / 13 (+0.873 to +3.002) | 13 / 13 | 10 / 13 | 13 / 13 |
| CZ (40 epochs) | 13 / 13 (+0.955 to +2.968) | 13 / 13 | 11 / 13 | 12 / 13 |
| Z (40 epochs) | 13 / 13 (+0.497 to +2.738) | 13 / 13 | 9 / 13 | 10 / 13 |
| Static PhaseNet | 13 / 13 (+0.461 to +3.668) | 13 / 13 | 11 / 13 | 9 / 13 |
| Dynamic PhaseNet | 13 / 13 (+1.775 to +4.512) | 13 / 13 | 13 / 13 | 12 / 13 |
| C (20 epochs) | 13 / 13 (+0.832 to +2.545) | 13 / 13 | 11 / 13 | 13 / 13 |
| CZ (20 epochs) | 13 / 13 (+0.586 to +3.185) | 13 / 13 | 11 / 13 | 12 / 13 |
| Z (20 epochs) | 13 / 13 (+0.746 to +3.578) | 13 / 13 | 9 / 13 | 13 / 13 |

### Table S4.5 Sensitivity of BR strategy contrasts and transition thresholds to omitting `BR.ITTB`

| Model | `BR_fixed` $\Delta$ shift (ms) | `BR_dense` $\Delta$ shift (ms) | `BR_pairs` $\Delta$ shift (ms) | $p^*$ shift (fixed / dense) |
|---|---:|---:|---:|---|
| C (40 epochs) | −15.76 | −20.05 | −46.89 | −0.0060 / −0.0035 |
| CZ (40 epochs) | −1.11 | −6.24 | −7.54 | −0.0031 / −0.0021 |
| Z (40 epochs) | +1.17 | −0.96 | +8.06 | −0.0015 / −0.0002 |
| Static PhaseNet | −9.58 | −18.74 | −21.84 | −0.0022 / −0.0029 |
| Dynamic PhaseNet | −2.68 | −2.55 | −15.80 | −0.0021 / −0.0012 |
| C (20 epochs) | −6.62 | −20.31 | −22.15 | −0.0035 / −0.0032 |
| CZ (20 epochs) | −1.83 | −4.64 | −0.17 | −0.0010 / −0.0010 |
| Z (20 epochs) | −4.54 | +1.86 | −4.71 | −0.0026 / ≈0 |

*Note.* Each change equals the estimate after omission minus the full estimate, the negative of the `Influence` columns. Transition changes are fractions. BR pairs use absolute pick drift. The largest fixed-grid change in $p^*$ was 0.601 percentage points.

## 6. Supplementary figure descriptions

- **Fig. S1** compares nine BR interior groups for 40-epoch CZ (10,000 crossed draws).
- **Fig. S2** shows 40-epoch CZ timing and drift. Panel a uses 10,000 BR draws. Panel b gives signed means. Panel c compares the 15 s pairs in CEED and BR (10,000 draws each). Table S4.3 adds PhaseNet.

## 7. Accompanying CSV table directory

Accompanying UTF-8 files archive all external benchmarks, reweighting tables, and station sensitivity summaries:

- `PhaseNet.csv` and `PhaseNet_paired_details.csv`: pretrained PhaseNet references and 24 paired western U.S. contrasts with simulations.
- `BR_contributions.csv`, `BR_segments.csv`, and `BR_distance_snr.csv`: BR six-bin additive contributions, segment summaries, and distance-by-SNR stratifications.
- `BR_dense_positions.csv`, `BR_dense_groups.csv`, and `overlapping_pairs.csv`: 19-position dense-shift errors, grouped summaries, and overlapping-pair drift tables.
- `unconditional_p_star_e9.csv` and `unconditional_p_star_e11_loso.csv`: unconditional 95% $p^*$ quantile intervals across all 10,000 draws (mapping non-crossing draws to $>100\%$ or $<0\%$) for all E9 panels and all 432 BR LOSO folds.
- `E9_ranking_transition_boundaries.csv`, `E9_bootstrap_transition_intervals.csv`, `E9_predefined_weighting_scenarios.csv` and `E9_ternary_grid_results.csv`: transition weights, historical conditional interval denominators, schedules and the three-weight grid.
- `static_weighting_schedules.csv`, `midpoint_and_fixed_bins.csv` and `static_individual_stations.csv`: the additional static PhaseNet results. `static_dense_loso.csv` contains the 13 omissions under both weight conventions and the full sample.
- `LOSO_312.csv`, `LOSO_936_seed.csv` and `LOSO_sign_changes.csv`: all folds (including both conditional and merged unconditional $p^*$ interval columns), individual seeds and sign changes. Filter by `weighting_mode` before counting. The original E11 files retain the earlier 23 combinations.

![Fig. S1](figures/FigS1.png)

**Fig. S1** Conditional MAE differences (B minus A) for 40-epoch CZ on 9,305 BR interior windows. The nine groups combine epicentral distance and broadband vertical SNR. Bars show pointwise 95% crossed intervals (10,000 draws). The columns give counts of earthquakes, stations, records and windows.

![Fig. S2](figures/FigS2.png)

**Fig. S2** Repeated picks for 40-epoch CZ. **(a)** MAE on 37,715 BR windows at 19 target positions. Bars show 95% pointwise crossed intervals (10,000 draws). **(b)** Mean signed error, pick minus reference, at each position. Targets are equally spaced on the plot. **(c)** Mean absolute drift for pairs 15 s apart in CEED (70,562 pairs, 10,000 draws) and BR (5,792 pairs, 10,000 draws). Bars show 95% pointwise crossed intervals.
