# Supplementary statistical analysis of conditional P-arrival errors

## Methods

We paired predictions from restricted training (A) and expanded training (B) on the same evaluation window and training seed. The five primary evaluation panels comprised two window assignments on the same held-out Corinth Rift Laboratory Benchmark Dataset (CRLBD) records, the California Earthquake Event Dataset (CEED), the Pacific Northwest Seismic Network (PNSN) motion records and the University of Brasília network (BR) fixed grid. We analysed the BR recrops at 19 target positions separately. We retained the original C, CZ and Z inputs, the 20- and 40-epoch budgets and the three matched training seeds. We conducted this exploratory analysis after observing the main results. It conditions on the fitted models and complements the original prespecified comparisons.

We computed the signed error in integer nanoseconds as the predicted sample index times 10,000,000 minus the reference P offset. We weighted earthquakes equally, then records within earthquakes, eligible windows within records and seeds within windows. Median absolute error (MedAE) was the smallest absolute error for which the pooled weighted empirical cumulative distribution reached 0.5. The hit rates at ±0.5 and ±1.0 s included both endpoints. We counted gross errors above 1 s and separately above 2 s. These are conditional timing metrics on windows with a reference P arrival. They do not measure detection performance on continuous streams.

To distinguish the frequency of large errors from their contribution to the mean, we decomposed each absolute error x in seconds as min(x, 1) + max(x − 1, 0). Taking the weighted mean of each term and subtracting A from B gives two additive components of the MAE difference. We retained every observation. We grouped reference positions into the leading edge [0.07, 3), interior [3, 27) and trailing edge [27, 29.93] s. The recrop analysis used the target position for assignment and the actual arrival for scoring. We recomputed weights within each segment for conditional estimates. The contribution of a segment to the overall MAE difference was the sum of paired differences in that segment under full-panel weights. The three contributions sum to the full-panel difference.

We generated independent Poisson(1) counts for earthquake clusters and stations and multiplied each fixed base weight by the corresponding pair of counts. We normalized the products within each estimand. The same draws applied to both strategies, all configurations and all overlapping panels within a domain. CEED used 19,108 catalogue entries for point estimates and 19,087 represented catalogue components for resampling to accommodate possible aliases. Other domains used event identifiers. The PNSN draw frame retained the additional voltage-station identifiers from the sensitivity analysis. Only the 71,508 eligible motion windows entered the primary PNSN estimates. Repeated crops and training seeds did not increase the number of independent earthquakes.

For each supported contrast we report the 2.5th and 97.5th percentiles of 10,000 valid bootstrap replicates. For the null hypothesis of zero paired MAE difference, we computed an approximate two-sided centred bootstrap p value as (1 + the number of draws satisfying |Δ* − Δ| ≥ |Δ|) / (1 + the number of valid draws). Here Δ denotes MAE(B) − MAE(A) and Δ* denotes the paired resampled difference. No zero-mass draws were replaced. The minimum attainable p value was 1/10,001. We applied Holm's step-down correction at a family-wise level of 0.05 across the 126 distinct estimable MAE contrasts, including the BR recrops. The 144 rows include 12 unsupported edge rows and six restricted-window interior rows identical to the corresponding overall rows. We counted each identical comparison once. Percentile intervals are pointwise. Other endpoints and the BR stratification are descriptive. Monte Carlo resolution and the small number of BR stations limit inference, particularly near the decision threshold.

## Results

**Table S1. Error distributions for fused input CZ at the 40-epoch budget.** Each pair gives A followed by B. The two CRLBD assignments use the same 7,979 held-out records. BR recrops are a separate sensitivity analysis. Counts exclude seed replication. Rates are weighted percentages.

| Evaluation | Windows | MAE (s) | MedAE (s) | Within 0.5 s | Within 1 s | Above 1 s | Above 2 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| CRLBD restricted | 7,979 | 0.297 / 0.331 | 0.080 / 0.080 | 91.86 / 91.32 | 96.22 / 95.63 | 3.78 / 4.37 | 2.13 / 2.47 |
| CRLBD expanded | 7,979 | 0.939 / 0.399 | 0.090 / 0.080 | 84.96 / 91.19 | 89.68 / 95.66 | 10.32 / 4.34 | 7.32 / 2.57 |
| CEED | 141,842 | 1.731 / 0.894 | 0.090 / 0.070 | 78.92 / 89.62 | 82.37 / 91.31 | 17.63 / 8.69 | 14.79 / 7.29 |
| PNSN | 71,508 | 1.357 / 0.736 | 0.090 / 0.080 | 81.27 / 87.77 | 84.06 / 90.00 | 15.94 / 10.00 | 12.60 / 7.59 |
| BR fixed grid | 11,640 | 7.148 / 8.916 | 4.487 / 5.887 | 13.74 / 13.80 | 21.53 / 21.30 | 78.47 / 78.70 | 66.97 / 68.65 |
| BR recrops | 37,715 | 7.979 / 8.653 | 4.871 / 3.713 | 12.33 / 16.49 | 19.81 / 26.12 | 80.19 / 73.88 | 68.91 / 61.77 |

Under restricted CRLBD evaluation, the MAE difference was +0.033 s (95% interval −0.001 to +0.080 s, Holm-adjusted p = 0.4016). Under expanded evaluation it was −0.540 s (−0.663 to −0.415 s, adjusted p = 0.0126). The mean excess above 1 s fell by 0.4795 s in the expanded panel, while the median fell by 0.010 s. The changes in mean excess were −0.7359 s for CEED and −0.5602 s for PNSN, compared with overall MAE changes of −0.8367 and −0.6210 s, respectively. These reductions concentrated in the upper part of the error distribution.

**Table S2. BR fixed-grid contrasts by P position for CZ at the 40-epoch budget.** The last column retains full-panel weights. All errors and contributions are in seconds. Estimates and intervals are rounded independently.

| Position | Windows | Weight (%) | Conditional MAE A / B | Δ [pointwise 95% interval] | Raw p | Holm p | Contribution |
|---|---:|---:|---:|---:|---:|---:|---:|
| Leading | 1,204 | 10.06 | 13.447 / 18.086 | +4.639 [2.184, 6.768] | 0.00040 | 0.01440 | +0.4304 |
| Interior | 9,305 | 80.16 | 6.114 / 8.196 | +2.082 [1.572, 2.701] | 0.00010 | 0.01260 | +1.6937 |
| Trailing | 1,131 | 9.78 | 8.157 / 4.083 | −4.074 [−5.859, −1.585] | 0.00210 | 0.05249 | −0.3558 |
| Overall | 11,640 | 100 | 7.148 / 8.916 | +1.768 [1.308, 2.312] | 0.00010 | 0.01260 | +1.7683 |

The BR interior MAE increased under B in all six input–budget combinations, by 2.082–2.729 s. For CZ at 40 epochs, the mean excess above 1 s accounted for 2.056 s of the 2.082 s increase. Errors above this threshold were common under both strategies (76.34% and 80.59%). The median increased from 4.227 to 6.463 s and the proportion within 0.5 s fell from 15.57% to 12.54%. The deterioration therefore extended to typical picks. The trailing-edge reduction had a pointwise interval below zero, but its adjusted p value exceeded 0.05. Across the BR recrops, the median fell by 1.158 s while the 95th percentile rose by 3.678 s. Differences in record support and position weights limit comparisons of the two BR panels.

## Distance and signal quality in BR

We demeaned the full 100 Hz vertical trace and aligned each measurement to the sample nearest the reference P arrival. Signal and noise windows were [0, 3) and [−5, −0.5) s relative to that sample. We computed SNR in dB as 20 log₁₀ of the ratio of signal to noise root mean square amplitudes after adding 10⁻¹² to each. We used epicentral distance bands of ≤10°, (10°, 20°] and (20°, 30°] and SNR bands of <0, [0, 6) and ≥6 dB.

All nine interior point estimates favored A. The largest MAE increment occurred at (20°, 30°] and SNR <0 dB (+2.735 s across 1,605 windows). The remaining eight cells pooled had an increment of +2.036 s across 7,700 windows. Their direct paired contrast was +0.699 s (pointwise 95% interval −0.014 to +1.351 s). The far, low-SNR cell contributed +0.431 s to the overall difference, about one quarter of the total interior contribution. The far, intermediate-SNR cell contributed +0.525 s. These observations across 13 stations provide limited evidence for attributing the deterioration primarily to distant, low-SNR records. Distance, station composition and signal quality may covary.

The [complete table](results/paired.csv) includes all configurations, positions, denominators, unadjusted and adjusted p values, weighted errors and additive terms. The [seed-specific table](results/by_seed.csv), [figure data](figure/source.csv), [training and split details](reproducibility/Reproducibility_EN.md) and [availability statements](reproducibility/Availability_EN.md) accompany this supplement.
