# External benchmarks, error contributions and repeated picks

## Reading the comparisons

Strategy A restricts training arrivals to the window interior. Strategy B permits arrivals near either edge. C uses conventional waveform features and CZ adds features extracted by a frozen seismic encoder. The comparisons use checkpoints selected within 40 epochs. We average absolute errors over the three fixed training seeds before applying the earthquake, record and window weights in equation 1. Every timing quantity is in seconds. Negative B minus A values favor B.

The 95% descriptive limits cover sampling variation for these fixed models. The two strategies share earthquake and station multipliers in each draw. The California and Pacific Northwest analyses use 10,000 draws and the Brazilian analyses use 2,000. A limit attached to a single arm describes its own error. The paired limits use the distribution of within-draw differences.

## PhaseNet comparisons on identical windows

`PhaseNet.csv` reports mean absolute error (MAE) for PhaseNet original and PhaseNet INSTANCE at the native 100 Hz resolution. The 250-candidate checks use the scoring grid of the trained pickers in California and on Brazil's BR network. The Pacific Northwest sample has native-grid references only. The BR rows give absolute reference errors. The empty comparison and interval fields on those rows indicate that the paired PhaseNet analysis covered only California and the Pacific Northwest.

For each region, the post hoc comparison pairs the CZ predictions from strategy B with each deterministic PhaseNet prediction on the same eligible windows. The 213,350 windows comprise 141,842 from California and 71,508 from the Pacific Northwest. `B_minus_PhaseNet_s` subtracts PhaseNet MAE from strategy B MAE. The four position selections are the complete grid, [27, 29.93], [4, 8) and [8, 12) s. The native and matched-grid results remain separate.

`PhaseNet_paired_details.csv` retains all 24 paired contrasts with support counts, seed-level MAE, resampling standard errors and simulation checks. CA and PNSN identify California and the Pacific Northwest. The suffixes dense and grid250 denote 100 Hz and the matched 250 candidates. Columns B_seed06 to B_seed08 correspond to seeds 20261106 to 20261108. PN denotes PhaseNet. Components group potentially dependent catalog events. The draw columns give the sampling frame used for the multipliers.

Each calibration check uses 300 outer simulations and 400 inner draws. Coverage is the fraction of simulated intervals containing the target in seconds. The Monte Carlo standard error uses 30 independent blocks for California and 300 for the Pacific Northwest. The column `mean_width_s` gives the mean simulated interval width. The last two fractions describe earthquake and station components of the simulated variation.

## How the BR position contributions add up

`BR_contributions.csv` gives all six fixed-grid bins for both inputs. For an individual window, subtract A's mean absolute error from B's. Multiply that difference by the weight the window receives in the complete sample. Summing these products within a bin gives its contribution, `K_s`. Equivalently, subtract `global_A_s` from `global_B_s` within the same row. Each global column sums to the corresponding strategy's overall MAE. `weight_share` sums to one across the six rows of each input.

In contrast, `A_s` and `B_s` describe accuracy within a bin. They use new weights calculated for the earthquakes, records and windows present in that bin. Their paired difference has 95% limits in `lower_s` and `upper_s`. These limits refer only to the conditional difference. `BR_arm_intervals.csv` gives the underlying individual MAE limits for each strategy. The two files use the same bin identifiers as Online Resource 3.

### Worked example for fused input CZ

For arrivals in the final 3 s, the conditional difference is 4.082651 minus 8.156781, or −4.074131 s using unrounded values. The same windows carry 9.7821% of the overall weight. Retaining their full-sample weights gives contributions of 0.807192 s to A and 0.451368 s to B. Subtraction gives −0.355825 s. Simply multiplying the conditional difference by 0.097821 would give approximately −0.399 s because it would retain the within-bin redistribution of the weights.

The four interior rows contribute +0.130859, +0.577743, +0.446693 and +0.538432 s. Their sum is +1.693727 s. Adding the leading-edge contribution of +0.430373 s and the trailing-edge contribution of −0.355825 s gives +1.768276 s at full precision. This recovers the change from 7.147708 to 8.915984 s. For conventional input C the corresponding three contributions are +0.175596, +1.782862 and −0.296437 s in leading, interior and trailing order. They sum to +1.662021 s.

`BR_segments.csv` reports the three segments in Fig. 4b for each input. The interior conditional MAE uses all interior windows together. Segment and bin analyses use separate resampling seeds, so their simulated limits can differ slightly for the same single-bin segment. The global contributions use fixed full-sample weights throughout.

## Recut windows and repeated picks

`BR_dense_positions.csv` gives conditional MAE, individual and paired limits, and valid counts at all 19 targets in Fig. 5a. From 5,897 quality-screened records, stratified sampling selected 2,000 before window screening. The 37,715 retained windows represent 1,986 distinct records from 961 earthquakes. The target position defines the group. The measured reference arrival determines the error. At some targets screening removes one or two additional records.

`BR_dense_groups.csv` pools windows from the two leading, eleven interior and six trailing positions. Within each group, average eligible windows per record, then records per earthquake, then earthquakes. The additional combined-edge rows include only the leading and trailing targets. The same records recur in multiple groups.

`overlapping_pairs.csv` reports the mean absolute difference between two picks on a common time axis, along with the limits for each strategy and their paired difference. The two fixed-grid windows start exactly 15 s apart. For each seed, add the start time to each pick, subtract the two absolute times and take the magnitude. Average those magnitudes across seeds. Figure 5b compares 70,562 California pairs and 5,792 BR pairs. California renormalizes its original record weights over retained pairs. The BR analysis recomputes equal-earthquake weights on the paired sample. These pairs come from the fixed grids, independently of selection for the 19-position check.
