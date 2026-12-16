# Training strategy comparisons by seed, arrival position and resampling method

## Reading the results

Strategy A restricts training arrivals to the window interior. Strategy B expands their range toward both edges. C uses conventional features, Z uses frozen SeisLM features alone and CZ combines them. The epoch budget limits checkpoint selection. Each comparison uses identical evaluation windows for A and B.

CRLBD refers to the Corinth Rift held-out sample. The suffix identifies the evaluation windowing rule. CEED covers California, PNSN covers the Pacific Northwest and BR covers Brazil's BR network. For every CRLBD input, budget and training seed, B has higher mean absolute error on restricted windows and lower error on expanded windows.

## Files and units

- `seed_results.csv` pairs A and B for each training seed. The three seeds are 20261106, 20261107 and 20261108. `BR_C_position_seeds.csv` supplies the six fixed-grid bins for C by seed in the BR dataset.
- `pooled_results.csv` gives three-seed means, sample counts and paired intervals. It includes the two CRLBD windowing rules, external totals, Z-only and 20-epoch sensitivities, overlapping pairs and BR segment and dense-shift results.
- `position_results.csv` gives the 36 fixed-grid conditional comparisons at 40 epochs for C and CZ across three external datasets and six bins. Read these alongside the sensitivity rows in `pooled_results.csv`.
- `BR_arm_intervals.csv` reports the two strategies separately for each input and bin. Here the limits describe each strategy's conditional MAE. The explicit identifiers Recipe_A_C and Recipe_B_C distinguish the two training strategies from the earlier conventional baseline.
- `alternative_intervals.csv` gives available alternative 95% limits for the paired differences. Match rows by dataset, input, epoch budget and position. Each method uses the same point estimand. Small numerical differences reflect summation precision.
- `simulation_checks.csv` reports empirical coverage, Monte Carlo standard error and available mean interval widths for selected scenarios. Coverage, standard errors of coverage and latent variance fractions are dimensionless. Blank fields indicate unavailable or inapplicable quantities.

Time columns ending in `_s` use seconds. A and B report mean absolute error against the reference arrival except for `pair_15s`, which reports mean absolute pick difference. Negative B minus A favors B. Limits in the comparison tables apply to the paired difference. The level is a percentage. Counts refer to the selected sample, with one observation per window or complete pair. Pooling averages the absolute errors across seeds before averaging across records. Each seed has equal weight.

## Positions and weights

For `all`, each earthquake receives equal weight. Divide its weight equally among retained records and then equally among each record's windows. For conditional errors, repeat this calculation on the selected subset. The six bins in seconds are [0.07, 3), [3, 4), [4, 8), [8, 12), [12, 27) and [27, 29.93]. A closing square bracket includes the endpoint. The leading and trailing segments use the first and last bins. The interior combines the other four before weighting. Online Resource 4 gives BR contributions under full-sample weights.

For dense BR windows, numeric positions denote target offsets. The leading, interior and trailing groups contain 2, 11 and 6 targets respectively. Scoring uses the actual reference arrival. Screening can change the available records across targets.

For starts exactly 15 s apart, add each start time to the corresponding pick and take the absolute difference within each seed. California retains each record's weight from all 71,280 records and divides by the sum of the retained weights across 70,562 complete pairs. Thus an earthquake with some unpaired records loses part of its original weight before normalization. BR assigns equal weight to each of 1,292 earthquakes represented by 5,792 complete pairs and divides it equally among that earthquake's pairs.

## Resampling frozen predictions

The intervals describe sampling variation conditional on the frozen checkpoints. They exclude variation from retraining. For CRLBD C and CZ, each of 5,000 draws samples 696 earthquake identifiers with replacement and averages the selected earthquake differences. The 1.25th and 98.75th percentiles give 97.5% limits. The two prespecified expanded-window comparisons use a Bonferroni adjustment. Restricted windows use the same levels. The supplementary CRLBD Z-only analysis uses 10,000 crossed Poisson draws and 95% limits.

Crossed resampling draws independent Poisson multipliers of mean one for earthquake groups and stations. A and B share each draw. In California, the Pacific Northwest and the supplementary Z analysis, normalize station weights among the records of each earthquake, then normalize earthquake multipliers across earthquakes with positive station weight. For California pairs, condition the resulting record weights on the complete pairs. Use 10,000 draws and linearly interpolated 2.5th and 97.5th percentiles.

California keeps NCEDC and SCEDC catalog identities separate for scoring. Links between potential aliases define connected components. All events in a component share one earthquake multiplier. These links establish possible dependence without confirming a common origin. The original sampling frame contains 19,161 components and 1,157 stations. The scored records represent 19,108 catalog events in 19,087 components and 1,098 stations.

For BR, multiply each hierarchical weight by its earthquake and station multipliers, then divide by the total weighted mass across the selected sample. Use positive-mass draws for the percentile limits. The A and B analyses used 2,000 draws per comparison despite a general plan for 10,000. Only 13 stations contribute. Separate post hoc comparisons with PhaseNet appear in Online Resource 4.

The archived BR table reports both arms for C and CZ and a paired contrast for CZ. To obtain the six paired C intervals in `position_results.csv`, we replayed the same draws on frozen predictions. For successive bins, use PCG64 seeds 2026121306 through 2026121311. Sort earthquake and station identifiers separately. Draw the entire earthquake multiplier array first, then the station array, with replicates in rows. The replay recovered both arms' endpoints and all six archived CZ contrast intervals to the precision of the stored tables. The field `interval_source` identifies the six added contrasts.

## Alternative intervals and an endpoint exception

Crossed multinomial resampling draws as many group identifiers as there are groups with replacement on each axis independently. The one-axis Poisson schemes keep the other multiplier at one. CGM is a two-way cluster variance estimate combining earthquake-group and station score sums of squares and subtracting the corresponding intersection term. It uses normal limits and has no replicate count. The available methods vary by analysis.

For California Z at 20 epochs in [27, 29.93] s, the lower crossed Poisson endpoint failed an independent Monte Carlo agreement check. The lower field is blank and `interval_status` reads `lower_unverified`. The point estimate and upper endpoint remain available. Avoid drawing conclusions from this incomplete interval. The alternative methods have their own limits.

## Simulation calibration

Each scenario uses 300 simulated datasets on the observed earthquake and station graph. Independent Gaussian terms for earthquake group, station and residual variation combine with the variance fractions in the table. Applying the normal cumulative distribution maps the resulting scores to an empirical distribution. Each resampling method uses 400 inner draws per simulation. Coverage is the fraction of nominal 95% intervals containing the scenario mean.

- `record_donors` selects from observed record contrasts ranked by their paired difference. The target is the donor mean. The Monte Carlo standard error uses groups of ten simulations sharing inner draws.
- `weighted_margin` uses the event-weighted empirical distribution of Pacific Northwest contrasts. The target equals the observed weighted difference.
- `centered_cells` uses centered C minus CZ contrasts from 5,848 BR earthquake and station cells. The target is approximately zero. This calibration addresses the feature contrast. Direct coverage for the BR training strategy difference remains unknown. One crossed inner draw had zero mass.

For the overall 40-epoch CZ comparison, crossed Poisson coverage reached 89.3% in California and 94.7% in the Pacific Northwest under their respective scenarios. The BR centered feature contrast yielded 92.0% with crossed percentile limits. These checks illustrate sensitivity to the simulation design and cluster structure. They provide no guarantee of 95% coverage for the observed comparisons.
