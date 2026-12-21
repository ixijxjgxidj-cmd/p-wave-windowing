from verify_local import E7,E3,WORK,PANELS,REGIONS,read,sha
import pandas as pd
import numpy as np

LABELS = ['CRLBD_restricted','CRLBD_expanded','CEED','PNSN','BR']
TITLE = dict(zip(PANELS,['CRLBD restricted','CRLBD expanded','CEED','PNSN','BR fixed grid'],strict=True))
FORCED = pd.read_csv(E7/'E7_phasenet_external_summary.csv')
BOOT = pd.read_csv(E7/'E7_phasenet_external_bootstrap.csv')
SEED = pd.read_csv(E7/'E7_phasenet_external_per_seed.csv')
TABLE = pd.read_csv(E7/'E7_Table4_completed_row.csv').set_index('decoder')
CURVES = pd.read_csv(E3/'E3_multithreshold_summary.csv')
CURVES = CURVES[CURVES.scope=='all']
BANDS = pd.read_csv(E3/'E3_multithreshold_bootstrap.csv').query('scope=="all" and seed=="mean3"')
BR = pd.read_csv(E3/'E3_BR_tradeoff_analysis.csv')
REFERENCE = read(E7/'E7_reference_consistency_check.json')
CHECKS = read(E3/'E3_verification.json')


def comparison(row,key,scale=1):
    return f'{row[key]*scale:+.4f} [{row[key+"_lower"]*scale:+.4f}, {row[key+"_upper"]*scale:+.4f}]'


def detection_table(panels):
    rows = ['| Panel | Detection (%) | Success ≤0.5 s (%) | Hit if detected (%) | MAE if detected (s) |',
            '|---|---:|---:|---:|---:|']
    for panel in panels:
        row = CURVES[(CURVES.panel==panel)&(CURVES.tau==.3)].iloc[0]
        metrics = ['detection_rate','success_500ms','conditional_hit_500ms','conditional_MAE_s']
        cells = [' / '.join(f'{row[arm+"_"+key]:.3f}' if key.endswith('_s') else f'{100*row[arm+"_"+key]:.2f}' for arm in 'AB') for key in metrics]
        rows.append('| '+TITLE[panel]+' | '+' | '.join(cells)+' |')
    return '\n'.join(rows)


def external():
    results = ['| Panel | Restricted A / B (s) | Restricted Δ [CI] (s) | Full Δ [CI] (s) |','|---|---:|---:|---:|']
    primary = TABLE.loc['restricted']
    for panel,key in zip(PANELS,LABELS,strict=True):
        results.append(f'| {TITLE[panel]} | {primary[key+"_A"]:.4f} / {primary[key+"_B"]:.4f} | {comparison(primary,key)} | {comparison(TABLE.loc["full"],key)} |')
    regions = ['| Panel | Region | A / B MAE (s) | Δ [95% CI] (s) | Global K (s) |','|---|---|---:|---:|---:|']
    seeds = []
    for panel in ['CEED','PNSN']:
        total = FORCED.query('panel==@panel and scope=="all" and decoder=="restricted"').iloc[0]
        values = SEED.query('panel==@panel and scope=="all" and decoder=="restricted" and arm=="B-A"').sort_values('seed')
        assert len(values)==3 and (values.MAE_s<0).all()
        seeds.append(panel+': '+', '.join(f'{value:+.4f}' for value in values.MAE_s)+' s')
        for scope in REGIONS:
            row = BOOT.query('panel==@panel and scope==@scope and decoder=="restricted" and metric=="MAE_s" and seed=="mean3"').iloc[0]
            regions.append(f'| {panel} | {scope} | {row.A:.4f} / {row.B:.4f} | {row.delta:+.4f} [{row.lower:+.4f}, {row.upper:+.4f}] | {total["delta_K_"+scope+"_s"]:+.4f} |')
    text = f'''# E7 · Frozen PhaseNet on CEED and PNSN

Training B lowered restricted-pick MAE by **{-primary.CEED:.3f} s on CEED** and **{-primary.PNSN:.3f} s on PNSN**. Both edges improved, but interior MAE increased on both networks. The direction agreed across all three seeds and both decoders for the overall comparison. No training, epoch selection or tuning used external data.

## Completed Table 4 comparison

Δ = B − A. Negative Δ favors B for errors. The primary search includes samples 7–2,993; the secondary search includes 0–3,000. Both use the earliest maximizing P sample on the 100 Hz grid, not a 250-bin readout. CRLBD columns are two evaluation rules on the same 7,979 audit records, not the training arms. Intervals are 97.5% for CRLBD and 95% elsewhere.

{chr(10).join(results)}

Primary B − A by seed (20261106, 20261107, 20261108): {'; '.join(seeds)}.

## Where the aggregate gain comes from

{chr(10).join(regions)}

Leading means P <3 s, interior [3,27) s and trailing ≥27 s. Within-region scores rebuild the event → record → window hierarchy. K uses the original global weights times that region’s window-level error differences, so only K sums to the global Δ. The `all` rows hold K for each region. The external CSVs also give all six position bins, weighted MedAE, Q95, Q99, inclusive 0.5 s hits, and gross errors >5 s. Weighted quantiles use the first error at which cumulative mass reaches the requested fraction, with extended-precision summation for boundary ties. A rational-weight check resolved the CEED leading B/20261108 restricted Q95 boundary at 28.162 s.

## Detection at 0.30

Entries are A / B. Thresholding accepts the full-window P maximum, not a first crossing. A miss counts against success, but never receives a timing error. The two detected subsets differ.

{detection_table(['CEED','PNSN'])}

## Data and verification

- The sealed EXP-113 ledger fixed A epochs 10, 16, 13 and B epochs 15, 6, 15 in seed order. The original SeisBench 0.12.3 implementation checked each checkpoint hash, epoch, context and model source. Inference used raw FP32 ZNE, 3 × 3,001 samples at 100 Hz, `annotate_batch_pre` with per-component sample standard deviation, no additional padding, filtering, rescaling or NaN replacement. All crops were finite and nonconstant.
- CEED: all 17 source members hash-verified. The original Arrow reader converted ENZ to ZNE, checked parent pointers and sliced `[window_start:window_start+3001]`. The output preserves 141,842 windows from 71,280 records in manifest order. PNSN: all 71,508 records/windows from four little-endian FP32 shards, already ZNE. The original reader joined `pm_row_idx`, `local_slot` and `window_id`, verified each raw digest and reproduced all 24 ordered EXP-113 raw-shard digests. Zero drops.
- Each checkpoint reproduced 256 CRLBD restricted and 256 BR windows in four spaced batches per panel. The largest N/P/S probability difference was {REFERENCE['max_abs_diff']:.1f}; no P/S picks differed. The fastest verified layout on a 48-core node was 12 processes × 4 threads. Full float32 P curves remain on `hpc:~/projects/JEPA_ESIN_V2_20261220/E7/probs/`. All 18 original NPS arrays were independently reduced and compared against the original P decoders.
- Weights sum to one and match the published hierarchy. Average the three fitted models’ scalar scores equally, never their predicted samples. Conditional hit in the summary is mean success / mean detection; the mean of per-seed ratios is also provided. Reported conditional MAE follows EXP-113’s mean of per-seed conditional MAEs.
- Paired percentile intervals condition on the fitted models. CEED/PNSN use 10,000 crossed Poisson draws with station multiplicity normalized inside event, preserving CEED published event components and station maps. The original C control intervals reproduced within 1e−11. Edge and six-bin draws use the matching published schedules; the additional interior uses the all-panel seed schedule on the restricted population. CRLBD uses 5,000 event draws and fixed-grid BR 2,000 event × station Poisson draws. All 18 original PhaseNet forced MAE interval pairs matched within {CHECKS['forced_exp113']['max_abs_endpoint_diff']:.2g} s.
- `per_seed` contains A, B and B−A rows. `summary` gives arm values and deltas. `bootstrap` has per-seed and `mean3` intervals. `threshold` rows are separate from forced picks; irrelevant columns are blank. Rates in CSVs are fractions. The E3 report gives all thresholds and denominator caveats.
'''
    (E7/'E7_phasenet_external_report.md').write_text(text,encoding='utf-8')


def thresholds():
    assert BR.loc[BR.tau<=.7,'all_four_directions'].all()
    assert BR.loc[BR.tau<=.8,'B_more_success_500ms'].all()
    assert BR.loc[BR.tau==.9,'delta_success_500ms'].iloc[0]==0
    for panel in ['CEED','PNSN']:
        for metric in ['detection_rate','success_500ms']:
            selected = BANDS[(BANDS.panel==panel)&(BANDS.metric==metric)]
            assert len(selected)==14 and (selected.lower>0).all()
    intervals = ['| τ | Δ detection (pp) | Δ success (pp) | Δ conditional hit (pp) | Δ conditional MAE (s) |','|---|---:|---:|---:|---:|']
    for tau in [.1,.2,.3,.5,.7]:
        cells = []
        for metric in ['detection_rate','success_500ms','conditional_hit_500ms','conditional_MAE_s']:
            row = BANDS.query('panel=="BR" and tau==@tau and metric==@metric').iloc[0]
            factor = 1 if metric.endswith('_s') else 100
            cells.append(f'{row.delta*factor:+.3f} [{row.lower*factor:+.3f}, {row.upper*factor:+.3f}]')
        intervals.append(f'| {tau:.2f} | '+' | '.join(cells)+' |')
    text = f'''# E3 · PhaseNet threshold sensitivity

**BR’s four-way trade-off holds at the 12 evaluated thresholds from 0.05 through 0.70, not over the entire grid.** Training B detects more windows and succeeds more often within 0.5 s overall. Among detections, A has the higher 0.5 s hit rate and lower MAE. The two highest thresholds leave too few detections for the same conclusion. These are discrete comparisons, not estimated continuous crossover points.

## Reference operating point, τ = 0.30

Each cell is A / B. The CRLBD and BR results reproduce EXP-113 §4. The maximum absolute discrepancy in {CHECKS['tau030_exp113']['numeric_checks']} unrounded checks was {CHECKS['tau030_exp113']['max_abs_diff']:.2g}. All 36 original interval pairs matched within {CHECKS['tau030_exp113']['max_abs_endpoint_diff']:.2g} percentage points.

{detection_table(PANELS)}

## BR fixed grid: B − A and paired 95% intervals

{chr(10).join(intervals)}

- B detects more at every grid point. Its unconditional success advantage runs through 0.80; the pointwise 95% interval excludes zero only through 0.60. At 0.90 both arms have zero successes.
- A’s conditional hit advantage through 0.70 has an interval strictly below zero for B − A only at 0.15 and 0.45. At 0.30 the interval narrowly includes zero. Conditional MAE is higher for B through 0.70, but intervals include zero at 0.45 and 0.70.
- At 0.80 there are only 4 A and 28 B detections across all seed–window pairs. Conditional hit reverses (0% vs 6.84%); one A seed has no detections, so its three-seed mean conditional MAE is undefined. At 0.90 A detects nothing, B detects just two windows and neither succeeds. A conditional hit and the paired contrast are undefined. Blank values are not zero.

## External networks

On **CEED and PNSN**, B improves detection and unconditional 0.5 s success at all 14 thresholds, with positive pointwise lower bounds. Neither network shows uniform superiority on conditional measures.

- CEED: B has higher conditional hit through 0.60; A leads at 0.70, 0.80 and 0.90. B has lower conditional MAE through 0.50 and A from 0.60 onward.
- PNSN: B has higher conditional hit through 0.50 and A from 0.60 onward. B has lower conditional MAE through 0.30 and again at 0.90; A leads from 0.35 through 0.80. At 0.30 the MAE difference is small and its interval includes zero. None of the high-threshold reversals favoring A on these two networks excludes zero at 95%.

## Estimands and reproducibility

The grid is {', '.join(f'{tau:.2f}' for tau in BR.tau)}. We use the first global maximum of the FP32 P channel over samples 0–3,000, accepted when the peak is ≥τ using the original FP32 comparison. Errors use integer nanoseconds, with inclusive 0.1, 0.5 and 1.0 s limits. Each evaluation window contains a known P. Detection and unconditional success use every window; conditional metrics retain the original weights only on detections and renormalize. Misses get no timing error. Because A and B select different windows, conditional hit is not continuous-stream precision or a false-alarm measure.

Scores use event-equal, then record-equal, then window-equal weights, recomputed within each region. The five panels include both CRLBD rules. BR and expanded CRLBD additionally report leading (<3 s), interior ([3,27) s) and trailing (≥27 s) strata. Per-seed rows include B − A. `mean3` averages three scalar estimates, with one distinction: the reference conditional hit rate is the ratio of equal-seed mean success to mean detection. `conditional_hit_500ms_seed_mean` reports the mean of seed ratios. `conditional_MAE_s` is the EXP-113 mean of seed-conditional MAEs; `conditional_MAE_pooled_s` additionally pools the detected mass. Conditional MedAE and Q95 are weighted inverse-CDF quantiles per seed. A missing seed estimate makes its strict three-seed average undefined.

Paired resampling reuses the same weights across arms, seeds and thresholds. CRLBD uses 5,000 event draws (97.5%); CEED/PNSN use 10,000 crossed Poisson draws with published grouping (95%); BR uses 2,000 crossed Poisson draws (95%). Models are fixed. Intervals are pointwise, not simultaneous or seed-resampled. `valid_draws` counts draws with both arms defined; no conditional interval is computed for zero valid draws. Sparse-tail intervals are descriptive. The BR figure suppresses shading below 95% valid draws. Rates and differences in the CSVs are fractions, timing errors are seconds, and pp denotes percentage points here.

`Fig_E3_multithreshold_curves.pdf` compares the five panels. `Fig_E3_BR_detection_precision_tradeoff.pdf` separates BR coverage, unconditional success and conditional timing. Lines connect measured points only. `E3_verification.json` binds the input curves, checkpoint-derived predictions, source hashes and transfer checks.
'''
    (E3/'E3_multithreshold_report.md').write_text(text,encoding='utf-8')


if __name__=='__main__':
    external()
    thresholds()
