from e1 import (BIN_NAMES, CENTER, EXTRA, ORACLE, OUT, PANELS, PRETRAINED, ROOT, SCRATCH,
                TCNS, WORK, load_csv, np, pd, read_json, save_json, sha)
from pathlib import Path
import subprocess
import sys
import pymupdf
import matplotlib

NAMES = dict(zip(PANELS, ['BR fixed', 'BR dense', 'CRLBD restricted', 'CRLBD expanded', 'CEED', 'PNSN']))
MODELS = TCNS + EXTRA + SCRATCH + PRETRAINED
LABELS = {CENTER: 'Fixed center', ORACLE: 'Oracle (evaluation only)', 'Train_A_event': 'Train A, event',
          'Train_B_event': 'Train B, event', 'Train_A_unweighted': 'Train A, record', 'Train_B_unweighted': 'Train B, record',
          'PhaseNet_restricted': 'Scratch restricted', 'PhaseNet_full': 'Scratch full', 'PhaseNet_250': 'Scratch 250',
          'PhaseNet_original_250': 'Original 250', 'PhaseNet_original_dense': 'Original 100 Hz',
          'PhaseNet_instance_250': 'INSTANCE 250', 'PhaseNet_instance_dense': 'INSTANCE 100 Hz'}


def label(model):
    return LABELS.get(model, model.replace('_', ' '))


def pct(value):
    if abs(value) < 1e-12:
        return '0.00%'
    if abs(value) < .00005:
        return f'{100 * value:.6f}%'
    return f'{100 * value:.2f}%'


def ci(row):
    return f'{row.estimate:+.4f} [{row.lower:+.4f}, {row.upper:+.4f}]'


def report(checks):
    lines = []
    def text(content):
        lines.extend([content.strip(), ''])

    def table(headers, values):
        lines.append('| ' + ' | '.join(headers) + ' |')
        lines.append('|:--|' + '--:|' * (len(headers) - 1))
        for row in values:
            assert len(row) == len(headers)
            lines.append('| ' + ' | '.join(map(str, row)) + ' |')
        lines.append('')

    def summaries(name):
        data = load_csv(name)
        return data[data.seed.isin(['single', 'mean3'])].set_index(['panel', 'model', 'arm']).sort_index()

    primary = summaries('model_vs_prior_baselines')
    dist = summaries('position_distribution')
    mismatch = summaries('waveform_mismatch_diagnostic')
    trials = load_csv('position_prior_bootstrap')
    trials = trials[trials.seed.isin(['mean3', 'single'])].set_index(['panel', 'model', 'arm', 'metric', 'level_pct']).sort_index()
    gap = load_csv('AB_decomposition').set_index(['panel', 'model', 'seed'])
    radial = load_csv('center_contraction').set_index(['panel', 'model', 'seed'])
    grid = load_csv('grid_sensitivity')
    oracle = load_csv('oracle_constant_reference').set_index('panel')
    positions = load_csv('19_position_vs_baselines')
    groups = load_csv('region_bin_K')
    text('# E1 · Does a lower P-pick MAE mean better onset recognition?')
    text('ESIN V2.0 · 20 December 2026 · Frozen-prediction analysis. No retraining, inference, label changes or manuscript edits. Times and errors are seconds. Positive B − A favors A on MAE.')
    text('''**On BR fixed grid, the A–B ranking is largely explained by where each model places its picks.** For CZ, A has MAE 7.147708 and B 8.915984. The observed gap is +1.768276 [1.3212, 2.3021]. Breaking the match between each prediction and its label while preserving both weighted distributions leaves +1.726223 s (97.62% of that gap). Of this, +1.720712 s, or 97.31% of the observed gap, is associated with distance from 15 s after symmetrizing early and late positions. These are descriptive ratios, not causal fractions.

**Both CZ models still use information associated with the true pick.** Correct pairing reduces MAE by 2.5911 s for A and 2.5490 s for B. The B − A difference in those gains is −0.0421 [−0.3035, +0.2479]. There is no clear evidence here for greater alignment under A. The two 0.5 s hit rates are 13.74% and 13.80%, despite their 1.77 s MAE gap. A is concentrated *inside* the window, not tightly at 15 s.

**The benchmark changes with the placement design.** BR fixed has an oracle at 15.007301 s, only 0.00000271 s better in MAE than the center. The dense-shift oracle is at 19.999987 s. Both CZ arms beat that oracle on dense shifts; on fixed windows A’s comparison with the center includes zero and B is worse. On expanded CRLBD, CEED and PNSN, the greater B alignment gain more than offsets its higher marginal risk.''')
    text('## 1. Data and waveform-free references')
    text('The panels are separate evaluation designs, not independent cohorts to pool. CRLBD A and B use the same 7,979 audit records under different crops; training strategy A/B is a separate factor. The BR designs overlap in source records. Only existing, matched predictions are scored.')
    table(['Panel', 'Events', 'Stations', 'Records', 'Windows', 'Prediction streams'],
          [[NAMES[panel]] + [f'{summary[key]:,}' for key in ['events', 'stations', 'records', 'windows', 'prediction_streams']]
           for panel, summary in checks['panels'].items()])
    text('The CRLBD train-only filter returned exactly 95,921 distinct records from 8,350 events. Both sample columns equal record P minus crop start, at 100 Hz, and agree with the EXP-113 frame. Event-equal inverse record counts match the training objective. Record-equal sensitivity gives different medians for **both** strategies. The priors are computed once, never from evaluation windows.')
    table(['Strategy', 'Weighting', 'Sample range', 'Median sample', 'Median (s)', 'Mass below', 'Mass through'],
          [[row.arm, row.weighting, f'{row.min_sample}–{row.max_sample}', row.median_sample, f'{row.median_s:.2f}',
            f'{row.mass_below:.9f}', f'{row.mass_through:.9f}'] for row in load_csv('training_priors').itertuples()])
    text('For a window i, wᵢ = 1/(number of events × records in its event × windows for that record). R(c) = Σᵢ wᵢ |tᵢ − c|. The weighted median minimizes this convex risk; the reported minimizer uses evaluation labels and is an **oracle reference, not a deployable baseline**. The table reports MAEs, except for the oracle-position column. A’s event-weighted constant and the center coincide.')
    rows = []
    for panel in PANELS:
        rows.append([NAMES[panel]] + [f'{primary.loc[panel, model, "reference"].MAE_s:.8f}' for model in [CENTER, 'Train_A_event', 'Train_B_event', 'Train_A_unweighted', 'Train_B_unweighted']] +
                    [f'{oracle.loc[panel].oracle_s:.6f}', f'{oracle.loc[panel].oracle_MAE_s:.8f}'])
    table(['Panel', '15.00', 'A 15.00', 'B 15.06', 'A 14.99', 'B 15.04', 'Oracle c*', 'Oracle MAE'], rows)
    assert (oracle.snapped_oracle_s == oracle.best_grid_s).all()
    text('The frozen TCN candidates are samples 7 + 12k, k = 0,…,248, followed by 2,993 (last spacing 10, not 12). Snap by nearest absolute distance, lower on ties. The 15.00 s center snaps to 14.95; 15.06 snaps to 15.07. All six snapped oracle medians also minimize risk over the actual grid, checked by enumeration. Each curve includes all 2,987 centisecond candidates from 0.07 through 29.93, all 250 grid points and any off-centisecond oracle. The sensitivity maxima below cover all six constants, including the two unweighted priors.')
    table(['Panel', 'Snapped c*', 'Best grid MAE', 'Largest absolute shift', 'Largest absolute MAE change'],
          [[NAMES[panel], f'{oracle.loc[panel].snapped_oracle_s:.2f}', f'{oracle.loc[panel].best_grid_MAE_s:.8f}',
            f'{subset.shift_s.abs().max():.6f}', f'{subset.MAE_change_s.abs().max():.8f}'] for panel, subset in grid.groupby('panel', sort=False)])
    text('The largest MAE change from snapping is 0.037308 s (PNSN center and A prior). The change cannot exceed the position displacement by the L1 triangle inequality. This small sensitivity does not make a 15 s center appropriate for every network: the PNSN oracle improves MAE by 4.785485 s over the center.')
    text('![Weighted constant risk by evaluation design](Fig_E1_L1_geometric_risk.png)')
    text('**Figure 1.** Full weighted risk on a common scale. Diamonds use the exact continuous minimizer, labelled to 0.01 s; dashed lines mark the deployable center. These empirical curves are deterministic summaries, not fitted smoothers.')
    text('## 2. What remains after breaking the waveform–label match?')
    text('''For each fitted model, M = Σᵢ wᵢ |pᵢ − tᵢ| is paired MAE. S = Σᵢⱼ wᵢ wⱼ |pᵢ − tⱼ| = Σᵢ wᵢ R(pᵢ) is the exact mismatched MAE. It keeps the model’s **entire** prediction distribution but samples prediction and label independently, including possible chance matches. G = S − M is the pairing or “waveform” gain. It measures association, not necessarily waveform causation. For a constant, S = M and G = 0. The identity is **ΔM = ΔS − ΔG**, with every Δ defined as B − A.

To isolate distance from 15 s, write Rₑ(p) = [R(p) + R(30 − p)]/2 and Rₒ(p) = [R(p) − R(30 − p)]/2. Rₑ is convex, symmetric and nondecreasing in |p − 15|. Averaging these two terms over picks and differencing B − A gives the radial and directional columns. Their sum is ΔS; the directional term captures early/late asymmetry. Reflections use the empirical label distribution, even for full-window picks outside 0.07–29.93. This is a decomposition of the loss, not a new picker.''')
    for panel in ['BR', 'BR_dense']:
        text('### ' + NAMES[panel] + ' · paired decomposition')
        rows = []
        for model in TCNS + EXTRA + SCRATCH:
            if (panel, model, 'mean3') not in radial.index:
                continue
            row = radial.loc[panel, model, 'mean3']
            rows.append([label(model), ci(trials.loc[panel, model, 'B-A', 'Delta_B_minus_A_s', 95]),
                         f'{row.geometric_gap_s:+.5f}', f'{row.radial_gap_s:+.5f}', f'{row.directional_gap_s:+.5f}',
                         ci(trials.loc[panel, model, 'B-A', 'gain_gap_s', 95]), pct(row.geometric_gap_s / row.actual_gap_s)])
        table(['Model', 'ΔM [95% CI]', 'ΔS', 'Radial', 'Directional', 'ΔG [95% CI]', 'ΔS / ΔM'], rows)
    text('''On fixed BR, the radial CZ gap is +1.7207 [1.3511, 2.1245] and the directional term is +0.0055 [−0.0418, 0.0686]. The three seed-specific paired gaps are +1.7125, +1.4175 and +2.1749; the gain gaps have mixed signs. Scratch full-window PhaseNet has a **larger** gain under B (+0.4057 [0.1920, 0.6333]) but also much larger independent risk. A ratio above 100% denotes cancellation, not a probability or an attribution bound. Avoid interpreting ratios when ΔM is near zero or its interval spans zero, especially dense C and Z.

On dense CZ, the directional term is −0.5238 [−0.7849, −0.2188]. B’s tendency to pick late is less costly on this late-heavy design. B also has a higher 0.5 s hit rate (16.49% vs 12.33%) and fewer errors above 5 s (45.30% vs 49.46%), yet a worse MAE and Q95. The ranking depends on the loss.''')
    text('### Same CZ models across evaluation designs')
    rows = []
    for panel in PANELS:
        row = gap.loc[panel, 'CZ', 'mean3']
        level = 97.5 if panel.startswith('CRLBD') else 95
        rows.append([NAMES[panel], *[f'{primary.loc[panel, "CZ", arm].MAE_s:.6f}' for arm in 'AB'],
                     ci(trials.loc[panel, 'CZ', 'B-A', 'Delta_B_minus_A_s', level]), f'{row.geometric_gap_s:+.5f}',
                     *[f'{mismatch.loc[panel, "CZ", arm].waveform_gain_s:.5f}' for arm in 'AB'], f'{row.gain_gap_s:+.5f}'])
    table(['Panel', 'A MAE', 'B MAE', 'ΔM [primary CI]', 'ΔS', 'G(A)', 'G(B)', 'ΔG'], rows)
    text('CRLBD intervals here are 97.5%; others are 95%. The PNSN B skill drops from 91.41% against center to 80.52% against its oracle. On all three non-BR networks the favorable absolute accuracy is not explained by the marginal position distribution alone.')
    text('## 3. Prediction concentration on BR')
    text('The test contrasts B minus A in weighted mean distance from 15 s and in interior probability, using the same paired BR draws. A positive distance contrast means B is farther away. Interior = [3,27); central = [10,20). All BR estimates below average statistics over three seeds, not picks.')
    for panel in ['BR', 'BR_dense']:
        rows = []
        for model in TCNS + EXTRA + SCRATCH:
            if (panel, model, 'A') not in dist.index:
                continue
            arms = [dist.loc[panel, model, arm] for arm in 'AB']
            rows.append([label(model), ' / '.join(pct(row.interior) for row in arms), ' / '.join(pct(row.central10) for row in arms),
                         ' / '.join(f'{row.std_s:.3f}' for row in arms), ' / '.join(f'{row.W1_to_true_s:.3f}' for row in arms),
                         ci(trials.loc[panel, model, 'B-A', 'abs_from_center_gap_s', 95])])
        table([NAMES[panel], 'Interior A / B', 'Central A / B', 'SD A / B', 'W1 to truth A / B', 'Distance gap [95% CI]'], rows)
    text('Fixed CZ has 98.26% vs 55.54% interior mass (B − A −42.71 percentage points, 95% CI −51.26 to −35.11), but only 28.97% vs 21.46% in the central ten seconds. The true central fraction is 33.91%. A’s SD is 8.15 s, and its mean distance from 15 s is 7.41 s. This is avoidance of the edges relative to B, **not collapse to a constant**. B puts 35.02% at or beyond 27 s versus 0.76% for A. W1 describes marginal transport distance, not pairing accuracy. Training W1 uses the event-weighted A/B priors.')
    text('![BR marginal densities](Fig_E1_prediction_position_density.png)')
    text('**Figure 2.** Weighted histograms without smoothing. Panels a–d compare the frozen TCNs; e uses full-window scratch PhaseNet; f uses 100 Hz pretrained decoders. Shading marks the edges. Each 1 s bin joins two 0.5 s source bins, with 30 s included in the last. All other streams are in the density CSV.')
    text('## 4. Model-by-model results')
    text('Skill is 1 − MAE / reference MAE, displayed as a percentage. Negative means worse. Hit is absolute error ≤0.5 s; gross is >5 s. The final columns give exact independent-pair error and gain, not a Monte Carlo point estimate. A/B models use three fits each; pretrained rows are single streams. `CZ_static` and `CZ_match` share their A predictions. Scratch is PhaseNet trained from scratch, with 100 Hz forced argmax on [7,2993] or [0,3000] samples, plus archived 250-candidate decoding. No threshold-conditioned scores are substituted.')
    text('![Paired comparisons on BR](Fig_E1_model_baseline_comparison.png)')
    text('**Figure 3.** In a–c negative contrasts favor the model over 15 s. Panel d compares observed gaps with the gap under independent pairing. Each segment is a paired 95% interval, not seed dispersion. The horizontal scales differ by panel. On fixed BR, C-A improves on the center by 1.2818 s (model minus center −1.8438 to −0.7562); CZ-A’s −0.2863 [−0.9464, +0.1998] is less conclusive. The lowest dense MAE among available streams is 6.0144 s for pretrained Original 250.')
    for panel in PANELS:
        text('### ' + NAMES[panel])
        rows = []
        for model in [CENTER, 'Train_B_event', ORACLE] + MODELS:
            for arm in ['reference', 'A', 'B', 'pretrained']:
                key = (panel, model, arm)
                if key not in primary.index:
                    continue
                value, diagnostic = primary.loc[key], mismatch.loc[key]
                rows.append([label(model) + (' ' + arm if arm in ['A', 'B'] else ''), f'{value.MAE_s:.6f}',
                             pct(value.Skill_center), pct(value.Skill_oracle), f'{value.MedAE_s:.4f}', f'{value.Q95_s:.4f}',
                             f'{value.Q99_s:.4f}', pct(value.hit_0p5), pct(value.gross_gt5), f'{diagnostic.shuffled_MAE_s:.5f}',
                             f'{diagnostic.waveform_gain_s:.5f}'])
        table(['Model', 'MAE', 'Skill 15', 'Skill c*', 'MedAE', 'Q95', 'Q99', 'Hit', 'Gross', 'S', 'G'], rows)
    text('## 5. Where the BR gap comes from')
    text('Within each subset, weights are rebuilt using only represented events, records and windows. K is the sum of the **original global** weights times the window-level B minus A difference in absolute losses. Only K is additive. Leading is below 3 s, interior is [3,27), trailing is ≥27 s. Six bins additionally split the interior at 4, 8 and 12 s. The tables below use actual reference times. Separate nominal dense summaries reproduce the historical bins; rounding around boundaries changes membership. Empty restricted CRLBD edges are recorded in the support CSV with zero mass and no invented MAE.')
    subset = groups.query("model=='CZ' and seed=='mean3' and axis=='actual'").set_index(['panel', 'scope'])
    rows = []
    for group in ['leading', 'interior', 'trailing', *BIN_NAMES]:
        records = [subset.loc[panel, group] for panel in ['BR', 'BR_dense']]
        rows.append([group.replace('<', '&lt;')] + [entry for row in records for entry in [pct(row.weight_share), f'{row.within_B_minus_A_s:+.6f}', f'{row.K_s:+.6f}']])
    table(['CZ group', 'Fixed mass', 'Fixed Δ', 'Fixed K', 'Dense mass', 'Dense Δ', 'Dense K'], rows)
    text('Fixed CZ’s interior contributes +1.693727 s of +1.768276 s. Leading (+0.430373) and trailing (−0.355825) nearly cancel. On dense windows, trailing contributes −1.122867 s. Do not sum the three-region and six-bin partitions together.')
    text('### Nineteen true dense offsets')
    text('Positions are nominal target offsets, not rounded labels. Within each position, errors use the actual nanosecond P offset. Center and oracle columns apply the **same panel-level** constants to every position. The A/B crossover for CZ occurs between the 24 and 26 s targets. At 15 s the center nearly matches the label by construction; at 20 s the dense oracle does. This cannot be extrapolated to an unknown position.')
    rows = []
    for target, section in positions[positions.seed.isin(['mean3', 'single'])].groupby('target_offset_s'):
        section = section.set_index(['model', 'arm'])
        def score(model, arm):
            return f'{section.loc[model, arm].within_MAE_s:.4f}'
        rows.append([f'{target:g}', int(section.windows.iloc[0]), score(CENTER, 'reference'), score(ORACLE, 'reference'),
                     *[' / '.join(score(model, arm) for arm in 'AB') for model in TCNS],
                     *[score(model, 'pretrained') for model in PRETRAINED]])
    table(['Target', 'n', '15 s', 'c*', 'Z A / B', 'C A / B', 'CZ A / B', 'Orig 250', 'Orig 100 Hz', 'INST 250', 'INST 100 Hz'], rows)
    text('**Coverage limit.** EXP-113 did not produce predicted arrays on BR dense windows. Its scratch and ablation models cannot be scored at the 19 actual recrops without new inference. `E1_fixed_nearest19_sensitivity.csv` instead assigns the 11,640 *fixed* windows to the closest nominal target by actual t (ties to lower target), including scratch and all controls. Midpoint boundaries, support, weights, baseline contrasts and panel identifiers are explicit. This sensitivity does not substitute for within-record recropping, and no proxy appears in the dense table.')
    text('## 6. What a reviewer can infer')
    text('''**Could a constant explain all BR performance?** No. Fixed C-A’s advantage over center excludes zero, and both CZ arms benefit from true pairing. Yet fixed CZ-A does not decisively outperform the center. Skill and hits should be shown together: a constant has 3.76% fixed hits, versus 13.74% for CZ-A and 25.91% for pretrained Original 100 Hz.

**Does the gap prove one strategy recognizes waveforms better?** No. The shuffling contrast destroys all dependence, including station, event, crop construction, implicit position cues and signal quality. It is not a waveform intervention and does not identify low SNR as a cause. Nonzero gains for both models can coexist with a gap mostly predictable from their marginals.

**Is this an artifact of scoring only the center or of decoder quantization?** The oracle, training medians, grid-snapped constants and full risk curves address different estimands. The scratch full, restricted and grid-250 gaps on fixed BR are +2.2608, +2.2602 and +2.2575 s. The rankings persist. The oracle uses evaluation labels; it must not be selected for deployment.

**Does a positive gain imply detection or generalization?** No. Every tested window contains P; forced picking has no abstention. Nothing here estimates false alarms on continuous data. Only 13 stations contribute to BR, and the bootstrap conditions on the fitted models. Intervals are descriptive, not multiplicity-adjusted. Seed averages are not independent replicates.''')
    text('## 7. Reproduction and verification')
    text('''- **Arithmetic.** Integer nanoseconds for labels and 100 Hz samples × 10,000,000 for picks. Errors are absolute before averaging. Inverse empirical CDF quantiles use the first cumulative weight reaching the requested probability, consistent with EXP-110. Inclusive hits at 0.1/0.5/1.0 s; strict gross thresholds at 2/5/10 s. CSV rates and skills are fractions. Statistics, including SD, quantiles and W1, are calculated per seed (20261106/07/08), then averaged equally (`mean3`); `single` denotes one reference or pretrained stream. No ensemble picks.
- **Sampling.** CRLBD resamples sorted events with replacement 5,000 times (PCG64 seed 2026120601); report 97.5% and 95%. Both crops use the same draws. BR uses 2,000 independent Poisson(1) event and station multipliers, applied to original hierarchical weights with positive-mass renormalization. Fixed seed 2026121606; pooled dense has no frozen all-window CI, so E1 uses a new fixed seed 2026121710. The 19 offset-specific streams use published seeds 2026121406–1424. CEED and PNSN each use 10,000 crossed draws from the release generators: preserve CEED component/station maps and PNSN rank streams; renormalize resampled records within event, then normalize surviving event mass. External intervals are 95%. All limits are linear percentile endpoints with common draws across methods, strategies and seeds. Skills use draw-specific losses. Primary oracle contrasts freeze the observed panel median; `MAE_minus_refitted_oracle_s` reoptimizes it per draw as sensitivity. BR geometric and gain intervals recompute both marginals with the same weights on each draw.
- **Random pairing.** Exact product-weighted risk is primary. A separate 200-shuffle check independently samples each marginal by equal-probability CDF strata, then randomly permutes label indices. This avoids uniform-row bias when windows have unequal weights. There are 11,640 pairs per repeat on fixed BR and 8,192 elsewhere, PCG64 seeds 2026122001–06 in panel order. No Monte Carlo is needed for constants. The Monte Carlo SE is a numerical check, not sampling uncertainty.
- **Inputs.** Frozen b40 Z/C/CZ predictions, not CPU replay or legacy Original TCN controls. All common BR detail and frozen columns agree exactly. The four pretrained dense-shift streams come from the SHA-verified EXP-110 dense picks, linked by window, record, station, event, UTC and offset. CEED adds four matched streams from the sealed EXP-111 JOIN; common columns, B-CZ predictions and component maps agree. PNSN has only the pretrained 100 Hz streams; neither CRLBD panel has matched pretrained streams in the supplied data. EXP-113 controls cover all but dense BR; scratch covers BR fixed and the two CRLBD crops. All 18 archived decoder files match their receipts, row IDs and the restricted/full NPZ arrays. No predictions were imputed. Zero missing predictions applies only to supported streams.''')
    errors = checks['checks_max_abs']
    counts = checks['checks_count']
    text(f'''**Verification.** {counts['weights']:,} weights matched exactly. {counts['published_MAE_s']:,} comparisons with published machine-readable MAEs (including repeated checks across sources) differed by at most {errors['published_MAE_s']:.3g} s. This is below 10⁻⁶ s. The rounded narrative in EXP-113 is not used as a precision target. All 39 matched full-panel B−A intervals and 171 position intervals reproduced. Independently averaging windows, then records and events gave a maximum MAE deviation of {errors['independent_nested_MAE']:.3g} s. Independently integrating Fₚ(1−Fₜ) + Fₜ(1−Fₚ) over merged supports verified all {counts['independent_CDF_integral_shuffle']} mismatch risks to {errors['independent_CDF_integral_shuffle']:.3g} s. The largest Monte Carlo discrepancy was {checks['maximum_shuffle_MC_SE_units']:.2f} simulation SEs. Radial replay differed by at most {errors['radial_grid_replay']:.3g} s; contribution closure error was at most {errors['K_or_contribution_closure']:.3g} s. No nonfinite or missing CSV cells.''')
    table(['Panel', 'Maximum published MAE difference (s)'], [[NAMES[panel], f'{value:.4g}'] for panel, value in checks['published_MAE_max_s_by_panel'].items()])
    text('''**Reproduce.** From `work/esin_v2_20261220/E1`, run `python -B` on each of `inputs.py`, `score.py`, `bootstrap.py`, `positions.py`, `radial.py`, `verify.py`, `figures.py`, `report.py` in order. The first step uses read-only hpc transfers only for missing, sealed parquet inputs; all computation is local. Figure QA uses the installed nature-figure Python tools. The environment, source and input hashes are in `E1_verification.json`. Figures are vector PDFs with editable SVG, PNG previews and 600 dpi TIFF copies.

**Reading the tables.** Join by panel/model/arm/seed; filter bootstrap by metric and level. `BR` means fixed, `BR_dense` means recropped; `CRLBD_A` is restricted, `CRLBD_B` expanded. The `_grid250` suffix on a constant means snapped, not retrained. All grid variants use continuous center and oracle denominators. The full tables retain unrounded numerical precision and every seed. The grouped tables report within-group MAEs and additive contributions; `axis=actual` matches parquet bins, `nominal` matches the published dense design. W1 and pairing gain answer different questions.''')
    table(['Source table', 'Rows'], [[f'`{name}`', f'{count:,}'] for name, count in checks['csv_rows'].items()])
    (OUT / 'E1_position_prior_report.md').write_text('\n'.join(lines), encoding='utf-8')


def seal():
    numeric = read_json(OUT / 'E1_numeric_checks.json')
    assert numeric['status'] == 'PASS'
    report(numeric)
    skill = Path.home() / 'tools/nature-figure/scripts'
    def audit(script, *args):
        result = subprocess.run([sys.executable, '-B', str(skill / script), *map(str, args)], check=True, capture_output=True)
        return result.stdout.decode('utf-8', errors='replace')
    static = audit('validate_figure.py', WORK / 'figures.py', '--backend', 'python', '--strict')
    assert '0 warn, 0 fail' in static
    figures = {}
    for path in OUT.glob('Fig_E1_*.pdf'):
        collision = path.with_suffix('.pdf.collision.json')
        audit('audit_figure_collisions.py', path, '--json-out', collision, '--strict')
        assert read_json(collision)['verdict'] == read_json(path.with_suffix('.alignment.json'))['verdict'] == 'PASS'
        text = audit('audit_pdf_text.py', path)
        assert 'verdict: PASS' in text
        with pymupdf.open(path) as document:
            page = document[0]
            assert len(document) == 1 and not page.get_images() and page.get_drawings()
            figures[path.name] = dict(alignment='PASS', collision='PASS', text='PASS', vector=True,
                                      width_mm=page.rect.width * 25.4 / 72, min_font_pt=float(text.split('minimum found: ')[1].split()[0]))
    assert len(figures) == 3
    for name, digest in numeric['input_sha256'].items():
        assert sha(ROOT / name) == digest
    for name, expected in numeric['csv_rows'].items():
        table = pd.read_csv(OUT / name)
        assert len(table) == expected and not table.isna().any().any() and np.isfinite(table.select_dtypes(include='number')).all().all()
    output = {path.name: dict(bytes=path.stat().st_size, sha256=sha(path)) for path in sorted(OUT.iterdir())
              if path.is_file() and path.name not in ['E1_verification.json', 'E1_SHA256SUMS.txt']}
    numeric.update(figure_checks=figures, generated_files=output, script_sha256={file.name: sha(file) for file in sorted(WORK.glob('*.py'))},
                   scope='Frozen matched streams only. See E1_availability.csv; no scratch or ablation recrops available on BR_dense.')
    numeric['versions'].update(matplotlib=matplotlib.__version__, pymupdf=pymupdf.VersionBind)
    save_json('E1_verification.json', numeric)
    sums = [sha(path) + '  ' + path.name for path in sorted(OUT.iterdir()) if path.is_file() and path.name != 'E1_SHA256SUMS.txt']
    (OUT / 'E1_SHA256SUMS.txt').write_text('\n'.join(sums) + '\n', encoding='utf-8')
    print('Verified and hashed', len(sums), 'artifacts,', len(numeric['csv_rows']), 'CSV files,', len(figures), 'figures.')


if __name__ == '__main__':
    seal()
