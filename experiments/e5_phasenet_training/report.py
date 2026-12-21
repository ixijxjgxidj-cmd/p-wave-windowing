from publish import OUT, HERE, sha, read, support, PANELS, DISPLAY, RULES, LABELS, json


def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','|'+'---|'*len(header)]+['| '+' | '.join(str(value) for value in row)+' |' for row in rows])


def numbers(series):
    return [f'{value:.4f}' for value in series]


def reversal(frame,regime):
    return frame.loc['CRLBD_A','Delta_'+regime]>0 and frame.loc['CRLBD_B','Delta_'+regime]<0


def main():
    config = json.loads((OUT/'E5_static_dynamic_training_config.json').read_bytes())
    ledger = json.loads((HERE/'transport.json').read_bytes())
    for item in ledger['sha256_matched']:
        assert sha(OUT/item['path'].split('/')[-1])==item['sha256']
    data = read('static_dynamic_interactions')
    intervals = read('bootstrap_results')
    exposure = read('epoch_exposure_statistics')
    choices = read('checkpoint_selection')
    points = support(data).set_index('panel')
    sensitivity = support(data,RULES[1]).set_index('panel')
    changes = int((choices.restricted_A_best_epoch!=choices.expanded_B_best_epoch).sum())
    def estimate(panel,name,level=95,rule=RULES[0],decoder='restricted'):
        subset = support(intervals,rule,decoder)
        row = subset[(subset.panel==panel)&(subset.estimand==name)&(subset.level_pct==level)].iloc[0]
        return f'{row.estimate:+.4f} [{row.ci_low:+.4f}, {row.ci_high:+.4f}]'
    text = ['# E5 · Does epoch-wise recropping remove the PhaseNet window-swap reversal?',
            'EXP-116, Worker 4 · E4 checkpoint-selection sensitivity included · hpc `comp` · 20 December 2026']
    if reversal(points,'dynamic') and reversal(points,'static'):
        answer = '**No. The reversal persists with fresh crops.** Restricted evaluation favours policy A, whereas expanded evaluation favours B, under both static and dynamic training.'
    elif reversal(points,'static'):
        answer = '**The original direction of reversal does not persist with fresh crops.**'
    else:
        answer = '**The static contrast did not show the prespecified reversal.** Interpret the two policy effects separately.'
    text += [answer+f" With dynamic crops, B − A is {estimate('CRLBD_A','Delta_dynamic',97.5)} s on restricted windows and {estimate('CRLBD_B','Delta_dynamic',97.5)} s on expanded windows (97.5% paired intervals). The change in interaction, J, is {estimate('CRLBD_swap','J')} s (95%).",
             'All three dynamic seeds show the reversal separately. The interval for J includes zero: the experiment does not resolve a change in reversal strength, but this is not an equivalence test. A fixed crop per record is therefore not necessary for the reversal observed here.',
             '**Reproducibility limit.** The platform configuration, software, training order and frozen inference checks match the reference. Two one-epoch Static-A training replays did not reproduce the archived score bit-for-bit. We retain the original six EXP-113 fits, not the replays. Effects condition on these fits and the six new fits; neither hardware identity nor the absence of numerical variation is proven.',
             '## Primary results',
             'Primary selection uses the same restricted validation windows for all models. Each number is in seconds. Δ = MAE(B) − MAE(A); a negative Δ favours B. D = Δ dynamic − Δ static. Brackets give paired 95% percentile intervals.',
             table(['Panel','Windows','Events','Stations','Static Δ','Dynamic Δ','D'],[[name,*[int(points.loc[panel,field]) for field in ['windows','events','stations']],*[estimate(panel,field) for field in ['Delta_static','Delta_dynamic','D']]] for panel,name in zip(PANELS,DISPLAY)]),
             'The two CRLBD panels contain the same 7,979 records and 696 events. The window-swap interaction I is expanded Δ minus restricted Δ. J is dynamic I minus static I. All three use the same event draw in both windows.',
             table(['Contrast','95% interval','97.5% interval'],[[name,estimate('CRLBD_swap',name),estimate('CRLBD_swap',name,97.5)] for name in ['I_static','I_dynamic','J']]),
             '### Direct changes within policy',
             'Recropping reduced MAE for both policies on CEED and PNSN. Policy A improved more, narrowing B’s advantage. BR behaved differently: dynamic B was 1.1530 s worse than static B on the fixed grid, and the B penalty also increased on the dense shifts. The expanded policy is not uniformly better on external networks.',
             'Negative dynamic-minus-static values indicate smaller MAE. These changes are not B-minus-A effects.',
             table(['Panel','Static A','Static B','Dynamic A','Dynamic B','Dynamic − static A','Dynamic − static B'],[[name,*numbers(points.loc[panel,LABELS]),estimate(panel,'Dynamic_A_minus_Static_A'),estimate(panel,'Dynamic_B_minus_Static_B')] for panel,name in zip(PANELS,DISPLAY)])]
    regions = []
    for panel,name in zip(PANELS+['BR_dense_actual'],DISPLAY+['BR dense, actual P']):
        for region in ['leading','interior','trailing']:
            row = support(data,region=region).set_index('panel').loc[panel]
            contribution = support(data,region=region,metric='K_s').set_index('panel').loc[panel]
            if row.windows:
                regions.append([name,region,int(row.windows),*numbers(row[['Dynamic_A_minus_Static_A','Dynamic_B_minus_Static_B']]),*numbers(contribution[['Delta_static','Delta_dynamic']])])
    text += ['### Position and contribution',
             'Regions use P < 3 s, 3 ≤ P < 27 s, and P ≥ 27 s. BR dense uses the assigned offset for strata and the original unsnapped reference for scoring. `BR_dense_actual` additionally groups the same windows by actual P position, which can fall on either side of 3 or 27 s after sample rounding. Restricted CRLBD contains no edge observations: edge conditional MAE is undefined, not zero. Conditional MAE recomputes hierarchical weights inside a region. K retains the full-panel weights; summing the three K values recovers the full Δ.',
             'On expanded CRLBD, the dynamic leading and trailing regions contributed −0.2204 and −0.3217 s respectively. The interior contributed +0.0362 s. The advantage for B thus comes from the edges, not a uniform improvement across positions.',
             table(['Panel','Region','Windows','Dynamic − static A','Dynamic − static B','Static K','Dynamic K'],regions),
             '## E4 · Sensitivity to the validation window',
             f'{changes} of 12 model selections changed. The B validation windows were rebuilt from the original B starts in `paired.tsv.gz`: EXP-113 substituted A starts in both validation caches. Exactly 8,302 of 8,306 starts differed. No audit or external score selected an epoch.',
             table(['Regime','Arm','Seed','A epoch','A val MAE','B epoch','B val MAE'],[[row.regime,row.arm,row.seed,row.restricted_A_best_epoch,f'{row.restricted_A_val_MAE_s:.4f}',row.expanded_B_best_epoch,f'{row.expanded_B_val_MAE_s:.4f}'] for row in choices.itertuples()]),
             table(['Held-out panel','Static Δ, A select','Static Δ, B select','Dynamic Δ, A select','Dynamic Δ, B select'],[[name,*[estimate(panel,key,rule=rule) for key in ['Delta_static','Delta_dynamic'] for rule in RULES]] for panel,name in zip(PANELS[:3],DISPLAY[:3])]),
             f"Under B selection, static I = {estimate('CRLBD_swap','I_static',rule=RULES[1])}, dynamic I = {estimate('CRLBD_swap','I_dynamic',rule=RULES[1])}, and J = {estimate('CRLBD_swap','J',rule=RULES[1])} s (95%). The dynamic reversal {'is present' if reversal(sensitivity,'dynamic') else 'is not present'} under that rule. Each validation MAE describes its own panel, not a common test loss.",
             '## Decoder and overlap checks',
             'Primary decoding chooses the earliest maximum at integer samples 7–2,993. Full decoding uses 0–3,000. A threshold pick is the full maximum only if its probability is ≥0.30. Misses count as failures in unconditional success. Hit and MAE conditional on detection use detected probability mass only, so selective MAE is not an unconditional error. Times retain integer-nanosecond references and include exactly 0.5 s as success.',
             table(['Panel','Full static Δ','Full dynamic Δ','Threshold static Δ','Threshold dynamic Δ'],[[name,*[estimate(panel,key,decoder=decoder) for decoder in ['full','threshold_0.30'] for key in ['Delta_static','Delta_dynamic']]] for panel,name in zip(PANELS,DISPLAY)])]
    threshold = data[(data.selection==RULES[0])&(data.region=='all')&(data.decoder=='threshold_0.30')].set_index(['panel','metric'])
    outcomes = ['detection_rate','success_0.5s','hit_given_detection_0.5s','MAE_s']
    text += [table(['Panel','Fit','Detection','Success ≤0.5 s','Hit given detection','Detected MAE (s)'],
                   [[name,label,*numbers([threshold.loc[(panel,metric),label] for metric in outcomes])] for panel,name in zip(PANELS,DISPLAY) for label in LABELS]),
             'For BR and CEED fixed grids, compare absolute UTC pick times from the two overlapping windows, not relative sample indices. For BR dense shifts, compare each noncentral crop with the same record at the 15 s target, where available. Equal weighting is over events, eligible records and then pairs. Here MAE means mean absolute between-window drift, not arrival error; threshold detection requires both picks. Lower drift need not imply more accurate picks.',
             table(['Panel','Pairs','Static A','Static B','Dynamic A','Dynamic B','D (95%)'],[[panel,int(points.loc[panel,'windows']),*numbers(points.loc[panel,LABELS]),estimate(panel,'D')] for panel in ['BR_overlap','BR_dense_overlap','CEED_overlap']]),
             'On BR fixed-grid windows, the 0.30 rule detected only 8.8% for dynamic A and 9.6% for dynamic B. Comparing detected-only errors without these low detection rates would give a misleading impression of performance.',
             '## Training exposure and checks',
             'The two-by-two design crosses a fixed versus resampled window with restricted versus expanded P support. The same three seeds (20261106–08) are paired. Dynamic training drew 23,021,040 windows in total: each of 95,921 records once in each of 40 epochs per model. Every epoch used the exact original record order for its seed and 1,499 optimizer steps. The 240 new and 240 original checkpoints were verified against individual SHA-256 seals. Selection uses the earliest minimum event-equal P MAE, never a thresholded score.',
             'All 112,206 CRLBD parent identities, labels and lengths were verified against the original HDF5, metadata, frozen manifest and cached rows. All 224,412 original cached waveforms matched raw slices. Every eligible position q fits every 12,000-sample parent, so no clipping, rejection or padding was needed. The cache stores the union of all candidate windows. Each 3,001-point crop begins at parent P − q. An independent pass checked all saved positions, bounds, starts, bin totals and cumulative unique counts.',
             'Each epoch uses a separate PCG64 stream keyed by [seed, epoch, ASCII policy code]. A randomly permutes the exact training quotas (7,994 in each of the first five two-second bins and 7,993 in each of the last seven) and samples a uniform integer inside each bin. B samples uniformly from 7 through 2,993 inclusive. Repeated draws remain valid. Diversity is the number of distinct (record, start) pairs divided by cumulative exposures.',
             table(['Policy','Mean interior','Mean leading','Mean trailing','Final diversity','Distinct starts per record'],[[arm,*numbers([part.interior_fraction.mean(),part.leading_fraction.mean(),part.trailing_fraction.mean(),part.loc[part.epoch==40,'unique_crops_cumulative_fraction'].mean(),part.loc[part.epoch==40,'unique_crops_cumulative'].mean()/95921])] for arm,part in exposure.groupby('arm')]),
             'PhaseNet from SeisBench 0.12.3 has 268,443 parameters, 100 Hz ZNE inputs, N/P/S classes and per-component standardization (correction 1). The frozen target and loss code retains Gaussian tails (σ = 10 samples) for annotated S and marginalizes N + S for missing S. Missing S counts are 39,157 / 3,421 / 3,206 in train / select / audit. Adam uses 0.001, (0.9, 0.999), ε = 10⁻⁸, zero weight decay, no fused or foreach update, batch 64, event weighting and no AMP or TF32.',
             'The hpc `comp` runs share the EXP-113 interpreter, package versions, CPU AVX2 settings, model source and 32 training threads. The repeated seed initializations matched across policies and the archived post-epoch RNG states matched initialization. All six archived fits reproduced 64 reference N/P/S waveforms each exactly. The first-epoch Static-A/20261106 MAEs were 0.425265 and 0.395901 s versus the original 0.421957 s (failed jobs 1427581 and 1428406). The second replay also differed in the model hash despite the same order and RNG state. The cause is unresolved. Re-evaluating the archived weights reproduced all restricted validation scores exactly.',
             '## Inference and scope',
             'Point estimates average windows within record, records within event and events equally, with the three paired seeds equally represented. Threshold ratios pool weighted success, error and detection mass before division. For each region, the K row uses its global error mass divided by the full-panel detection mass, so regional contributions remain additive. The two outside regions of restricted CRLBD have zero weight and no conditional estimand.',
             'CRLBD resamples 696 events with replacement 5,000 times (PCG64 seed 2026120601). BR uses 2,000 crossed Poisson draws with the EXP-113 fixed or pair seed and fixed hierarchical weights. CEED and PNSN use 10,000 paired crossed Poisson draws from the E7 schedules; station multipliers reweight records within each event before event weighting. CEED uses linked catalogue components. Regions share the whole-panel draws: conditional estimates renormalize within the region, while K uses full-panel denominators. Every contrast shares draws across models, seeds, decoders and available selection rules. The five main panels reproduce E7 static Δ and both interval endpoints with both forced decoders. Intervals are two-sided percentile intervals conditional on trained models. BR has only 13 station clusters and its intervals are descriptive. No interval estimates optimizer or seed-population uncertainty, and no simultaneous inference is implied across the exploratory panels.',
             f"The first independent check failed on BR dense overlap (3.066 × 10⁻¹² versus the 2 × 10⁻¹² limit). Replacing point-estimate accumulation with extended-precision sums, without changing predictions, draws or tolerance, resolved the discrepancy. The independent UTC-time and nested-mean audit checked {ledger['independent']['checks']:,} scalar values (maximum absolute difference {ledger['independent']['max_diff']:.3g}). Direct versus grouped resampling spot checks differed by at most {max(ledger['stats']['max_draw_abs_diff'],ledger['dense_actual']['max_draw_diff']):.3g}. The 0.30 rule describes conditional picking windows, not continuous-stream detection or a false-alarm rate.",
             '## Reading the files',
             '`E5_static_dynamic_interactions.csv` reports each arm, both Δ values, D, both within-policy differences and the paired swap rows. Filter `metric=MAE_s`, `region=all`, `decoder=restricted`, `selection=restricted_A` for the primary analysis. For `K_s` read the Δ columns as the regional contributions. For `_overlap` panels read errors as between-pick drift. `E5_bootstrap_results.csv` gives long-format intervals. The seed table retains all denominators. The checkpoint table repeats the paired B−A delta on the A and B rows of each regime and seed.',
             'The reversal figure shows 95% paired intervals. The exposure figure uses all 40 epochs, both validation panels and 1 s position bins. Checkpoints, raw arrays, per-window predictions and failure logs remain on hpc under the remote roots in the training configuration and verification receipt. This worker does not close the shared EXP-116 archive.']
    (OUT/'E5_dynamic_cropping_report.md').write_text('\n\n'.join(text)+'\n',encoding='utf8')
    files = {path.name:dict(bytes=path.stat().st_size,sha256=sha(path)) for path in sorted(OUT.iterdir()) if path.name!='E5_verification.json'}
    verification = dict(status='COMPLETE_WITH_TRAINING_REPLAY_DISCREPANCY',training_epoch1_bitwise=False,
        controls=config['calibration'],exposure=config['proof_totals'],delivery=ledger,artifacts_excluding_this_receipt=files,
        stats_correction=dict(failed_job='1434467',first_maximum=3.0659919048048323e-12,atol=2e-12,final_script='stats_precise.py',
                              final_sha256=sha(HERE/'statistics_e5.py'),reason='extended precision point summation; original files and failed check preserved'),
        local_scripts={path.name:sha(path) for path in sorted(HERE.glob('*.py'))},
        bootstrap_rows=len(intervals),bootstrap_missing=int((intervals.draws-intervals.valid_draws).sum()),
        primary_reversal={name:bool(reversal(points,name)) for name in ['static','dynamic']},
        expanded_selection_reversal={name:bool(reversal(sensitivity,name)) for name in ['static','dynamic']},
        epoch_changes=changes,plots='vector; embedded fonts; single-page geometry and panel alignment checked',
        conclusions={key:float(points.loc['CRLBD_swap',key]) for key in ['I_static','I_dynamic','J']})
    (OUT/'E5_verification.json').write_text(json.dumps(verification,indent=2,allow_nan=False),encoding='utf8')
    print(answer,verification['conclusions'])


if __name__=='__main__':
    main()
