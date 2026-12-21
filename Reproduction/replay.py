"""Offline replay of the archived-prediction additions to Online Resources 3–5."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(variable, '4')

import numpy as np
import pandas as pd
import threshold_analysis as threshold


HERE = Path(__file__).resolve().parent
INPUT = HERE / 'inputs'
TABLES = HERE.parent / 'Online_Resources' / 'Tables'
SCHEDULE = json.loads((INPUT / 'schedule.json').read_bytes())
SEEDS = threshold.SEEDS
SUITES = ['C20', 'CZ20', 'Z20', 'C40', 'CZ40', 'Z40', 'C_matched_full',
          'C_matched_no_time', 'CZ_matched_full', 'CZ_matched_no_time', 'CZ_matched_count']
CHECKS = {}


def source(panel):
    with np.load(INPUT / (panel + '.npz'), allow_pickle=False) as packet:
        return dict(packet)


def frame_of(data):
    frame = pd.DataFrame({key: data[key] for key in ['event_id', 'station_id', 'record_id']})
    frame['p_rel_ns'] = data['ref_ns']
    frame['window_id'] = np.arange(len(frame))
    np.testing.assert_allclose(threshold.weights(frame), data['weights'], atol=1e-14, rtol=0)
    return frame


def matrices(domain):
    recipe = SCHEDULE[domain]
    generator = np.random.Generator(np.random.PCG64(recipe['seed']))
    digest = hashlib.sha256()
    result = []
    for axis in ['event', 'station']:
        shape = recipe[axis]['shape']
        result.append(np.empty(shape, np.uint8))
        for start in range(0, shape[0], 250):
            block = generator.poisson(1.0, (250, shape[1])).astype('<i8', copy=False)
            digest.update(block)
            result[-1][start:start + 250] = block
    if digest.hexdigest() != recipe['sha256']:
        raise ValueError('Multiplier hash mismatch for ' + domain)
    return result


def weighted_draws(frame, matrices_pair, weighted_columns):
    events, stations = matrices_pair
    width = stations.shape[1]
    code = frame.event_id.to_numpy() * width + frame.station_id.to_numpy()
    cells, indices = np.unique(code, return_inverse=True)
    sums = np.zeros((len(cells), weighted_columns.shape[1]))
    np.add.at(sums, indices, weighted_columns)
    totals = [sums.sum(axis=0, keepdims=True)]
    for start in range(0, len(events), 250):
        rows = slice(start, start + 250)
        product = events[rows, cells // width].astype(float) * stations[rows, cells % width]
        totals.append(product @ sums)
    return np.concatenate(totals)


def summary(vector):
    draws = vector[1:][np.isfinite(vector[1:])]
    low, high = np.quantile(draws, [.025, .975], method='linear')
    return vector[0], low, high, len(draws)


def contrasts(data, model):
    error = np.abs(data[model].astype(np.int64) * 10_000_000 - data['ref_ns'][:, None, None])
    return (error[:, 1] - error[:, 0]) / 1e9


def crlbd():
    restricted, expanded = source('CRLBD_A'), source('CRLBD_B')
    frame = frame_of(restricted)
    frame_of(expanded)
    for key in ['event_id', 'station_id', 'record_id', 'weights']:
        np.testing.assert_array_equal(restricted[key], expanded[key])
    assert len(frame) == frame.record_id.nunique() == 7979
    segments = np.searchsorted([3_000_000_000, 27_000_000_000], expanded['ref_ns'], side='right')
    np.testing.assert_array_equal(np.bincount(segments), [735, 6451, 793])
    candidate = {('restricted_A', 'grid_250', name): name for name in SUITES}
    for selection in ['restricted_A', 'expanded_B']:
        for decoder in ['restricted', 'full']:
            for regime in ['Static', 'Dynamic']:
                candidate[selection, decoder, 'PhaseNet_' + regime.lower()] = f'{selection}_{regime}_{decoder}'
    vectors = {}
    for identity, model in candidate.items():
        prior = contrasts(restricted, model).mean(axis=1)
        after = contrasts(expanded, model).mean(axis=1)
        vectors[(*identity, 'Delta_R')] = prior
        vectors[(*identity, 'Delta_E')] = after
        for number, name in enumerate(['leading', 'interior', 'trailing']):
            vectors[(*identity, 'H_' + name)] = (after - prior) * (segments == number)
        vectors[(*identity, 'K_E_edge')] = after * (segments != 1)
    columns = np.column_stack([np.ones(len(frame)), *vectors.values()])
    totals = weighted_draws(frame, matrices('CRLBD'), restricted['weights'][:, None] * columns)
    estimates = dict(zip(vectors, (totals[:, 1:] / totals[:, :1]).T))
    for identity in candidate:
        estimates[(*identity, 'I')] = estimates[(*identity, 'Delta_E')] - estimates[(*identity, 'Delta_R')]
        estimates[(*identity, 'H_edge')] = estimates[(*identity, 'H_leading')] + estimates[(*identity, 'H_trailing')]
        np.testing.assert_allclose(estimates[(*identity, 'I')], estimates[(*identity, 'H_edge')] + estimates[(*identity, 'H_interior')], atol=1e-12, rtol=0)
    for selection in ['restricted_A', 'expanded_B']:
        for decoder in ['restricted', 'full']:
            for metric, label in [('Delta_R', 'D_R'), ('Delta_E', 'D_E'), ('I', 'J')]:
                estimates[selection, decoder, 'PhaseNet_dynamic_minus_static', label] = (
                    estimates[selection, decoder, 'PhaseNet_dynamic', metric] - estimates[selection, decoder, 'PhaseNet_static', metric])
    prefix = ('restricted_A', 'grid_250')
    ablations = {'Delta_R': 'ablation_H_R', 'Delta_E': 'ablation_H_E', 'I': 'interaction_change',
                 'H_edge': 'matched_rule_edge_change', 'K_E_edge': 'expanded_edge_contribution_change'}
    for suite, change in [('C', 'no_time'), ('CZ', 'no_time'), ('CZ', 'count')]:
        label = suite + '_' + change + '_minus_full'
        for metric, term in ablations.items():
            baseline = estimates[(*prefix, suite + '_matched_full', metric)]
            alternative = estimates[(*prefix, suite + '_matched_' + change, metric)]
            estimates[(*prefix, label, term)] = alternative - baseline
            if suite == 'C' and metric == 'K_E_edge':
                estimates[(*prefix, label, 'C_expanded_edge_attenuation')] = 100 * (1 - alternative / baseline)
    return pd.DataFrame([(*key, *summary(values)) for key, values in estimates.items()],
                        columns=['selection', 'decoder', 'model', 'estimand', 'estimate', 'ci_low', 'ci_high', 'valid_draws'])


def threshold_tables(data):
    frame = frame_of(data)
    seeds, points, intervals = [], [], []
    for regime in ['Static', 'Dynamic']:
        prefix = 'restricted_A_' + regime
        packets = {(arm, seed): {field: data[prefix + suffix][:, arm_index, seed_index]
                                for field, suffix in [('P_argmax_full', '_full'), ('P_max_probability', '_probability')]}
                   for arm_index, arm in enumerate('AB') for seed_index, seed in enumerate(SEEDS)}
        seed_rows, summary_rows, blocks = threshold.score(frame, packets, regime)
        seeds.append(seed_rows)
        points.append(summary_rows)
        bands = threshold.bootstrap(*blocks['all'], 'all', regime)
        for metric in threshold.PRIMARY:
            columns = [prefix + '_' + metric for prefix in ['A', 'B', 'delta']]
            bands.loc[bands.metric == metric, ['A', 'B', 'delta']] = summary_rows.loc[summary_rows.scope == 'all', columns].to_numpy()
        intervals.append(bands)
    return pd.concat(seeds), pd.concat(points), pd.concat(intervals)


def marginal(data):
    weights = data['weights']
    truth = data['ref_ns'] / 1e9
    order = truth.argsort()
    times = truth[order]
    mass = np.r_[0., np.cumsum(weights[order])]
    moment = np.r_[0., np.cumsum(times * weights[order])]
    results = []
    for regime in ['Static', 'Dynamic']:
        picks = data['restricted_A_' + regime + '_restricted'] / 100.
        cutoff = np.searchsorted(times, picks)
        risk = picks * (2 * mass[cutoff] - mass[-1]) + moment[-1] - 2 * moment[cutoff]
        observed = np.einsum('i,ijk->jk', weights, abs(picks - truth[:, None, None]))
        independent = np.einsum('i,ijk->jk', weights, risk)
        components = np.stack([observed, independent, independent - observed])
        results.append([regime, *(components[:, 1] - components[:, 0]).mean(axis=1)])
    return pd.DataFrame(results, columns=['regime', 'Delta_M', 'Delta_S', 'Delta_G'])


def standardized(frame, random_counts, weights, difference, labels, target):
    rows = weights[:, None] * (labels[:, None] == np.arange(len(target)))
    totals = weighted_draws(frame, random_counts, np.column_stack([rows, rows * difference[:, None]]))
    denominator, numerator = np.split(totals, 2, axis=1)
    return summary(threshold.ratio(numerator, denominator) @ target)


def br_positions(fixed, dense):
    counts = matrices('BR')
    schedules, pooled, seeds = [], [], []
    for panel, data in [('BR_fixed', fixed), ('BR_dense', dense)]:
        frame = frame_of(data)
        axis = data['target'] if panel == 'BR_dense' else data['ref_ns'] / 1e9
        segment = np.searchsorted([3., 27.], axis, side='right')
        difference = contrasts(data, 'restricted_A_Static_restricted')
        weights = data['weights']
        target = np.array([2.93, 24., 2.93]) / 29.86
        schedules.append([panel, 'S4', *standardized(frame, counts, weights, difference.mean(axis=1), segment, target)])
        if panel == 'BR_fixed':
            boundaries = np.r_[.07, np.arange(2., 30., 2.), 29.93]
            bins = np.searchsorted(boundaries[1:-1], axis, side='right')
            widths = np.diff(boundaries)
        else:
            targets, bins = np.unique(axis, return_inverse=True)
            widths = []
            for low, high in [(.07, 3.), (3., 27.), (27., 29.93)]:
                group = targets[(targets >= low) & (targets < high)]
                widths.extend(np.diff(np.r_[low, (group[:-1] + group[1:]) / 2, high]))
        schedules.append([panel, 'S4b', *standardized(frame, counts, weights, difference.mean(axis=1), bins, np.array(widths) / 29.86)])
        if panel != 'BR_dense':
            continue
        for excluded, name in enumerate(['NONE_FULL', *SCHEDULE['BR']['sites']], -1):
            mask = frame.station_id.to_numpy() != excluded
            retained = frame.loc[mask].reset_index(drop=True)
            modes = ['full'] if excluded == -1 else ['recomputed', 'fixed_renormalized']
            for mode in modes:
                mass = threshold.weights(retained) if mode == 'recomputed' else weights[mask] / weights[mask].sum()
                results = mass @ difference[mask]
                seeds.extend([[panel, name, mode, seed, value] for seed, value in zip(SEEDS, results)])
                regions = mass[:, None] * (segment[mask, None] == np.arange(3))
                coefficients = np.column_stack([regions, regions * difference[mask].mean(axis=1)[:, None]])
                totals = weighted_draws(retained, counts, coefficients)
                leading, interior, trailing, first, middle, last = totals.T
                delta = threshold.ratio(first + middle + last, leading + interior + trailing)
                early = threshold.ratio(first + middle, leading + interior)
                late = threshold.ratio(last, trailing)
                valid = (leading > 0) & (interior > 0) & (trailing > 0) & (abs(early - late) > 1e-12) & (early * late <= 1e-12)
                root = np.divide(early, early - late, out=np.full_like(early, np.nan), where=valid)
                root = np.where((root >= -1e-12) & (root <= 1 + 1e-12), root.clip(0, 1), np.nan)
                pooled.append([panel, name, mode, *summary(delta), *summary(root)])
    keys = ['panel', 'excluded_station', 'weighting_mode']
    return (pd.DataFrame(schedules, columns=['panel', 'schedule', 'Delta_MAE_s', 'boot_ci_low', 'boot_ci_high', 'boot_valid_draws']),
            pd.DataFrame(pooled, columns=keys + ['Delta_MAE_s', 'boot_Delta_MAE_ci_low_s', 'boot_Delta_MAE_ci_high_s', 'boot_Delta_MAE_valid_draws',
                                                 'p_star', 'boot_p_star_ci_low', 'boot_p_star_ci_high', 'boot_p_star_valid_draws']),
            pd.DataFrame(seeds, columns=keys + ['seed', 'Delta_s']))


def read(name):
    return pd.read_csv(TABLES / name, float_precision='round_trip')


def verify(name, actual, reference, keys, output, tolerance=1e-11):
    measured = actual.set_index(keys).sort_index()
    expected = reference.set_index(keys).sort_index()[measured.columns]
    assert measured.index.is_unique and measured.index.equals(expected.index), name
    numeric = measured.select_dtypes('number').columns
    other = measured.columns.difference(numeric)
    np.testing.assert_array_equal(measured[other].to_numpy(), expected[other].to_numpy())
    left = measured[numeric].to_numpy(float)
    right = expected[numeric].to_numpy(float)
    np.testing.assert_allclose(left, right, rtol=0, atol=tolerance, equal_nan=True, err_msg=name)
    CHECKS[name] = dict(rows=len(actual), max_absolute_difference=float(np.nanmax(abs(left - right))), tolerance=tolerance)
    actual.to_csv(output / (name + '.csv'), index=False, float_format='%.17g')
    print(name, CHECKS[name], flush=True)


def br_unified_10k_and_matched(fixed, dense):
    """Offline verification of BR unified 10k PhaseNet contrasts and matched-detection operating points."""
    counts = matrices('BR')
    # 1. Unified 10k fixed-base PhaseNet on BR fixed (4 combos) & BR dense (Static restricted)
    s32_rows = []
    for panel_name, data in [('BR', fixed), ('BR_dense', dense)]:
        frame = frame_of(data)
        w = data['weights']
        for regime in ['Static', 'Dynamic']:
            for decoder in ['restricted', 'full']:
                key = f'restricted_A_{regime}_{decoder}'
                if key not in data:
                    continue
                err = np.abs(data[key].astype(np.int64) * 10_000_000 - data['ref_ns'][:, None, None]) / 1e9
                eA = err[:, 0].mean(axis=1)
                eB = err[:, 1].mean(axis=1)
                cols = np.column_stack([w, w * eA, w * eB])
                totals = weighted_draws(frame, counts, cols)
                mA = totals[:, 1] / totals[:, 0]
                mB = totals[:, 2] / totals[:, 0]
                d_val, lo, hi, vd = summary(mB - mA)
                s32_rows.append([panel_name, regime, decoder, float(mA[0]), float(mB[0]), float(d_val), float(lo), float(hi), int(vd)])
    s32_df = pd.DataFrame(s32_rows, columns=['panel', 'regime', 'decoder', 'A_MAE_s', 'B_MAE_s', 'Delta_s', 'ci_low_s', 'ci_high_s', 'valid_draws'])

    # 2. Matched-detection discrete pairs & continuous quantile-matched curves on BR fixed (10k draws)
    frame = frame_of(fixed)
    w = fixed['weights']
    ref_ns = fixed['ref_ns']

    def eval_matched_pair(regime, pA_mask, pB_mask, errA, errB):
        # pA_mask, pB_mask: (N, 3) bool; errA, errB: (N, 3) float seconds
        hitA = pA_mask & (errA <= 0.5 + 1e-12)
        hitB = pB_mask & (errB <= 0.5 + 1e-12)
        # Columns: [W, detA_0..2, detB_0..2, sucA_0..2, sucB_0..2, errA_0..2, errB_0..2]
        cols = np.column_stack([
            w,
            w[:, None] * pA_mask,
            w[:, None] * pB_mask,
            w[:, None] * hitA,
            w[:, None] * hitB,
            w[:, None] * (errA * pA_mask),
            w[:, None] * (errB * pB_mask),
        ])
        tot = weighted_draws(frame, counts, cols)
        W = tot[:, 0:1]
        dA = tot[:, 1:4] / W
        dB = tot[:, 4:7] / W
        sA = tot[:, 7:10] / W
        sB = tot[:, 10:13] / W
        eA_sum = tot[:, 13:16]
        eB_sum = tot[:, 16:19]
        dA_raw = tot[:, 1:4]
        dB_raw = tot[:, 4:7]
        detA = dA.mean(axis=1)
        detB = dB.mean(axis=1)
        sucA = sA.mean(axis=1)
        sucB = sB.mean(axis=1)
        chitA = threshold.ratio(sucA, detA)
        chitB = threshold.ratio(sucB, detB)
        cmaeA = threshold.ratio(eA_sum, dA_raw).mean(axis=1)
        cmaeB = threshold.ratio(eB_sum, dB_raw).mean(axis=1)
        out = {}
        for name, a_v, b_v in [
            ('detection_rate', detA, detB),
            ('success_500ms', sucA, sucB),
            ('conditional_hit_500ms', chitA, chitB),
            ('conditional_MAE_s', cmaeA, cmaeB),
        ]:
            dv, lo, hi, _ = summary(b_v - a_v)
            out[name + '_A'] = float(a_v[0])
            out[name + '_B'] = float(b_v[0])
            out[name + '_delta'] = float(dv)
            out[name + '_delta_ci_low'] = float(lo)
            out[name + '_delta_ci_high'] = float(hi)
        return out

    ref_pairs = read('OR5/br_matched_detection_pairs_10k.csv').query("scope == 'all'")
    pair_rows = []
    for r in ref_pairs.itertuples():
        prefix = 'restricted_A_' + r.regime
        prob = fixed[prefix + '_probability']
        err = np.abs(fixed[prefix + '_full'].astype(np.int64) * 10_000_000 - ref_ns[:, None, None]) / 1e9
        tA = np.float32(r.tau_A)
        tB = np.float32(r.tau_B)
        res = eval_matched_pair(r.regime, prob[:, 0, :] >= tA, prob[:, 1, :] >= tB, err[:, 0, :], err[:, 1, :])
        pair_rows.append(dict(regime=r.regime, scope='all', tau_A=r.tau_A, tau_B=r.tau_B, **res))
    pairs_df = pd.DataFrame(pair_rows)

    ref_cont = read('OR5/br_matched_detection_continuous_10k.csv')
    cont_rows = []
    w3 = np.broadcast_to((w / 3.0)[:, None], (len(w), 3)).ravel()
    for r in ref_cont.itertuples():
        prefix = 'restricted_A_' + r.regime
        prob = fixed[prefix + '_probability']
        err = np.abs(fixed[prefix + '_full'].astype(np.int64) * 10_000_000 - ref_ns[:, None, None]) / 1e9
        masks = []
        taus = []
        for arm_idx in (0, 1):
            p_flat = prob[:, arm_idx, :].ravel()
            order = np.argsort(-p_flat, kind='mergesort')
            cw = np.cumsum(w3[order])
            k = int(np.searchsorted(cw, r.target_detection_rate, side='left'))
            k = min(k, len(p_flat) - 1)
            thr = np.float32(p_flat[order[k]])
            taus.append(float(thr))
            masks.append(prob[:, arm_idx, :] >= thr)
        res = eval_matched_pair(r.regime, masks[0], masks[1], err[:, 0, :], err[:, 1, :])
        cont_rows.append(dict(regime=r.regime, target_detection_rate=r.target_detection_rate, tau_A=taus[0], tau_B=taus[1], **res))
    cont_df = pd.DataFrame(cont_rows)
    return s32_df, pairs_df, cont_df


def audit_holm(output):
    original = read('OR3/paired.csv')
    keep = original.loc[(original.status == 'observed') & ~original.alias_of_all].copy()
    assert len(original) == 144 and len(keep) == keep.draw_key.nunique() == 126
    raw = (1 + keep.extreme_draws.to_numpy()) / (1 + keep.valid_draws.to_numpy())
    rank = np.argsort(raw, kind='stable')
    adjusted = np.empty_like(raw)
    adjusted[rank] = np.minimum(1, np.maximum.accumulate(raw[rank] * np.arange(126, 0, -1)))
    np.testing.assert_array_equal(raw, keep.p_raw)
    np.testing.assert_array_equal(adjusted, keep.p_holm)
    np.testing.assert_array_equal(adjusted <= .05, keep.reject_holm_05)
    assert (adjusted <= .05).sum() == 101
    verify('holm_from_counts', keep, read('OR3/holm_126_family.csv'), ['draw_key'], output, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE / 'results')
    output = parser.parse_args().out.resolve()
    if output.is_relative_to(TABLES) or output.is_relative_to(INPUT):
        raise ValueError('Choose a separate output folder.')
    output.mkdir(exist_ok=True, parents=True)
    for name, expected in json.loads((INPUT / 'sha256.json').read_bytes()).items():
        if hashlib.sha256((INPUT / name).read_bytes()).hexdigest() != expected:
            raise ValueError('Input hash mismatch: ' + name)
    audit_holm(output)
    verify('CRLBD', crlbd(), read('OR3/crossed_results.csv'), ['selection', 'decoder', 'model', 'estimand'], output, 1e-12)
    fixed = source('BR')
    first = read('OR5/E1_AB_decomposition.csv').query("panel == 'BR' and model == 'PhaseNet_restricted' and seed == 'mean3'").iloc[0]
    second = next(item for item in json.loads((TABLES/'OR5/phasenet_gap_closures.json').read_bytes())['dynamic_phasenet_eq5'] if item['panel'] == 'BR')
    reference = pd.DataFrame([['Static', first.Delta_B_minus_A_s, first.geometric_gap_s, first.gain_gap_s],
                              ['Dynamic', second['dM'], second['dS'], second['dG']]], columns=['regime', 'Delta_M', 'Delta_S', 'Delta_G'])
    verify('BR_pairing', marginal(fixed), reference, ['regime'], output)
    seeds, points, intervals = threshold_tables(fixed)
    shared = ['regime', 'scope', 'tau']
    verify('BR_threshold_seeds', seeds, read('OR5/BR_static_dynamic_14threshold_per_seed.csv'), shared + ['arm', 'seed'], output)
    verify('BR_thresholds', points, read('OR5/BR_static_dynamic_14threshold_summary.csv'), shared, output)
    verify('BR_threshold_main', points.loc[points.scope == 'all'], read('OR5/BR_static_dynamic_14threshold_main.csv'), shared, output)
    verify('BR_threshold_intervals', intervals, read('OR5/BR_threshold_intervals.csv'), shared + ['metric'], output)
    schedules, pooled, individual = br_positions(fixed, source('BR_dense'))
    keys = ['panel', 'excluded_station', 'weighting_mode']
    verify('BR_S4_S4b', schedules, read('OR4/static_weighting_schedules.csv').query("schedule in ['S4','S4b']"), ['panel', 'schedule'], output)
    verify('BR_dense_LOSO', pooled, read('OR4/static_dense_loso.csv'), keys, output)
    verify('BR_dense_LOSO_seeds', individual, read('OR4/static_loso_per_seed.csv').query("panel == 'BR_dense'"), keys + ['seed'], output)
    old_models = read('OR4/E11_loso_per_seed.csv').query("subset_type == 'loso' and model in ['C40','CZ40','Z40','C20','Z20','CZ20','PhaseNet_static','PhaseNet_dynamic']")
    addition = individual.loc[individual.weighting_mode != 'full'].copy()
    addition['model'] = 'PhaseNet_static'
    united = pd.concat([old_models[addition.columns], addition], ignore_index=True)
    combined_keys = keys + ['model']
    verify('BR_all_seed_folds', united, read('OR4/LOSO_936_seed.csv'), combined_keys + ['seed'], output)
    aggregate = united.groupby(combined_keys, as_index=False).Delta_s.mean()
    verify('BR_all_mean_folds', aggregate, read('OR4/LOSO_312.csv'), combined_keys, output)
    assert len(aggregate) == 624 and aggregate.Delta_s.gt(0).all()
    s32_df, pairs_df, cont_df = br_unified_10k_and_matched(fixed, source('BR_dense'))
    s32_ref = read('OR3/unified_table_s3_2_10k.csv').query("panel == 'BR' or (panel == 'BR_dense' and regime == 'Static' and decoder == 'restricted')")
    verify('BR_unified_10k_PhaseNet', s32_df, s32_ref, ['panel', 'regime', 'decoder'], output, 1e-11)
    verify('BR_matched_detection_pairs_10k', pairs_df, read('OR5/br_matched_detection_pairs_10k.csv').query("scope == 'all'"), ['regime', 'scope', 'tau_A', 'tau_B'], output, 1e-11)
    verify('BR_matched_detection_continuous_10k', cont_df, read('OR5/br_matched_detection_continuous_10k.csv'), ['regime', 'target_detection_rate'], output, 1e-11)
    u9 = read('OR4/unconditional_p_star_e9.csv').query("dataset == 'BR' and scope == 'pooled_3seed'").set_index('model')
    assert int(u9.loc['C40', 'n_gt_100pct']) == 15 and int(u9.loc['CZ40', 'n_gt_100pct']) == 95
    assert np.isfinite(u9['p_star_uncond_ci_high']).all()
    u11 = read('OR4/unconditional_p_star_e11_loso.csv')
    assert len(u11) == 432 and np.isfinite(u11['boot_p_star_uncond_ci_high']).all() and int(u11['n_gt_100pct'].max()) == 185
    receipt = dict(status='PASS', python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, checks=CHECKS)
    (output / 'replay.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print('PASS:', output)


if __name__ == '__main__':
    main()
