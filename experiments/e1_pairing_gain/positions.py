from e1 import (CENTER, FROZEN, NS, ORACLE, SEEDS, TCNS, constants, intervals, load_csv, load_panel, np, pd, save_csv,
                streams, training, weights)


def run():
    table = load_csv('19_position_vs_baselines').set_index(['target_offset_s', 'model', 'arm', 'seed'])
    reference = pd.read_csv(FROZEN / 'BR_19_positions.csv').query('budget==40').set_index(['scope', 'model'])
    frame, picks = load_panel('BR_dense')
    truth = frame.p_rel_ns.to_numpy()
    bases = constants(truth, frame.weight.to_numpy(), training()[1])
    rows = []
    for target in sorted(frame.target_offset_s.unique()):
        subset = frame.target_offset_s == target
        local = frame[subset]
        mass = weights(local)
        values = {key: np.abs(times[subset] - truth[subset]) / NS for key, times in streams(picks, bases, len(frame))}
        for model in TCNS:
            for arm in 'AB':
                values[model, arm, 'mean3'] = np.mean([values[model, arm, seed] for seed in SEEDS], axis=0)
        draw_seed = intervals.br_seed('dense', str(target))
        matrix = np.column_stack(list(values.values()))
        draws = next(intervals.brazil_draws(local, mass, matrix, draw_seed))
        assert len(draws) == 2000
        vectors = dict(zip(values, np.vstack((mass @ matrix, draws)).T, strict=True))
        center = vectors[CENTER, 'reference', 'single']
        oracle = vectors[ORACLE, 'reference', 'single']
        for (model, arm, seed), vector in vectors.items():
            entry = table.loc[(target, model, arm, seed)]
            np.testing.assert_allclose(vector[0], entry.within_MAE_s, rtol=0, atol=1e-10)
            contrasts = {'within_MAE_s': vector, 'minus_center_s': vector - center, 'minus_oracle_s': vector - oracle}
            if arm == 'B':
                contrasts['Delta_B_minus_A_s'] = vector - vectors[model, 'A', seed]
            for label, distribution in contrasts.items():
                lower, upper = np.quantile(distribution[1:], [.025, .975])
                checked = seed == 'mean3' and label in ['within_MAE_s', 'Delta_B_minus_A_s']
                if checked:
                    expected = reference.loc[(target, model)]
                    prefix = arm + '_' if label == 'within_MAE_s' else ''
                    assert draw_seed == expected.draw_seed
                    np.testing.assert_allclose([lower, upper], [expected[prefix + 'lower_s'], expected[prefix + 'upper_s']], rtol=0, atol=1e-10)
                rows.append(dict(panel='BR_dense', target_offset_s=target, model=model,
                                 arm='B-A' if label == 'Delta_B_minus_A_s' else arm, seed=seed, metric=label,
                                 estimate=distribution[0], lower=lower, upper=upper, level_pct=95, valid_draws=len(draws),
                                 draw_seed=draw_seed, checked_frozen_CI=checked))
    assert sum(row['checked_frozen_CI'] for row in rows) == 171
    save_csv('19_position_bootstrap', rows)
    print('Validated 171 published position intervals;', len(rows), 'rows.')


if __name__ == '__main__':
    run()
