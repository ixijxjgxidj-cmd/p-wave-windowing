from e1 import NS, SAMPLE, SEEDS, load_csv, load_panel, np, pd, save_csv
from bootstrap import Risk, draw_windows
from scipy.sparse import csr_matrix


def radial(panel):
    frame, picks = load_panel(panel)
    truth = frame.p_rel_ns.to_numpy()
    risk = Risk(truth)
    models = sorted({name for name, arm, seed in picks if arm == 'A'})
    keys = [(model, seed) for model in models for seed in SEEDS]
    differences = []
    indices = np.arange(len(frame))
    for model, seed in keys:
        arms = [csr_matrix((np.ones(len(frame)), (picks[model, arm, seed], indices)), shape=(3001, len(frame))) for arm in 'AB']
        differences.append(arms[1] - arms[0])
    def evaluate(weights):
        _, curves = risk.evaluate(weights, np.arange(3001) * SAMPLE / NS)
        symmetric = (curves + curves[:, ::-1]) / 2
        antisymmetric = (curves - curves[:, ::-1]) / 2
        results = []
        for difference in differences:
            delta = (difference @ weights.T).T
            results.append(np.column_stack([np.einsum('ij,ij->i', delta, term) for term in [symmetric, antisymmetric]]))
        return np.stack(results, axis=1)
    point = evaluate(frame.weight.to_numpy()[None, :])
    draws = np.vstack([evaluate(block) for block in draw_windows(panel, frame)])
    assert draws.shape == (2000, len(keys), 2)
    paired = load_csv('AB_decomposition').set_index(['panel', 'model', 'seed'])
    rows = []
    for model in models:
        for seed in SEEDS + ['mean3']:
            selected = [index for index, (family, run) in enumerate(keys) if family == model and seed in ['mean3', run]]
            distance, side = point[0, selected].mean(axis=0)
            bounds = np.quantile(draws[:, selected].mean(axis=1), [.025, .975], axis=0)
            row = paired.loc[panel, model, seed]
            assert abs(distance + side - row.geometric_gap_s) < 1e-10
            assert abs(distance + side - row.gain_gap_s - row.Delta_B_minus_A_s) < 1e-10
            rows.append(dict(panel=panel, model=model, seed=seed, actual_gap_s=row.Delta_B_minus_A_s,
                             geometric_gap_s=row.geometric_gap_s, radial_gap_s=distance, radial_lower_s=bounds[0, 0],
                             radial_upper_s=bounds[1, 0], directional_gap_s=side, directional_lower_s=bounds[0, 1],
                             directional_upper_s=bounds[1, 1], gain_gap_s=row.gain_gap_s,
                             radial_to_actual_ratio=distance / row.Delta_B_minus_A_s, level_pct=95, draws=len(draws)))
    return rows


if __name__ == '__main__':
    result = radial('BR') + radial('BR_dense')
    save_csv('center_contraction', result)
    print(pd.DataFrame(result).query("seed=='mean3'").round(5).to_string(index=False))
