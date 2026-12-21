from e1 import (CENTER, GRID, IDENTITY, INPUTS, NS, ORACLE, PANELS, RELEASE, SEEDS, constants, intervals,
                load_panel, np, pd, save_csv, save_json, streams, track, training)
from scipy.sparse import csr_matrix
from time import perf_counter


def draw_windows(panel, frame):
    event, events = pd.factorize(frame.event_id, sort=True)
    site, sites = pd.factorize(frame.station_id, sort=True)
    mass = frame.weight.to_numpy()
    if panel.startswith('CRLBD'):
        assert frame.record_id.is_unique
        generator = np.random.default_rng(2026120601)
        for start in range(0, 5000, 64):
            count = min(64, 5000 - start)
            drawn = generator.integers(0, len(events), size=(count, len(events)))
            counts = np.array([np.bincount(row, minlength=len(events)) for row in drawn])
            yield counts[:, event] * mass
    elif panel.startswith('BR'):
        generator = np.random.default_rng(2026121606 if panel == 'BR' else 2026121710)
        event_count = generator.poisson(1, (2000, len(events)))
        site_count = generator.poisson(1, (2000, len(sites)))
        for start in range(0, 2000, 32):
            block = slice(start, start + 32)
            raw = (event_count[block, event] * site_count[block, site]) * mass
            totals = raw.sum(axis=1)
            valid = totals > 0
            yield raw[valid] / totals[valid, None]
    else:
        record, unique = pd.factorize(frame.record_id, sort=False)
        first = ~frame.record_id.duplicated().to_numpy()
        assert first.sum() == len(unique)
        density = csr_matrix((np.ones(len(unique)), (event[first], site[first])), shape=(len(events), len(sites)))
        factory = intervals.california_multipliers if panel == 'CEED' else intervals.northwest_multipliers
        window_count = np.bincount(record)[record]
        for event_draw, site_draw in factory(events, sites, 'all'):
            denom = density @ site_draw
            scale = np.divide(event_draw, denom, out=np.zeros_like(denom), where=denom > 0)
            weighted = scale[event] * site_draw[site]
            weighted /= window_count[:, None]
            totals = weighted.sum(axis=0)
            assert np.min(totals) > 0
            weighted /= totals
            yield weighted.T


class Risk:
    def __init__(self, truth):
        self.order = np.argsort(truth, kind='stable')
        self.sorted = truth[self.order] / NS

    def evaluate(self, weights, candidates=None):
        ordered = np.ascontiguousarray(weights[:, self.order])
        cumulative = ordered.cumsum(axis=1)
        median = self.sorted[(cumulative >= .5).argmax(axis=1)]
        minimum = np.einsum('ij,ij->i', ordered, np.abs(self.sorted - median[:, None]))
        if candidates is None:
            return minimum, None
        moment = (ordered * self.sorted).cumsum(axis=1)
        right = np.searchsorted(self.sorted, candidates, side='right')
        left_mass = np.where(right > 0, cumulative[:, right - 1], 0)
        left_moment = np.where(right > 0, moment[:, right - 1], 0)
        curve = (2 * left_mass - 1) * candidates + moment[:, -1:] - 2 * left_moment
        return minimum, curve


def bootstrap(panel, frame, picks, medians):
    truth = frame.p_rel_ns.to_numpy()
    mass = frame.weight.to_numpy()
    bases = constants(truth, mass, medians)
    is_br = panel.startswith('BR')
    risk = Risk(truth)
    keys, losses, positions, concentration = [], [], {}, {}
    for key, values in streams(picks, bases, len(frame)):
        keys.append(key)
        losses.append(np.abs(values - truth) / NS)
        if is_br and key[1] in ['A', 'B']:
            positions[key] = (values // 10_000_000).astype(np.int32)
            concentration[key] = np.column_stack([np.abs(values - 15 * NS) / NS, (values >= 3 * NS) & (values < 27 * NS),
                                                  (values >= 10 * NS) & (values < 20 * NS)])
    matrix = np.column_stack(losses)
    del losses
    if is_br:
        deviations = np.column_stack(list(concentration.values()))
    values_by_key = {}
    estimates, refitted, mismatch, clusters = [], [], [], []
    def process(weights):
        np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-11)
        estimates.append(weights @ matrix)
        minimum, curves = risk.evaluate(weights, np.arange(3001) / 100 if is_br else None)
        refitted.append(minimum)
        if is_br:
            clusters.append((weights @ deviations).reshape(len(weights), len(positions), 3))
            marginal = np.empty((len(weights), len(positions)))
            for index, sample in enumerate(positions.values()):
                marginal[:, index] = [np.bincount(sample, weights=draw, minlength=3001) @ curve
                                      for draw, curve in zip(weights, curves, strict=True)]
            mismatch.append(marginal)
    process(mass[None, :])
    for block in draw_windows(panel, frame):
        process(block)
    for key, vector in zip(keys, np.vstack(estimates).T, strict=True):
        values_by_key[key] = vector
    oracle_refit = np.concatenate(refitted)
    center = values_by_key[CENTER, 'reference', 'single']
    oracle = values_by_key[ORACLE, 'reference', 'single']
    assert len(center) - 1 == (2000 if is_br else 5000 if panel.startswith('CRLBD') else 10000)
    assert abs(oracle_refit[0] - oracle[0]) < 1e-10 and np.max(oracle_refit - oracle) < 1e-10
    levels = [97.5, 95] if panel.startswith('CRLBD') else [95]
    paired = sorted(set(key[0] for key in keys if key[1] == 'A'))
    extra = {}
    if is_br:
        for key, shuffled, concentration_draws in zip(positions, np.vstack(mismatch).T, np.vstack(clusters).transpose(1, 0, 2), strict=True):
            extra[key] = np.column_stack([shuffled, shuffled - values_by_key[key], concentration_draws])
    for model in paired:
        for arm in 'AB':
            values_by_key[model, arm, 'mean3'] = np.mean([values_by_key[model, arm, seed] for seed in SEEDS], axis=0)
            if is_br:
                extra[model, arm, 'mean3'] = np.mean([extra[model, arm, seed] for seed in SEEDS], axis=0)
    rows = []
    def record(key, metric, vector):
        assert np.isfinite(vector).all()
        for level in levels:
            tail = (100 - level) / 200
            lower, upper = np.quantile(vector[1:], [tail, 1 - tail], method='linear')
            rows.append(dict(zip(IDENTITY, [panel, *key], strict=True), metric=metric, estimate=vector[0],
                             level_pct=level, lower=lower, upper=upper, valid_draws=len(vector) - 1,
                             protocol='paired_event' if panel.startswith('CRLBD') else 'crossed_Poisson'))
    for key, value in values_by_key.items():
        record(key, 'MAE_s', value)
        record(key, 'MAE_minus_center_s', value - center)
        record(key, 'MAE_minus_oracle_s', value - oracle)
        record(key, 'MAE_minus_refitted_oracle_s', value - oracle_refit)
        record(key, 'Skill_center', 1 - value / center)
        record(key, 'Skill_oracle', 1 - value / oracle)
    for model in paired:
        for seed in SEEDS + ['mean3']:
            key = (model, 'B-A', seed)
            arm_a, arm_b = (model, 'A', seed), (model, 'B', seed)
            record(key, 'Delta_B_minus_A_s', values_by_key[arm_b] - values_by_key[arm_a])
            if is_br:
                for name, vector in zip(['geometric_gap_s', 'gain_gap_s', 'abs_from_center_gap_s', 'interior_fraction_gap',
                                         'central10_fraction_gap'], (extra[arm_b] - extra[arm_a]).T, strict=True):
                    record(key, name, vector)
                for arm_key in [arm_a, arm_b]:
                    record(arm_key, 'shuffled_s', extra[arm_key][:, 0])
                    record(arm_key, 'alignment_gain_s', extra[arm_key][:, 1])
    return rows


if __name__ == '__main__':
    start = perf_counter()
    all_rows = []
    _, priors, _ = training()
    track(RELEASE / 'windowing/intervals.py')
    track(RELEASE / 'metadata/ceed_frame.json')
    for name in PANELS:
        data, predictions = load_panel(name)
        results = bootstrap(name, data, predictions, priors)
        print(name, len(results), [row for row in results if row['model'] == 'CZ' and row['metric'] == 'Delta_B_minus_A_s' and row['seed'] == 'mean3'][0],
              round(perf_counter() - start, 2), flush=True)
        all_rows.extend(results)
        del data, predictions
    save_csv('position_prior_bootstrap', all_rows)
    save_json('E1_bootstrap_inputs.json', INPUTS)
