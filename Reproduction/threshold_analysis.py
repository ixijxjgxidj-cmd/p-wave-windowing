"""Tabular PhaseNet threshold analysis; no waveform or model dependencies."""
from __future__ import annotations

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "4")

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

SEEDS = (20261106, 20261107, 20261108)
GRID = np.array([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90]) / 100
METRICS = ("detection_rate", "success_100ms", "success_500ms", "success_1000ms",
           "conditional_hit_500ms", "conditional_MAE_s", "conditional_MedAE_s",
           "conditional_Q95_s", "conditional_hit_500ms_seed_mean", "conditional_MAE_pooled_s")
PRIMARY = ("detection_rate", "success_500ms", "conditional_hit_500ms", "conditional_MAE_s")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ordered_ids(frame):
    return hashlib.sha256(("\n".join(frame.window_id.astype(str)) + "\n").encode()).hexdigest()


def weights(frame):
    records = frame.groupby("event_id", sort=False).record_id.transform("nunique").to_numpy()
    windows = frame.groupby(["event_id", "record_id"], sort=False).window_id.transform("size").to_numpy()
    result = 1.0 / (frame.event_id.nunique() * records * windows)
    np.testing.assert_allclose(result.sum(), 1, rtol=0, atol=1e-13)
    return result


def validate_frame(frame):
    assert len(frame) == 11640 and frame.window_id.is_unique
    assert (frame.record_id.nunique(), frame.event_id.nunique(), frame.station_id.nunique()) == (5848, 1293, 13)
    assert frame[["window_id", "record_id", "event_id", "station_id"]].notna().all().all()
    assert frame.p_rel_ns.dtype.kind in "iu"
    np.testing.assert_array_equal(frame.reference_P_ns - frame.core_start_ns, frame.p_rel_ns)
    assert frame.p_rel_ns.between(70_000_000, 29_930_000_000).all()
    np.testing.assert_allclose(frame.weight, weights(frame), rtol=0, atol=1e-14)


def validate_predictions(arrays, count):
    fields = ("P_argmax_restricted", "P_argmax_full", "P_threshold", "P_max_probability")
    assert set(arrays) == set(fields)
    for name in fields:
        assert arrays[name].shape == (count,)
    restricted, full, threshold, maximum = [arrays[name] for name in fields]
    assert restricted.dtype.kind in "iu" and full.dtype.kind in "iu" and threshold.dtype.kind in "iu"
    assert restricted.min() >= 7 and restricted.max() <= 2993
    assert full.min() >= 0 and full.max() <= 3000
    assert maximum.dtype == np.float32
    assert np.isfinite(maximum).all() and maximum.min() >= 0 and maximum.max() <= 1
    np.testing.assert_array_equal(threshold, np.where(maximum >= np.float32(.30), full, -1))
    inside = (full >= 7) & (full <= 2993)
    np.testing.assert_array_equal(full[inside], restricted[inside])


def ratio(top, bottom):
    top, bottom = np.broadcast_arrays(np.asarray(top, float), np.asarray(bottom, float))
    return np.divide(top, bottom, out=np.full(top.shape, np.nan), where=bottom > 0)


def scopes(frame):
    truth = frame.p_rel_ns.to_numpy(np.int64)
    return {"all": np.ones(len(frame), bool), "leading": truth < 3_000_000_000,
            "interior": (truth >= 3_000_000_000) & (truth < 27_000_000_000),
            "trailing": truth >= 27_000_000_000}


def quantiles(error, mass):
    """The E3 inverted-CDF convention, including its stated FP64 roundoff guard."""
    positive = mass > 0
    if not positive.any():
        return np.full(2, np.nan)
    error, mass = error[positive], mass[positive]
    order = np.argsort(error, kind="stable")
    cumulative = np.cumsum(mass[order].astype(np.longdouble))
    total = cumulative[-1]
    targets = np.array([.5, .95], dtype=np.longdouble) * total
    index = np.searchsorted(cumulative + 8 * np.finfo(float).eps * total, targets, side="left")
    return error[order[np.minimum(index, len(error) - 1)]] / 1e9


def aggregate(raw):
    """raw axes: optional draws, 2 arms, 3 seeds, 14 thresholds, 5 numerators."""
    detection = raw[..., 0]
    mean = raw.mean(axis=-3)
    result = {"detection_rate": mean[..., 0], "success_100ms": mean[..., 1],
              "success_500ms": mean[..., 2], "success_1000ms": mean[..., 3],
              "conditional_hit_500ms": ratio(mean[..., 2], mean[..., 0]),
              "conditional_MAE_s": ratio(raw[..., 4], detection).mean(axis=-2),
              "conditional_hit_500ms_seed_mean": ratio(raw[..., 2], detection).mean(axis=-2),
              "conditional_MAE_pooled_s": ratio(mean[..., 4], mean[..., 0])}
    return result


def score(frame, predictions, regime="Static", selection="restricted_A"):
    """Return full-precision per-seed and mean tables plus sufficient coefficients."""
    seed_rows, summary_rows, coefficient_blocks = [], [], {}
    picks = np.stack([predictions[arm, seed]["P_argmax_full"] for arm in "AB" for seed in SEEDS], axis=1)
    maximum = np.stack([predictions[arm, seed]["P_max_probability"] for arm in "AB" for seed in SEEDS], axis=1)
    for scope, mask in scopes(frame).items():
        selected = frame.loc[mask].reset_index(drop=True)
        mass = weights(selected)
        truth = selected.p_rel_ns.to_numpy(np.int64)
        error = np.abs(picks[mask].astype(np.int64) * 10_000_000 - truth[:, None])
        detected = maximum[mask, :, None] >= GRID.astype(np.float32)[None, None, :]
        coefficients = np.stack([detected, detected & (error[..., None] <= 100_000_000),
                                 detected & (error[..., None] <= 500_000_000),
                                 detected & (error[..., None] <= 1_000_000_000),
                                 detected * (error[..., None] / 1e9)], axis=-1).astype(float)
        raw = (mass[:, None, None, None] * coefficients).sum(axis=0, dtype=np.longdouble).astype(float).reshape(2, 3, 14, 5)
        values = aggregate(raw)
        quantile = np.empty((2, 3, 14, 2))
        counts = detected.sum(axis=0).reshape(2, 3, 14)
        hits = (detected & (error[..., None] <= 500_000_000)).sum(axis=0).reshape(2, 3, 14)
        for arm_index, arm in enumerate("AB"):
            for seed_index, seed in enumerate(SEEDS):
                for level, tau in enumerate(GRID):
                    slot = arm_index * 3 + seed_index
                    q = quantiles(error[:, slot], mass * detected[:, slot, level])
                    quantile[arm_index, seed_index, level] = q
                    det, succ100, succ500, succ1000, numerator = raw[arm_index, seed_index, level]
                    seed_rows.append(dict(panel="BR", regime=regime, selection=selection, scope=scope,
                                          windows=len(selected), arm=arm, seed=seed, tau=tau,
                                          detected_windows=int(counts[arm_index, seed_index, level]),
                                          success_500ms_windows=int(hits[arm_index, seed_index, level]),
                                          detection_rate=det, success_100ms=succ100, success_500ms=succ500,
                                          success_1000ms=succ1000, conditional_hit_500ms=float(ratio(succ500, det)),
                                          conditional_MAE_s=float(ratio(numerator, det)),
                                          conditional_MedAE_s=q[0], conditional_Q95_s=q[1]))
        values["conditional_MedAE_s"] = quantile[..., 0].mean(axis=1)
        values["conditional_Q95_s"] = quantile[..., 1].mean(axis=1)
        for level, tau in enumerate(GRID):
            row = dict(panel="BR", regime=regime, selection=selection, scope=scope, windows=len(selected), tau=tau)
            for key in METRICS:
                first, second = values[key][:, level]
                row.update({f"A_{key}": first, f"B_{key}": second, f"delta_{key}": second - first})
            for arm_index, arm in enumerate("AB"):
                row[f"{arm}_detected_windows"] = int(counts[arm_index, :, level].sum())
                row[f"{arm}_active_seeds"] = int((counts[arm_index, :, level] > 0).sum())
            summary_rows.append(row)
        coefficient_blocks[scope] = (selected, mass, coefficients)
    return pd.DataFrame(seed_rows), pd.DataFrame(summary_rows), coefficient_blocks


def bootstrap(frame, mass, coefficients, scope, regime="Static", selection="restricted_A"):
    """Original BR schedule: 2,000 crossed Poisson draws, seed-specific ratios."""
    event, events = pd.factorize(frame.event_id, sort=True)
    site, sites = pd.factorize(frame.station_id, sort=True)
    rng_seed = 2026121206 + 400 + ("all", "interior", "trailing", "leading").index(scope)
    rng = np.random.default_rng(rng_seed)
    event_mass = rng.poisson(1.0, (2000, len(events))).astype(float)
    site_mass = rng.poisson(1.0, (2000, len(sites))).astype(float)
    flat = coefficients.reshape(len(frame), -1)
    cells = np.zeros((len(events), len(sites), flat.shape[1] + 1))
    np.add.at(cells, (event, site), mass[:, None] * np.column_stack([np.ones(len(frame)), flat]))
    totals = np.zeros((2000, flat.shape[1] + 1))
    for station in range(len(sites)):
        totals += (event_mass @ cells[:, station]) * site_mass[:, station, None]
    valid_mass = totals[:, 0] > 0
    raw = ratio(totals[valid_mass, 1:], totals[valid_mass, :1]).reshape(-1, 2, 3, 14, 5)
    values = aggregate(raw)
    rows = []
    for metric in PRIMARY:
        for level, tau in enumerate(GRID):
            first, second = values[metric][:, :, level].T
            delta = second - first
            valid = np.isfinite(delta)
            limits = np.quantile(np.column_stack([first, second, delta])[valid], [.025, .975], axis=0, method="linear") if valid.any() else np.full((2, 3), np.nan)
            rows.append(dict(panel="BR", regime=regime, selection=selection, scope=scope, tau=tau, metric=metric,
                             A_lower=limits[0, 0], A_upper=limits[1, 0], B_lower=limits[0, 1], B_upper=limits[1, 1],
                             lower=limits[0, 2], upper=limits[1, 2], level_pct=95, draws=2000, valid_draws=int(valid.sum()),
                             valid_mass_draws=int(valid_mass.sum()), rng="numpy.default_rng/PCG64", rng_seed=rng_seed))
    return pd.DataFrame(rows)
