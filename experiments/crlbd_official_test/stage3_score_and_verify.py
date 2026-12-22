"""Phase 4 & Phase 5: Stratified statistical estimation (all / seen_stations / unseen_stations +
station_heldout sensitivity), Eq. (1)-(3) additive edge-share decomposition, 12-bin standardized
interior, 10,000-draw crossed earthquake-by-station Poisson(1) resampling, and automated
consistency verification.

Outputs under --out-dir:
  - summary_metrics.csv
  - bootstrap_intervals.json
  - consistency_verification.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SECOND = 1_000_000_000.0
SAMPLE_NS = 10_000_000
SEEDS = (20261106, 20261107, 20261108)
DRAWS = 10000
BOOT_SEED = 2026122210

# Canonical model definitions: (model_label, col_prefix_R, col_prefix_E, col_suffix_template)
PRIMARY_MODELS = [
    ("C40", "pick_R", "pick_E", "{arm}_C_b40_s{seed}"),
    ("CZ40", "pick_R", "pick_E", "{arm}_CZ_b40_s{seed}"),
    ("Z40", "pick_R", "pick_E", "{arm}_Z_b40_s{seed}"),
    ("PhaseNet_static", "pick_R", "pick_E", "{arm}_PhaseNet_static_s{seed}"),
    ("PhaseNet_dynamic", "pick_R", "pick_E", "{arm}_PhaseNet_dynamic_s{seed}"),
]
SENSITIVITY_MODELS = [
    ("PhaseNet_static_full", "pickfull_R", "pickfull_E", "{arm}_PhaseNet_static_s{seed}"),
    ("PhaseNet_dynamic_full", "pickfull_R", "pickfull_E", "{arm}_PhaseNet_dynamic_s{seed}"),
]
ALL_MODELS = PRIMARY_MODELS + SENSITIVITY_MODELS


def require(ok: bool, msg: str) -> None:
    if not bool(ok):
        raise RuntimeError(msg)


def compute_event_equal_weights(event_ids: np.ndarray) -> np.ndarray:
    s = pd.Series(event_ids).astype(str)
    counts = s.value_counts()
    w = (1.0 / (len(counts) * s.map(counts).to_numpy(dtype=np.float64))).astype(np.float64)
    require(abs(float(w.sum()) - 1.0) < 1e-12, f"Weights sum != 1: {w.sum():.17g}")
    return w


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """First value where weighted empirical CDF reaches q (matches OR3 PROTOCOL.md)."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    order = np.argsort(v, kind="mergesort")
    v_s = v[order]
    w_s = w[order]
    cdf = np.cumsum(w_s)
    cdf /= cdf[-1]
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(idx, len(v_s) - 1)
    return float(v_s[idx])


def make_poisson_matrices(
    event_ids: np.ndarray,
    station_ids: np.ndarray,
    seed: int,
    draws: int = DRAWS,
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], dict]:
    """Generate deterministic PCG64 Poisson(1) crossed event x station multiplier matrices."""
    ev_uniq = sorted(set(str(x) for x in event_ids))
    st_uniq = sorted(set(str(x) for x in station_ids))
    ev_map = {k: i for i, k in enumerate(ev_uniq)}
    st_map = {k: i for i, k in enumerate(st_uniq)}
    ev_idx = np.array([ev_map[str(x)] for x in event_ids], dtype=np.int64)
    st_idx = np.array([st_map[str(x)] for x in station_ids], dtype=np.int64)

    gen = np.random.Generator(np.random.PCG64(seed))
    combined = hashlib.sha256()
    mats = []
    for width in (len(ev_uniq), len(st_uniq)):
        mat = np.empty((draws, width), dtype=np.uint8)
        for off in range(0, draws, 250):
            blk = gen.poisson(1, size=(min(250, draws - off), width)).astype("<i8", copy=False)
            require(int(blk.max()) < 256, "Poisson(1) multiplier overflow")
            combined.update(blk.tobytes())
            mat[off : off + len(blk)] = blk
        mats.append(mat)

    meta = {
        "seed": int(seed),
        "draws": int(draws),
        "n_events": len(ev_uniq),
        "n_stations": len(st_uniq),
        "event_ids_sha256": hashlib.sha256("".join(k + "\n" for k in ev_uniq).encode()).hexdigest(),
        "station_ids_sha256": hashlib.sha256("".join(k + "\n" for k in st_uniq).encode()).hexdigest(),
        "multipliers_sha256": combined.hexdigest(),
    }
    return (mats[0], mats[1]), (ev_idx, st_idx), meta


def crossed_bootstrap_matrix(
    ev_idx: np.ndarray,
    st_idx: np.ndarray,
    matrices: tuple[np.ndarray, np.ndarray],
    weights: np.ndarray,
    values: np.ndarray,
    workers: int = 8,
    block_size: int = 200,
) -> np.ndarray:
    """Exact crossed event x station fixed-base-weight Poisson(1) bootstrap for (N, M) values.

    Uses exact grouped (event, station) cell reduction before matmul.
    """
    ev_mat, st_mat = matrices
    draws = ev_mat.shape[0]
    width = st_mat.shape[1]
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    w = np.asarray(weights, dtype=np.float64)

    keys = ev_idx * width + st_idx
    cells, inv = np.unique(keys, return_inverse=True)
    cell_ev = cells // width
    cell_st = cells % width

    coeffs = np.column_stack((w, w[:, None] * v))
    grouped = np.zeros((len(cells), coeffs.shape[1]), dtype=np.float64)
    np.add.at(grouped, inv, coeffs)

    def _run_blk(start: int) -> np.ndarray:
        stop = min(start + block_size, draws)
        freq = ev_mat[start:stop, cell_ev].astype(np.float64) * st_mat[start:stop, cell_st]
        totals = freq @ grouped
        denom = totals[:, :1]
        return np.divide(
            totals[:, 1:],
            denom,
            out=np.full((stop - start, v.shape[1]), np.nan, dtype=np.float64),
            where=denom > 0.0,
        )

    starts = list(range(0, draws, block_size))
    if workers <= 1:
        chunks = [_run_blk(s) for s in starts]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            chunks = list(ex.map(_run_blk, starts))
    return np.concatenate(chunks, axis=0)


def crossed_bootstrap_std12(
    ev_idx: np.ndarray,
    st_idx: np.ndarray,
    matrices: tuple[np.ndarray, np.ndarray],
    w_int: np.ndarray,
    bins_R: np.ndarray,
    bins_E: np.ndarray,
    vR: np.ndarray,
    vE: np.ndarray,
    q_avg: np.ndarray,
    workers: int = 8,
    block_size: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """In-draw 12-bin standardized interior bootstrap (uniform_12bin & average_empirical_12bin)."""
    ev_mat, st_mat = matrices
    draws = ev_mat.shape[0]
    width = st_mat.shape[1]
    n_cols = vR.shape[1]
    q_uni = np.full(12, 1.0 / 12.0, dtype=np.float64)

    bin_R = []
    bin_E = []
    for k in range(12):
        for bins, vals, dest in ((bins_R, vR, bin_R), (bins_E, vE, bin_E)):
            idx = np.flatnonzero(bins == k)
            if len(idx) == 0:
                dest.append(None)
                continue
            keys = ev_idx[idx] * width + st_idx[idx]
            cells, inv = np.unique(keys, return_inverse=True)
            coeffs = np.column_stack((w_int[idx], w_int[idx][:, None] * vals[idx]))
            grp = np.zeros((len(cells), coeffs.shape[1]), dtype=np.float64)
            np.add.at(grp, inv, coeffs)
            dest.append((cells // width, cells % width, grp))

    def _run_blk(start: int) -> tuple[np.ndarray, np.ndarray]:
        stop = min(start + block_size, draws)
        B = stop - start
        ev_b = ev_mat[start:stop]
        st_b = st_mat[start:stop]
        mR = np.full((B, 12, n_cols), np.nan, dtype=np.float64)
        mE = np.full((B, 12, n_cols), np.nan, dtype=np.float64)
        ok = np.ones(B, dtype=bool)
        for k in range(12):
            if bin_R[k] is None or bin_E[k] is None:
                ok[:] = False
                continue
            ce, cs, grp = bin_R[k]
            tr = (ev_b[:, ce].astype(np.float64) * st_b[:, cs]) @ grp
            wr = tr[:, 0]
            ok &= wr > 0.0
            mR[:, k, :] = np.divide(tr[:, 1:], wr[:, None], out=np.full((B, n_cols), np.nan), where=wr[:, None] > 0.0)

            ce2, cs2, grp2 = bin_E[k]
            te = (ev_b[:, ce2].astype(np.float64) * st_b[:, cs2]) @ grp2
            we = te[:, 0]
            ok &= we > 0.0
            mE[:, k, :] = np.divide(te[:, 1:], we[:, None], out=np.full((B, n_cols), np.nan), where=we[:, None] > 0.0)

        diff = mE - mR  # (B, 12, n_cols)
        out_uni = np.einsum("k,bkc->bc", q_uni, diff)
        out_avg = np.einsum("k,bkc->bc", q_avg, diff)
        out_uni[~ok] = np.nan
        out_avg[~ok] = np.nan
        return out_uni, out_avg

    starts = list(range(0, draws, block_size))
    if workers <= 1:
        parts = [_run_blk(s) for s in starts]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_run_blk, starts))
    return (
        np.concatenate([p[0] for p in parts], axis=0),
        np.concatenate([p[1] for p in parts], axis=0),
    )


def summarize_draws(point: float, samples: np.ndarray) -> dict[str, Any]:
    s = np.asarray(samples, dtype=np.float64)
    valid = s[np.isfinite(s)]
    if len(valid) > 0:
        lo, hi = np.quantile(valid, [0.025, 0.975], method="linear")
        boot_mean = float(valid.mean())
        boot_sd = float(valid.std(ddof=1)) if len(valid) > 1 else 0.0
        prop_lt0 = float((valid < 0.0).mean())
    else:
        lo = hi = boot_mean = boot_sd = prop_lt0 = float("nan")
    return {
        "estimate": float(point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "boot_mean": boot_mean,
        "boot_sd": boot_sd,
        "prop_lt_0": prop_lt0,
        "draws": int(len(s)),
        "valid_draws": int(len(valid)),
        "nonestimable_draws": int(len(s) - len(valid)),
    }


def extract_errors_ns(df: pd.DataFrame, pfx_R: str, pfx_E: str, tmpl: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (err_R_ns, err_E_ns), each shape (N, 2, 3) int64 for arms (A, B) x 3 seeds."""
    n = len(df)
    pR = df["p_rel_ns_R"].to_numpy(np.int64)
    pE = df["p_rel_ns_E"].to_numpy(np.int64)
    err_R = np.empty((n, 2, 3), dtype=np.int64)
    err_E = np.empty((n, 2, 3), dtype=np.int64)
    for ai, arm in enumerate(("A", "B")):
        for si, seed in enumerate(SEEDS):
            suf = tmpl.format(arm=arm, seed=seed)
            cR = f"{pfx_R}_{suf}"
            cE = f"{pfx_E}_{suf}"
            require(cR in df.columns and cE in df.columns, f"Missing prediction columns {cR}/{cE}")
            pick_R = df[cR].to_numpy(np.int64)
            pick_E = df[cE].to_numpy(np.int64)
            err_R[:, ai, si] = np.abs(pick_R * SAMPLE_NS - pR)
            err_E[:, ai, si] = np.abs(pick_E * SAMPLE_NS - pE)
    return err_R, err_E


def single_arm_metrics(err_ns_1d: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """Compute distributional and tail metrics for a 1D error vector (in seconds or ns)."""
    err_s = err_ns_1d.astype(np.float64) / SECOND
    mae = float(w @ err_s)
    med = weighted_quantile(err_s, w, 0.5)
    q95 = weighted_quantile(err_s, w, 0.95)
    h100 = float(w @ (err_ns_1d <= 100_000_000))
    h500 = float(w @ (err_ns_1d <= 500_000_000))
    h1000 = float(w @ (err_ns_1d <= 1_000_000_000))
    g1 = float(w @ (err_ns_1d > 1_000_000_000))
    g2 = float(w @ (err_ns_1d > 2_000_000_000))
    g5 = float(w @ (err_ns_1d > 5_000_000_000))
    capped = float(w @ np.minimum(err_s, 1.0))
    excess = float(w @ np.maximum(err_s - 1.0, 0.0))
    require(abs((capped + excess) - mae) < 1e-12, f"MAE != capped + excess: {mae} vs {capped + excess}")
    return {
        "MAE_s": mae,
        "MedAE_s": med,
        "Q95_s": q95,
        "hit_100ms": h100,
        "hit_500ms": h500,
        "hit_1000ms": h1000,
        "gross_gt1": g1,
        "gross_gt2": g2,
        "gross_gt5": g5,
        "err_capped_1s": capped,
        "err_excess_gt1s": excess,
    }


def pooled_arm_metrics(err_ns_3: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """Pooled metrics across 3 seeds: per-window seed mean for linear expectations;
    per-window seed-mean error for weighted MedAE/Q95 (and seed-averaged quantiles also tracked)."""
    # Linear expectations are identical whether averaging seeds first or averaging seed means
    err_s_3 = err_ns_3.astype(np.float64) / SECOND
    err_s_mean = err_s_3.mean(axis=1)
    mae = float(w @ err_s_mean)
    med = float(np.mean([weighted_quantile(err_s_3[:, s], w, 0.5) for s in range(3)]))
    q95 = float(np.mean([weighted_quantile(err_s_3[:, s], w, 0.95) for s in range(3)]))
    h100 = float(w @ (err_ns_3 <= 100_000_000).mean(axis=1))
    h500 = float(w @ (err_ns_3 <= 500_000_000).mean(axis=1))
    h1000 = float(w @ (err_ns_3 <= 1_000_000_000).mean(axis=1))
    g1 = float(w @ (err_ns_3 > 1_000_000_000).mean(axis=1))
    g2 = float(w @ (err_ns_3 > 2_000_000_000).mean(axis=1))
    g5 = float(w @ (err_ns_3 > 5_000_000_000).mean(axis=1))
    capped = float(w @ np.minimum(err_s_3, 1.0).mean(axis=1))
    excess = float(w @ np.maximum(err_s_3 - 1.0, 0.0).mean(axis=1))
    require(abs((capped + excess) - mae) < 1e-12, f"Pooled MAE != capped + excess: {mae} vs {capped + excess}")
    return {
        "MAE_s": mae,
        "MedAE_s": med,
        "Q95_s": q95,
        "hit_100ms": h100,
        "hit_500ms": h500,
        "hit_1000ms": h1000,
        "gross_gt1": g1,
        "gross_gt2": g2,
        "gross_gt5": g5,
        "err_capped_1s": capped,
        "err_excess_gt1s": excess,
    }


def evaluate_stratum(
    stratum_name: str,
    df: pd.DataFrame,
    ev_idx: np.ndarray,
    st_idx: np.ndarray,
    matrices: tuple[np.ndarray, np.ndarray],
    workers: int,
) -> tuple[list[dict], dict, dict]:
    """Compute all point estimates, Eq. (3) decomposition, matched interior/edge, 12-bin std,
    and 10,000-draw crossed Poisson(1) bootstrap CIs for one stratum."""
    t0 = time.time()
    n = len(df)
    w = compute_event_equal_weights(df["event_id"].to_numpy())
    seg = df["expanded_segment"].astype(str).to_numpy()
    m_L = (seg == "leading").astype(np.float64)
    m_I = (seg == "interior").astype(np.float64)
    m_T = (seg == "trailing").astype(np.float64)
    m_edge = m_L + m_T
    require(np.allclose(m_L + m_I + m_T, 1.0), "Segments do not partition stratum")

    W_L = float(w @ m_L)
    W_I = float(w @ m_I)
    W_T = float(w @ m_T)
    W_edge = W_L + W_T
    require(abs((W_L + W_I + W_T) - 1.0) < 1e-12, "Segment weights do not sum to 1")

    # Conditional matched-interior and matched-edge subsets
    int_pos = np.flatnonzero(seg == "interior")
    edge_pos = np.flatnonzero(seg != "interior")
    w_int = compute_event_equal_weights(df["event_id"].to_numpy()[int_pos])
    w_edge = compute_event_equal_weights(df["event_id"].to_numpy()[edge_pos])
    bins_R_int = df["r_bin"].to_numpy(np.int64)[int_pos]
    bins_E_int = df["e_bin"].to_numpy(np.int64)[int_pos]
    require(bool(((bins_R_int >= 0) & (bins_R_int < 12)).all()), "Invalid r_bin in interior")
    require(bool(((bins_E_int >= 0) & (bins_E_int < 12)).all()), "Invalid e_bin in interior")

    # 12-bin empirical target distribution q_avg on matched interior
    W_R_bins = np.array([float(w_int[bins_R_int == k].sum()) for k in range(12)], dtype=np.float64)
    W_E_bins = np.array([float(w_int[bins_E_int == k].sum()) for k in range(12)], dtype=np.float64)
    require(bool((W_R_bins > 0).all() and (W_E_bins > 0).all()), f"Empty 12-bin in {stratum_name}")
    q_uni = np.full(12, 1.0 / 12.0, dtype=np.float64)
    q_avg = 0.5 * (W_R_bins + W_E_bins)

    n_events = int(df["event_id"].nunique())
    n_stations = int(df["station_id"].nunique())

    summary_rows: list[dict] = []
    boot_vecs_full: dict[str, np.ndarray] = {}
    boot_vecs_int: dict[str, np.ndarray] = {}
    boot_vecs_edge: dict[str, np.ndarray] = {}
    std12_R_list: list[np.ndarray] = []
    std12_E_list: list[np.ndarray] = []
    std12_names: list[str] = []

    pooled_points: dict[str, dict[str, float]] = {}
    max_decomp_resid = 0.0

    for model_name, pfx_R, pfx_E, tmpl in ALL_MODELS:
        err_R_ns, err_E_ns = extract_errors_ns(df, pfx_R, pfx_E, tmpl)
        err_R_s = err_R_ns.astype(np.float64) / SECOND  # (N, 2, 3)
        err_E_s = err_E_ns.astype(np.float64) / SECOND

        # Per-seed sign checks
        seed_dR, seed_dE, seed_I = [], [], []

        for s_idx, seed_label in enumerate((*SEEDS, "pooled")):
            if seed_label == "pooled":
                rA = err_R_s[:, 0, :].mean(axis=1)
                rB = err_R_s[:, 1, :].mean(axis=1)
                eA = err_E_s[:, 0, :].mean(axis=1)
                eB = err_E_s[:, 1, :].mean(axis=1)
                mRA = pooled_arm_metrics(err_R_ns[:, 0, :], w)
                mRB = pooled_arm_metrics(err_R_ns[:, 1, :], w)
                mEA = pooled_arm_metrics(err_E_ns[:, 0, :], w)
                mEB = pooled_arm_metrics(err_E_ns[:, 1, :], w)
            else:
                rA = err_R_s[:, 0, s_idx]
                rB = err_R_s[:, 1, s_idx]
                eA = err_E_s[:, 0, s_idx]
                eB = err_E_s[:, 1, s_idx]
                mRA = single_arm_metrics(err_R_ns[:, 0, s_idx], w)
                mRB = single_arm_metrics(err_R_ns[:, 1, s_idx], w)
                mEA = single_arm_metrics(err_E_ns[:, 0, s_idx], w)
                mEB = single_arm_metrics(err_E_ns[:, 1, s_idx], w)

            dR_vec = rB - rA
            dE_vec = eB - eA
            h_vec = dE_vec - dR_vec

            Delta_R = float(w @ dR_vec)
            Delta_E = float(w @ dE_vec)
            I_all = Delta_E - Delta_R
            H_L = float(w @ (h_vec * m_L))
            H_I = float(w @ (h_vec * m_I))
            H_T = float(w @ (h_vec * m_T))
            H_edge = H_L + H_T
            resid = abs((H_L + H_I + H_T) - I_all)
            require(resid < 1e-9, f"Additive decomposition residual >= 1e-9 for {stratum_name}/{model_name}/{seed_label}: {resid}")
            max_decomp_resid = max(max_decomp_resid, resid)

            share_L = H_L / I_all if I_all != 0.0 else float("nan")
            share_I = H_I / I_all if I_all != 0.0 else float("nan")
            share_T = H_T / I_all if I_all != 0.0 else float("nan")
            share_edge = H_edge / I_all if I_all != 0.0 else float("nan")

            # Matched interior
            Delta_int_R = float(w_int @ dR_vec[int_pos])
            Delta_int_E = float(w_int @ dE_vec[int_pos])
            I_interior = Delta_int_E - Delta_int_R

            # 12-bin standardized interior
            bR_means = np.array([float(w_int[bins_R_int == k] @ dR_vec[int_pos][bins_R_int == k]) / W_R_bins[k] for k in range(12)])
            bE_means = np.array([float(w_int[bins_E_int == k] @ dE_vec[int_pos][bins_E_int == k]) / W_E_bins[k] for k in range(12)])
            Delta_R_std12_uni = float(q_uni @ bR_means)
            Delta_E_std12_uni = float(q_uni @ bE_means)
            I_int_std12_uni = Delta_E_std12_uni - Delta_R_std12_uni

            Delta_R_std12_avg = float(q_avg @ bR_means)
            Delta_E_std12_avg = float(q_avg @ bE_means)
            I_int_std12_avg = Delta_E_std12_avg - Delta_R_std12_avg

            # Matched edge
            Delta_edge_R = float(w_edge @ dR_vec[edge_pos])
            Delta_edge_E = float(w_edge @ dE_vec[edge_pos])
            I_edge = Delta_edge_E - Delta_edge_R

            if seed_label != "pooled":
                seed_dR.append(Delta_R)
                seed_dE.append(Delta_E)
                seed_I.append(I_all)
                sign_consistent_dR = None
                sign_consistent_dE = None
                sign_consistent_I = None
            else:
                sign_consistent_dR = bool(all(x > 0 for x in seed_dR) or all(x < 0 for x in seed_dR))
                sign_consistent_dE = bool(all(x > 0 for x in seed_dE) or all(x < 0 for x in seed_dE))
                sign_consistent_I = bool(all(x > 0 for x in seed_I) or all(x < 0 for x in seed_I))

            row = {
                "stratum": stratum_name,
                "model": model_name,
                "is_primary": model_name in [m[0] for m in PRIMARY_MODELS],
                "seed": str(seed_label),
                "records": n,
                "events": n_events,
                "stations": n_stations,
                "W_L": W_L, "W_I": W_I, "W_T": W_T, "W_edge": W_edge,
                "MAE_R_A_s": mRA["MAE_s"], "MAE_R_B_s": mRB["MAE_s"], "Delta_R_s": Delta_R,
                "MAE_E_A_s": mEA["MAE_s"], "MAE_E_B_s": mEB["MAE_s"], "Delta_E_s": Delta_E,
                "I_all_s": I_all,
                "H_L_s": H_L, "H_I_s": H_I, "H_T_s": H_T, "H_edge_s": H_edge,
                "decomp_residual_s": resid,
                "share_L_pct": 100.0 * share_L, "share_I_pct": 100.0 * share_I,
                "share_T_pct": 100.0 * share_T, "share_edge_pct": 100.0 * share_edge,
                "Delta_int_R_s": Delta_int_R, "Delta_int_E_s": Delta_int_E, "I_interior_s": I_interior,
                "Delta_R_std12_uni_s": Delta_R_std12_uni, "Delta_E_std12_uni_s": Delta_E_std12_uni,
                "I_interior_std12_uni_s": I_int_std12_uni,
                "I_interior_std12_avg_s": I_int_std12_avg,
                "Delta_edge_R_s": Delta_edge_R, "Delta_edge_E_s": Delta_edge_E, "I_edge_s": I_edge,
                "ranking_reversed": bool(Delta_R > 0 and Delta_E < 0),
                "all_seeds_Delta_R_pos": bool(all(x > 0 for x in seed_dR)) if seed_label == "pooled" else (Delta_R > 0),
                "all_seeds_Delta_E_neg": bool(all(x < 0 for x in seed_dE)) if seed_label == "pooled" else (Delta_E < 0),
                "all_seeds_I_neg": bool(all(x < 0 for x in seed_I)) if seed_label == "pooled" else (I_all < 0),
                "sign_consistent_dR": sign_consistent_dR,
                "sign_consistent_dE": sign_consistent_dE,
                "sign_consistent_I": sign_consistent_I,
                # Distributional & tail metrics
                "MedAE_R_A_s": mRA["MedAE_s"], "MedAE_R_B_s": mRB["MedAE_s"],
                "MedAE_E_A_s": mEA["MedAE_s"], "MedAE_E_B_s": mEB["MedAE_s"],
                "Q95_R_A_s": mRA["Q95_s"], "Q95_R_B_s": mRB["Q95_s"],
                "Q95_E_A_s": mEA["Q95_s"], "Q95_E_B_s": mEB["Q95_s"],
                "hit_100ms_R_A": mRA["hit_100ms"], "hit_100ms_R_B": mRB["hit_100ms"],
                "hit_100ms_E_A": mEA["hit_100ms"], "hit_100ms_E_B": mEB["hit_100ms"],
                "hit_500ms_R_A": mRA["hit_500ms"], "hit_500ms_R_B": mRB["hit_500ms"],
                "hit_500ms_E_A": mEA["hit_500ms"], "hit_500ms_E_B": mEB["hit_500ms"],
                "hit_1000ms_R_A": mRA["hit_1000ms"], "hit_1000ms_R_B": mRB["hit_1000ms"],
                "hit_1000ms_E_A": mEA["hit_1000ms"], "hit_1000ms_E_B": mEB["hit_1000ms"],
                "gross_gt1_R_A": mRA["gross_gt1"], "gross_gt1_R_B": mRB["gross_gt1"],
                "gross_gt1_E_A": mEA["gross_gt1"], "gross_gt1_E_B": mEB["gross_gt1"],
                "gross_gt2_R_A": mRA["gross_gt2"], "gross_gt2_R_B": mRB["gross_gt2"],
                "gross_gt2_E_A": mEA["gross_gt2"], "gross_gt2_E_B": mEB["gross_gt2"],
                "gross_gt5_R_A": mRA["gross_gt5"], "gross_gt5_R_B": mRB["gross_gt5"],
                "gross_gt5_E_A": mEA["gross_gt5"], "gross_gt5_E_B": mEB["gross_gt5"],
                "err_capped_1s_R_A": mRA["err_capped_1s"], "err_capped_1s_R_B": mRB["err_capped_1s"],
                "err_capped_1s_E_A": mEA["err_capped_1s"], "err_capped_1s_E_B": mEB["err_capped_1s"],
                "err_excess_gt1s_R_A": mRA["err_excess_gt1s"], "err_excess_gt1s_R_B": mRB["err_excess_gt1s"],
                "err_excess_gt1s_E_A": mEA["err_excess_gt1s"], "err_excess_gt1s_E_B": mEB["err_excess_gt1s"],
                "Delta_excess_gt1s_R": mRB["err_excess_gt1s"] - mRA["err_excess_gt1s"],
                "Delta_excess_gt1s_E": mEB["err_excess_gt1s"] - mEA["err_excess_gt1s"],
                "I_excess_gt1s": (mEB["err_excess_gt1s"] - mEA["err_excess_gt1s"]) - (mRB["err_excess_gt1s"] - mRA["err_excess_gt1s"]),
            }
            summary_rows.append(row)

            if seed_label == "pooled":
                pooled_points[model_name] = row
                # Collect pooled vectors for 10,000-draw crossed bootstrap
                boot_vecs_full[f"{model_name}__MAE_R_A"] = rA
                boot_vecs_full[f"{model_name}__MAE_R_B"] = rB
                boot_vecs_full[f"{model_name}__MAE_E_A"] = eA
                boot_vecs_full[f"{model_name}__MAE_E_B"] = eB
                boot_vecs_full[f"{model_name}__Delta_R"] = dR_vec
                boot_vecs_full[f"{model_name}__Delta_E"] = dE_vec
                boot_vecs_full[f"{model_name}__H_L"] = h_vec * m_L
                boot_vecs_full[f"{model_name}__H_I"] = h_vec * m_I
                boot_vecs_full[f"{model_name}__H_T"] = h_vec * m_T

                g1_dR = ((err_R_ns[:, 1, :] > 1_000_000_000).astype(np.float64) - (err_R_ns[:, 0, :] > 1_000_000_000).astype(np.float64)).mean(axis=1)
                g1_dE = ((err_E_ns[:, 1, :] > 1_000_000_000).astype(np.float64) - (err_E_ns[:, 0, :] > 1_000_000_000).astype(np.float64)).mean(axis=1)
                ex_dR = (np.maximum(err_R_s[:, 1, :] - 1.0, 0.0) - np.maximum(err_R_s[:, 0, :] - 1.0, 0.0)).mean(axis=1)
                ex_dE = (np.maximum(err_E_s[:, 1, :] - 1.0, 0.0) - np.maximum(err_E_s[:, 0, :] - 1.0, 0.0)).mean(axis=1)
                boot_vecs_full[f"{model_name}__Delta_gross_gt1_R"] = g1_dR
                boot_vecs_full[f"{model_name}__Delta_gross_gt1_E"] = g1_dE
                boot_vecs_full[f"{model_name}__Delta_excess_gt1s_R"] = ex_dR
                boot_vecs_full[f"{model_name}__Delta_excess_gt1s_E"] = ex_dE

                boot_vecs_int[f"{model_name}__Delta_int_R"] = dR_vec[int_pos]
                boot_vecs_int[f"{model_name}__Delta_int_E"] = dE_vec[int_pos]
                boot_vecs_edge[f"{model_name}__Delta_edge_R"] = dR_vec[edge_pos]
                boot_vecs_edge[f"{model_name}__Delta_edge_E"] = dE_vec[edge_pos]
                std12_R_list.append(dR_vec[int_pos])
                std12_E_list.append(dE_vec[int_pos])
                std12_names.append(model_name)

    # Execute 10,000-draw crossed bootstrap (full, matched interior, 12-bin std, matched edge)
    full_keys = list(boot_vecs_full.keys())
    B_full = crossed_bootstrap_matrix(ev_idx, st_idx, matrices, w, np.column_stack([boot_vecs_full[k] for k in full_keys]), workers=workers)
    draws_full = {k: B_full[:, j] for j, k in enumerate(full_keys)}

    int_keys = list(boot_vecs_int.keys())
    B_int = crossed_bootstrap_matrix(ev_idx[int_pos], st_idx[int_pos], matrices, w_int, np.column_stack([boot_vecs_int[k] for k in int_keys]), workers=workers)
    draws_int = {k: B_int[:, j] for j, k in enumerate(int_keys)}

    edge_keys = list(boot_vecs_edge.keys())
    B_edge = crossed_bootstrap_matrix(ev_idx[edge_pos], st_idx[edge_pos], matrices, w_edge, np.column_stack([boot_vecs_edge[k] for k in edge_keys]), workers=workers)
    draws_edge = {k: B_edge[:, j] for j, k in enumerate(edge_keys)}

    B_std_uni, B_std_avg = crossed_bootstrap_std12(
        ev_idx[int_pos], st_idx[int_pos], matrices, w_int,
        bins_R_int, bins_E_int,
        np.column_stack(std12_R_list), np.column_stack(std12_E_list),
        q_avg, workers=workers,
    )

    # Assemble intervals & verify in-draw additive identity
    intervals: dict[str, Any] = {}
    max_in_draw_resid = 0.0
    retained_draws: dict[str, np.ndarray] = {}

    for m_idx, (model_name, _, _, _) in enumerate(ALL_MODELS):
        pt = pooled_points[model_name]
        dR = draws_full[f"{model_name}__Delta_R"]
        dE = draws_full[f"{model_name}__Delta_E"]
        I_d = dE - dR
        HL = draws_full[f"{model_name}__H_L"]
        HI = draws_full[f"{model_name}__H_I"]
        HT = draws_full[f"{model_name}__H_T"]
        He = HL + HT
        valid_mask = np.isfinite(I_d) & np.isfinite(HL) & np.isfinite(HI) & np.isfinite(HT)
        if valid_mask.any():
            r_draw = float(np.max(np.abs((HL[valid_mask] + HI[valid_mask] + HT[valid_mask]) - I_d[valid_mask])))
            require(r_draw < 1e-9, f"In-draw additive residual >= 1e-9 for {stratum_name}/{model_name}: {r_draw}")
            max_in_draw_resid = max(max_in_draw_resid, r_draw)

        share_edge_draws = np.divide(100.0 * He, I_d, out=np.full_like(I_d, np.nan), where=np.isfinite(I_d) & (I_d != 0.0))
        I_int_draws = draws_int[f"{model_name}__Delta_int_E"] - draws_int[f"{model_name}__Delta_int_R"]
        I_edge_draws = draws_edge[f"{model_name}__Delta_edge_E"] - draws_edge[f"{model_name}__Delta_edge_R"]
        I_std_uni_draws = B_std_uni[:, m_idx]
        I_std_avg_draws = B_std_avg[:, m_idx]
        I_g1_draws = draws_full[f"{model_name}__Delta_gross_gt1_E"] - draws_full[f"{model_name}__Delta_gross_gt1_R"]
        I_ex_draws = draws_full[f"{model_name}__Delta_excess_gt1s_E"] - draws_full[f"{model_name}__Delta_excess_gt1s_R"]

        retained_draws[f"{model_name}__Delta_R"] = dR
        retained_draws[f"{model_name}__Delta_E"] = dE
        retained_draws[f"{model_name}__I_all"] = I_d
        retained_draws[f"{model_name}__share_edge_pct"] = share_edge_draws

        intervals[model_name] = {
            "MAE_R_A_s": summarize_draws(pt["MAE_R_A_s"], draws_full[f"{model_name}__MAE_R_A"]),
            "MAE_R_B_s": summarize_draws(pt["MAE_R_B_s"], draws_full[f"{model_name}__MAE_R_B"]),
            "Delta_R_s": summarize_draws(pt["Delta_R_s"], dR),
            "MAE_E_A_s": summarize_draws(pt["MAE_E_A_s"], draws_full[f"{model_name}__MAE_E_A"]),
            "MAE_E_B_s": summarize_draws(pt["MAE_E_B_s"], draws_full[f"{model_name}__MAE_E_B"]),
            "Delta_E_s": summarize_draws(pt["Delta_E_s"], dE),
            "I_all_s": summarize_draws(pt["I_all_s"], I_d),
            "H_L_s": summarize_draws(pt["H_L_s"], HL),
            "H_I_s": summarize_draws(pt["H_I_s"], HI),
            "H_T_s": summarize_draws(pt["H_T_s"], HT),
            "H_edge_s": summarize_draws(pt["H_edge_s"], He),
            "share_edge_pct": summarize_draws(pt["share_edge_pct"], share_edge_draws),
            "Delta_int_R_s": summarize_draws(pt["Delta_int_R_s"], draws_int[f"{model_name}__Delta_int_R"]),
            "Delta_int_E_s": summarize_draws(pt["Delta_int_E_s"], draws_int[f"{model_name}__Delta_int_E"]),
            "I_interior_s": summarize_draws(pt["I_interior_s"], I_int_draws),
            "I_interior_std12_uni_s": summarize_draws(pt["I_interior_std12_uni_s"], I_std_uni_draws),
            "I_interior_std12_avg_s": summarize_draws(pt["I_interior_std12_avg_s"], I_std_avg_draws),
            "Delta_edge_R_s": summarize_draws(pt["Delta_edge_R_s"], draws_edge[f"{model_name}__Delta_edge_R"]),
            "Delta_edge_E_s": summarize_draws(pt["Delta_edge_E_s"], draws_edge[f"{model_name}__Delta_edge_E"]),
            "I_edge_s": summarize_draws(pt["I_edge_s"], I_edge_draws),
            "Delta_gross_gt1_R": summarize_draws(pt["gross_gt1_R_B"] - pt["gross_gt1_R_A"], draws_full[f"{model_name}__Delta_gross_gt1_R"]),
            "Delta_gross_gt1_E": summarize_draws(pt["gross_gt1_E_B"] - pt["gross_gt1_E_A"], draws_full[f"{model_name}__Delta_gross_gt1_E"]),
            "I_gross_gt1": summarize_draws(
                (pt["gross_gt1_E_B"] - pt["gross_gt1_E_A"]) - (pt["gross_gt1_R_B"] - pt["gross_gt1_R_A"]),
                I_g1_draws,
            ),
            "Delta_excess_gt1s_R": summarize_draws(pt["Delta_excess_gt1s_R"], draws_full[f"{model_name}__Delta_excess_gt1s_R"]),
            "Delta_excess_gt1s_E": summarize_draws(pt["Delta_excess_gt1s_E"], draws_full[f"{model_name}__Delta_excess_gt1s_E"]),
            "I_excess_gt1s": summarize_draws(pt["I_excess_gt1s"], I_ex_draws),
        }

        # Attach primary 95% CIs onto pooled summary_rows for convenient CSV inspection
        for col_ci, key_ci in [
            ("Delta_R", "Delta_R_s"), ("Delta_E", "Delta_E_s"), ("I_all", "I_all_s"),
            ("H_L", "H_L_s"), ("H_I", "H_I_s"), ("H_T", "H_T_s"), ("H_edge", "H_edge_s"),
            ("share_edge_pct", "share_edge_pct"), ("I_interior", "I_interior_s"),
            ("I_interior_std12_uni", "I_interior_std12_uni_s"), ("I_edge", "I_edge_s"),
        ]:
            pt[f"{col_ci}_ci_low"] = intervals[model_name][key_ci]["ci_low"]
            pt[f"{col_ci}_ci_high"] = intervals[model_name][key_ci]["ci_high"]

    # Dynamic minus Static PhaseNet contrasts (D_R, D_E, J) and full-minus-restricted decoder sensitivity
    for base_label, dyn_m, sta_m in [
        ("PhaseNet_dynamic_minus_static", "PhaseNet_dynamic", "PhaseNet_static"),
        ("PhaseNet_static_full_minus_restricted", "PhaseNet_static_full", "PhaseNet_static"),
        ("PhaseNet_dynamic_full_minus_restricted", "PhaseNet_dynamic_full", "PhaseNet_dynamic"),
    ]:
        intervals[base_label] = {
            "Delta_R_diff_s": summarize_draws(
                pooled_points[dyn_m]["Delta_R_s"] - pooled_points[sta_m]["Delta_R_s"],
                retained_draws[f"{dyn_m}__Delta_R"] - retained_draws[f"{sta_m}__Delta_R"],
            ),
            "Delta_E_diff_s": summarize_draws(
                pooled_points[dyn_m]["Delta_E_s"] - pooled_points[sta_m]["Delta_E_s"],
                retained_draws[f"{dyn_m}__Delta_E"] - retained_draws[f"{sta_m}__Delta_E"],
            ),
            "I_all_diff_s": summarize_draws(
                pooled_points[dyn_m]["I_all_s"] - pooled_points[sta_m]["I_all_s"],
                retained_draws[f"{dyn_m}__I_all"] - retained_draws[f"{sta_m}__I_all"],
            ),
        }

    # Independent row-level vs grouped-cell bootstrap verification on first 200 draws (CZ40 & PhaseNet_static)
    ev_mat, st_mat = matrices
    probe_B = 200
    f_row = ev_mat[:probe_B, ev_idx].astype(np.float64) * st_mat[:probe_B, st_idx]
    probe_vals = np.column_stack([
        w,
        w * boot_vecs_full["CZ40__Delta_R"],
        w * boot_vecs_full["CZ40__Delta_E"],
        w * boot_vecs_full["PhaseNet_static__Delta_R"],
        w * boot_vecs_full["PhaseNet_static__Delta_E"],
    ])
    t_row = f_row @ probe_vals
    ind_boot = t_row[:, 1:] / t_row[:, :1]
    grp_boot = np.column_stack([
        draws_full["CZ40__Delta_R"][:probe_B],
        draws_full["CZ40__Delta_E"][:probe_B],
        draws_full["PhaseNet_static__Delta_R"][:probe_B],
        draws_full["PhaseNet_static__Delta_E"][:probe_B],
    ])
    valid_p = np.isfinite(ind_boot) & np.isfinite(grp_boot)
    boot_probe_err = float(np.max(np.abs(ind_boot[valid_p] - grp_boot[valid_p]))) if valid_p.any() else 0.0
    require(boot_probe_err < 1e-11, f"Grouped vs row bootstrap mismatch in {stratum_name}: {boot_probe_err}")

    diag = {
        "stratum": stratum_name,
        "records": n,
        "events": n_events,
        "stations": n_stations,
        "max_point_decomp_residual_s": float(max_decomp_resid),
        "max_indraw_decomp_residual_s": float(max_in_draw_resid),
        "boot_grouped_vs_row_max_err_s": float(boot_probe_err),
        "elapsed_s": round(time.time() - t0, 2),
        "retained_draws": retained_draws,
        "pooled_points": pooled_points,
    }
    print(
        f"[stage3] Stratum {stratum_name:22s}: N={n:5d}, E={n_events:4d}, S={n_stations:3d} "
        f"(decomp_resid={max_decomp_resid:.2e}, indraw_resid={max_in_draw_resid:.2e}, {diag['elapsed_s']}s)",
        flush=True,
    )
    return summary_rows, intervals, diag


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True, help="window_predictions.parquet")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 4))
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(args.predictions)
    n_total = len(df)
    print(f"[stage3] Loaded {args.predictions} ({n_total} paired records, {len(df.columns)} columns)", flush=True)

    # Single unified crossed Poisson(1) multiplier matrix across ALL official test events & stations
    # so seen_stations and unseen_stations share the EXACT same earthquake draws for direct contrast!
    matrices, (ev_all, st_all), boot_meta = make_poisson_matrices(
        df["event_id"].to_numpy(),
        df["station_id"].to_numpy(),
        seed=BOOT_SEED,
        draws=DRAWS,
    )
    print(f"[stage3] Generated {DRAWS} crossed Poisson(1) draws ({boot_meta['n_events']} events x {boot_meta['n_stations']} stations)", flush=True)

    strata_masks = [
        ("all", np.ones(n_total, dtype=bool)),
        ("seen_stations", df["station_seen_in_train"].to_numpy(bool)),
        ("unseen_stations", ~df["station_seen_in_train"].to_numpy(bool)),
        ("station_heldout_false", ~df["station_heldout"].to_numpy(bool)),
        ("station_heldout_true", df["station_heldout"].to_numpy(bool)),
    ]

    all_rows: list[dict] = []
    all_intervals: dict[str, Any] = {
        "schema": "crlbd-official-test-bootstrap-intervals/1.0",
        "method": "crossed_Poisson1_event_x_station_fixed_original_weights",
        "level_pct": 95,
        "resampling_schedule": boot_meta,
        "strata": {},
        "cross_stratum_contrasts": {},
    }
    stratum_diags: dict[str, dict] = {}

    for sname, mask in strata_masks:
        pos = np.flatnonzero(mask)
        sub_df = df.iloc[pos].reset_index(drop=True)
        rows, ivs, diag = evaluate_stratum(sname, sub_df, ev_all[pos], st_all[pos], matrices, workers=args.workers)
        all_rows.extend(rows)
        all_intervals["strata"][sname] = ivs
        stratum_diags[sname] = diag

    # Cross-stratum contrast: unseen_stations minus seen_stations (paired on shared earthquake draws!)
    for pair_name, s_a, s_b in [
        ("unseen_minus_seen", "unseen_stations", "seen_stations"),
        ("heldout_true_minus_false", "station_heldout_true", "station_heldout_false"),
    ]:
        out_c = {}
        for model_name, _, _, _ in PRIMARY_MODELS:
            out_c[model_name] = {}
            for mkey, pkey in [
                ("Delta_R_diff_s", "Delta_R"),
                ("Delta_E_diff_s", "Delta_E"),
                ("I_all_diff_s", "I_all"),
                ("share_edge_pct_diff", "share_edge_pct"),
            ]:
                pt_col = f"{pkey}_s" if pkey != "share_edge_pct" else "share_edge_pct"
                pt_diff = stratum_diags[s_a]["pooled_points"][model_name][pt_col] - stratum_diags[s_b]["pooled_points"][model_name][pt_col]
                dr_diff = stratum_diags[s_a]["retained_draws"][f"{model_name}__{pkey}"] - stratum_diags[s_b]["retained_draws"][f"{model_name}__{pkey}"]
                out_c[model_name][mkey] = summarize_draws(pt_diff, dr_diff)
        all_intervals["cross_stratum_contrasts"][pair_name] = out_c

    summary_df = pd.DataFrame(all_rows)
    summary_path = args.out_dir / "summary_metrics.csv"
    summary_df.to_csv(summary_path, index=False)

    boot_path = args.out_dir / "bootstrap_intervals.json"
    boot_path.write_text(json.dumps(all_intervals, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Phase 5: Independent end-to-end automated consistency verification
    checks = []
    # 1. Zero NaNs in all core numeric columns & zero missing seeds
    core_cols = [
        "MAE_R_A_s", "MAE_R_B_s", "Delta_R_s", "MAE_E_A_s", "MAE_E_B_s", "Delta_E_s",
        "I_all_s", "H_L_s", "H_I_s", "H_T_s", "H_edge_s", "share_edge_pct",
        "I_interior_s", "I_interior_std12_uni_s", "I_edge_s",
    ]
    nan_count = int(summary_df[core_cols].isna().sum().sum())
    require(nan_count == 0, f"Found {nan_count} NaNs in summary_metrics.csv core columns!")
    expected_rows = len(strata_masks) * len(ALL_MODELS) * (len(SEEDS) + 1)
    require(len(summary_df) == expected_rows, f"Expected {expected_rows} summary rows, got {len(summary_df)}")
    checks.append({"check": "zero_nans_and_complete_grid", "status": "PASS", "rows": len(summary_df), "nans": nan_count})

    # 2. Additive decomposition tolerance < 1e-9 s across EVERY row & EVERY bootstrap draw
    max_pt_res = float(summary_df["decomp_residual_s"].max())
    max_dr_res = max(d["max_indraw_decomp_residual_s"] for d in stratum_diags.values())
    require(max_pt_res < 1e-9 and max_dr_res < 1e-9, f"Decomposition residual exceeded 1e-9: pt={max_pt_res}, draw={max_dr_res}")
    checks.append({
        "check": "additive_decomposition_lt_1e-9",
        "status": "PASS",
        "max_point_residual_s": max_pt_res,
        "max_indraw_residual_s": max_dr_res,
    })

    # 3. Independent weighted-sum recomputation directly from raw window_predictions.parquet
    max_wsum_diff = 0.0
    for sname, mask in strata_masks:
        sub = df.loc[mask]
        w_chk = compute_event_equal_weights(sub["event_id"].to_numpy())
        pR_chk = sub["p_rel_ns_R"].to_numpy(np.int64)
        pE_chk = sub["p_rel_ns_E"].to_numpy(np.int64)
        for model_name, pfx_R, pfx_E, tmpl in ALL_MODELS:
            for arm in ("A", "B"):
                r_errs = []
                e_errs = []
                for seed in SEEDS:
                    suf = tmpl.format(arm=arm, seed=seed)
                    er = np.abs(sub[f"{pfx_R}_{suf}"].to_numpy(np.int64) * SAMPLE_NS - pR_chk) / SECOND
                    ee = np.abs(sub[f"{pfx_E}_{suf}"].to_numpy(np.int64) * SAMPLE_NS - pE_chk) / SECOND
                    r_errs.append(float(w_chk @ er))
                    e_errs.append(float(w_chk @ ee))
                    row_s = summary_df[(summary_df.stratum == sname) & (summary_df.model == model_name) & (summary_df.seed == str(seed))].iloc[0]
                    max_wsum_diff = max(
                        max_wsum_diff,
                        abs(row_s[f"MAE_R_{arm}_s"] - r_errs[-1]),
                        abs(row_s[f"MAE_E_{arm}_s"] - e_errs[-1]),
                    )
                row_p = summary_df[(summary_df.stratum == sname) & (summary_df.model == model_name) & (summary_df.seed == "pooled")].iloc[0]
                max_wsum_diff = max(
                    max_wsum_diff,
                    abs(row_p[f"MAE_R_{arm}_s"] - float(np.mean(r_errs))),
                    abs(row_p[f"MAE_E_{arm}_s"] - float(np.mean(e_errs))),
                )
    require(max_wsum_diff < 1e-12, f"Weighted sum mismatch vs raw predictions: {max_wsum_diff}")
    checks.append({
        "check": "weighted_sum_matches_window_predictions",
        "status": "PASS",
        "max_abs_diff_s": max_wsum_diff,
    })

    # 4. PhaseNet decoder sensitivity summary ([0,3000] minus [7,2993])
    decoder_deltas = {}
    for sname in ("all", "seen_stations", "unseen_stations"):
        decoder_deltas[sname] = {
            "PhaseNet_static": all_intervals["strata"][sname]["PhaseNet_static_full_minus_restricted"],
            "PhaseNet_dynamic": all_intervals["strata"][sname]["PhaseNet_dynamic_full_minus_restricted"],
        }
    checks.append({"check": "phasenet_full_vs_restricted_delta_recorded", "status": "PASS"})

    # 5. Grouped vs row-level bootstrap verification
    max_boot_probe = max(d["boot_grouped_vs_row_max_err_s"] for d in stratum_diags.values())
    checks.append({"check": "bootstrap_grouped_vs_row_exactness", "status": "PASS", "max_abs_diff_s": max_boot_probe})

    verif = {
        "schema": "crlbd-official-test-consistency-verification/1.0",
        "overall_status": "PASS",
        "checks": checks,
        "phasenet_decoder_sensitivity": decoder_deltas,
        "elapsed_s": round(time.time() - t0, 2),
    }
    verif_path = args.out_dir / "consistency_verification.json"
    verif_path.write_text(json.dumps(verif, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print clean summary table for all / seen_stations / unseen_stations (primary 5 models, pooled)
    print("\n================ OFFICIAL CRLBD v1.0.1 TEST LOCK-BOX SUMMARY ================", flush=True)
    for sname in ("all", "seen_stations", "unseen_stations"):
        sub = summary_df[(summary_df.stratum == sname) & (summary_df.is_primary) & (summary_df.seed == "pooled")]
        print(f"\n--- Stratum: {sname} (N={sub.iloc[0].records}, E={sub.iloc[0].events}, S={sub.iloc[0].stations}) ---", flush=True)
        cols = ["model", "Delta_R_s", "Delta_E_s", "I_all_s", "H_L_s", "H_I_s", "H_T_s", "share_edge_pct", "I_interior_s", "I_interior_std12_uni_s", "I_edge_s", "ranking_reversed"]
        print(sub[cols].to_string(index=False), flush=True)
    print(f"\n[stage3] ALL CHECKS PASSED in {verif['elapsed_s']}s!", flush=True)


if __name__ == "__main__":
    main()
