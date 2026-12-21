"""Unified statistical core library for ESIN supplementary experiments E9-E11.

Implements all Section 12.2 unified functions with exact integer-nanosecond residual
arithmetic, exact hierarchical event-equal weighting, exact EXP-115 PCG64 crossed
event-by-station multiplier bootstrap, and exact analytical ranking transition solvers.
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd


SEEDS = (20261106, 20261107, 20261108)
SECOND = 1_000_000_000
DRAWS = 10_000
ATOL = 1e-12
GRID_250 = np.r_[7 + 12 * np.arange(249), 2993]

TCN_PRIORITY = [("C", 40), ("CZ", 40), ("Z", 40)]
TCN_SUPPLEMENTARY = [("C", 20), ("CZ", 20), ("Z", 20)]
TCN_ALL = TCN_PRIORITY + TCN_SUPPLEMENTARY

SEGMENT_NAMES = ("leading", "interior", "trailing")
SEGMENT_BOUNDS_NS = (3 * SECOND, 27 * SECOND)
SUPPORT_MIN_S = 0.07
SUPPORT_MAX_S = 29.93
SEGMENT_SPANS_S = {
    "leading": 3.00 - SUPPORT_MIN_S,    # 2.93 s
    "interior": 27.00 - 3.00,           # 24.00 s
    "trailing": SUPPORT_MAX_S - 27.00,  # 2.93 s
}
TOTAL_SPAN_S = SUPPORT_MAX_S - SUPPORT_MIN_S  # 29.86 s

DOMAIN_SEEDS = {
    "CRLBD": 2026121701,
    "BR": 2026121702,
    "CEED": 2026121703,
    "PNSN": 2026121704,
}

E1_FIXED_CENTER_NS = 15 * SECOND          # 15.00 s (= Train_A_event median)
E1_TRAIN_B_EVENT_NS = 15_060_000_000      # 15.06 s


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_paths(mode: str = "auto") -> dict[str, Path]:
    """Resolve input file paths on hpc or local Windows workstation."""
    if mode == "auto":
        mode = "hpc" if Path("<HPC_HOME>").exists() else "local"

    if mode == "hpc":
        ev = Path("<HPC_PROJECTS_ROOT>/JEPA_esin_evidence_20261217/inputs")
        pn = Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_T3_20261217/src/results/metrics/phase01")
        ex = Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_E9_E11_20261220/inputs")
        return {
            "mode": Path("hpc"),
            "CRLBD_A": ev / "CRLBD_windows_A.parquet",
            "CRLBD_B": ev / "CRLBD_windows_B.parquet",
            "CEED": ev / "CEED_windows.parquet",
            "PNSN": ev / "PNSN_windows.parquet",
            "BR": ev / "fixed_predictions.parquet",
            "BR_dense": ev / "dense_predictions.parquet",
            "BR_pairs": Path("<HPC_HOME>/jepa_esin_frozen_20261217/archive/inputs/local_results/pairs_signed_ns.parquet"),
            "PhaseNet_CRLBD_A": pn / "per_window_PhaseNet_CRLBD_A.parquet",
            "PhaseNet_CRLBD_B": pn / "per_window_PhaseNet_CRLBD_B.parquet",
            "PhaseNet_BR": pn / "per_window_PhaseNet_BR.parquet",
            "PhaseNet_CEED": ex / "E7_phasenet_CEED_predictions.parquet",
            "PhaseNet_PNSN": ex / "E7_phasenet_PNSN_predictions.parquet",
            "PhaseNet_dynamic_CRLBD_A": ex / "e5_dynamic/per_window_PhaseNet_dynamic_CRLBD_A.parquet",
            "PhaseNet_dynamic_CRLBD_B": ex / "e5_dynamic/per_window_PhaseNet_dynamic_CRLBD_B.parquet",
            "PhaseNet_dynamic_CEED": ex / "e5_dynamic/per_window_PhaseNet_dynamic_CEED.parquet",
            "PhaseNet_dynamic_PNSN": ex / "e5_dynamic/per_window_PhaseNet_dynamic_PNSN.parquet",
            "PhaseNet_dynamic_BR": ex / "e5_dynamic/per_window_PhaseNet_dynamic_BR.parquet",
            "PhaseNet_dynamic_BR_dense": ex / "e5_dynamic/per_window_PhaseNet_dynamic_BR_dense.parquet",
            "ceed_component": ev / "ceed_component.csv",
            "ceed_station": ev / "ceed_station.csv",
            "voltage": ev / "voltage.csv",
            "draws_json": ev / "draws.json",
            "residual_hashes": ev / "residual_hashes.csv",
            "paired_ref": ex / "paired.csv",
            "by_seed_ref": ex / "by_seed.csv",
            "BR_records": ex / "BR_records.parquet",
            "BR_fixed_eligibility": ex / "BR_fixed_eligibility.parquet",
            "BR_waveform_diagnostics": ex / "WAVEFORM_PHYSICAL_DIAGNOSTICS.tsv.gz",
            "BR_robustness_ref": ex / "BR_robustness.csv",
        }

    root = Path("<ESIN_ROOT>/outputs")
    return {
        "mode": Path("local"),
        "CRLBD_A": root / "esin_data_20261214/detail/CRLBD_windows_A.parquet",
        "CRLBD_B": root / "esin_data_20261214/detail/CRLBD_windows_B.parquet",
        "CEED": root / "esin_data_20261214/detail/CEED_windows.parquet",
        "PNSN": root / "esin_data_20261214/detail/PNSN_windows.parquet",
        "BR": root / "esin_frozen_20261217/fixed_predictions.parquet",
        "BR_dense": root / "esin_frozen_20261217/dense_predictions.parquet",
        "BR_pairs": root / "esin_frozen_20261217/pairs_signed_ns.parquet",
        "PhaseNet_CRLBD_A": root / "esin_tier3_20261217/metrics/phase01/per_window_PhaseNet_CRLBD_A.parquet",
        "PhaseNet_CRLBD_B": root / "esin_tier3_20261217/metrics/phase01/per_window_PhaseNet_CRLBD_B.parquet",
        "PhaseNet_BR": root / "esin_tier3_20261217/metrics/phase01/per_window_PhaseNet_BR.parquet",
        "PhaseNet_CEED": root / "esin_v2_20261220/E7/E7_phasenet_CEED_predictions.parquet",
        "PhaseNet_PNSN": root / "esin_v2_20261220/E7/E7_phasenet_PNSN_predictions.parquet",
        "PhaseNet_dynamic_CRLBD_A": Path("<ESIN_ROOT>/work/esin_e9_e11_20261220/inputs/e5_dynamic/per_window_PhaseNet_dynamic_CRLBD_A.parquet"),
        "PhaseNet_dynamic_CRLBD_B": Path("<ESIN_ROOT>/work/esin_e9_e11_20261220/inputs/e5_dynamic/per_window_PhaseNet_dynamic_CRLBD_B.parquet"),
        "PhaseNet_dynamic_CEED": Path("<ESIN_ROOT>/work/esin_e9_e11_20261220/inputs/e5_dynamic/per_window_PhaseNet_dynamic_CEED.parquet"),
        "PhaseNet_dynamic_PNSN": Path("<ESIN_ROOT>/work/esin_e9_e11_20261220/inputs/e5_dynamic/per_window_PhaseNet_dynamic_PNSN.parquet"),
        "PhaseNet_dynamic_BR": Path("<ESIN_ROOT>/work/esin_e9_e11_20261220/inputs/e5_dynamic/per_window_PhaseNet_dynamic_BR.parquet"),
        "PhaseNet_dynamic_BR_dense": Path("<ESIN_ROOT>/work/esin_e9_e11_20261220/inputs/e5_dynamic/per_window_PhaseNet_dynamic_BR_dense.parquet"),
        "ceed_component": root / "esin_release_20261216/esin-windowing/metadata/ceed_component.csv",
        "ceed_station": root / "esin_release_20261216/esin-windowing/metadata/ceed_station.csv",
        "voltage": root / "esin_joint_20261217/protocol/replay_inputs/voltage.csv",
        "draws_json": root / "esin_joint_20261217/protocol/draws.json",
        "residual_hashes": root / "esin_joint_20261217/protocol/residual_hashes.csv",
        "paired_ref": root / "esin_evidence_20261217/results/paired.csv",
        "by_seed_ref": root / "esin_evidence_20261217/results/by_seed.csv",
        "BR_records": root / "esin_data_20261214/detail/BR_records.parquet",
        "BR_fixed_eligibility": root / "esin_data_20261214/detail/BR_fixed_eligibility.parquet",
        "BR_waveform_diagnostics": root / "autonomous_research/d03_ssl/exp110_unseen_network_transfer_20261212/WAVEFORM_PHYSICAL_DIAGNOSTICS.tsv",
        "BR_robustness_ref": root / "esin_frozen_20261217/BR_robustness.csv",
    }


def compute_event_equal_weights(
    df: pd.DataFrame,
    window_col: str = "window_id",
    event_col: str = "event_id",
    record_col: str = "record_id",
) -> np.ndarray:
    """Compute hierarchical event-equal window weights w_i = 1 / (E * R_e * W_{er})."""
    require(len(df) > 0, "Empty dataframe in compute_event_equal_weights")
    n_events = df[event_col].nunique()
    records_per_event = df.groupby(event_col, sort=False)[record_col].transform("nunique").to_numpy(dtype=np.float64)
    windows_per_record = df.groupby(record_col, sort=False)[window_col].transform("size").to_numpy(dtype=np.float64)
    w = 1.0 / (float(n_events) * records_per_event * windows_per_record)
    require(abs(float(w.sum()) - 1.0) < 1e-13, f"Weights do not sum to 1: {w.sum():.17g}")
    return w


def compute_pair_event_equal_weights(
    df: pd.DataFrame,
    event_col: str = "event_id",
) -> np.ndarray:
    """Compute pair-level event-equal weights w_p = 1 / (E_pair * P_e)."""
    require(len(df) > 0, "Empty dataframe in compute_pair_event_equal_weights")
    n_events = df[event_col].nunique()
    pairs_per_event = df.groupby(event_col, sort=False)[event_col].transform("size").to_numpy(dtype=np.float64)
    w = 1.0 / (float(n_events) * pairs_per_event)
    require(abs(float(w.sum()) - 1.0) < 1e-13, f"Pair weights do not sum to 1: {w.sum():.17g}")
    return w


def assign_segments(df: pd.DataFrame, panel: str) -> np.ndarray:
    """Return integer segment codes: 0=leading [0.07,3), 1=interior [3,27), 2=trailing [27,29.93]."""
    if panel == "BR_dense":
        axis = np.rint(df["target_offset_s"].to_numpy(dtype=np.float64) * SECOND).astype(np.int64)
    else:
        axis = df["p_rel_ns"].to_numpy(dtype=np.int64)
    return np.searchsorted(np.array(SEGMENT_BOUNDS_NS, dtype=np.int64), axis, side="right").astype(np.int8)


def load_panel_dataframe(panel: str, paths: dict[str, Path]) -> pd.DataFrame:
    """Load and validate a window-level panel parquet."""
    df = pd.read_parquet(paths[panel]).reset_index(drop=True)
    req_cols = ["window_id", "record_id", "station_id", "event_id", "core_start_ns", "reference_P_ns", "p_rel_ns"]
    require(df["window_id"].is_unique, f"{panel}: duplicate window_id")
    require(not df[req_cols].isna().any().any(), f"{panel}: NA in required metadata")
    np.testing.assert_array_equal(
        df["reference_P_ns"].to_numpy(np.int64) - df["core_start_ns"].to_numpy(np.int64),
        df["p_rel_ns"].to_numpy(np.int64),
    )
    require(bool(df["p_rel_ns"].between(70_000_000, 29_930_000_000).all()), f"{panel}: p_rel_ns outside [0.07, 29.93]")
    w_check = compute_event_equal_weights(df)
    if "weight" in df.columns:
        np.testing.assert_allclose(df["weight"].to_numpy(np.float64), w_check, atol=1e-14, rtol=0)
    else:
        df["weight"] = w_check
    return df


def model_label(variant: str, budget: int | None = None) -> str:
    if variant == "PhaseNet_static":
        return "PhaseNet_static"
    return f"{variant}{budget}"


def compute_paired_window_errors(
    df: pd.DataFrame,
    panel: str,
    paths: dict[str, Path],
    include_supplementary: bool = True,
    include_phasenet: bool = True,
) -> dict[str, dict[str, Any]]:
    """Compute exact int64-ns paired A/B absolute errors for all available models on a panel.

    Returns dict keyed by model name (e.g. 'C40', 'CZ40', 'Z40', 'PhaseNet_static',
    'C20', 'CZ20', 'Z20'), each containing:
      - tier: 'priority' or 'supplementary'
      - variant, budget
      - err_A_ns: (N, 3) int64
      - err_B_ns: (N, 3) int64
      - diff_ns:  (N, 3) int64  (err_B_ns - err_A_ns)
      - pooled_A_s: (N,) float64
      - pooled_B_s: (N,) float64
      - pooled_diff_s: (N,) float64
    """
    p_rel = df["p_rel_ns"].to_numpy(dtype=np.int64)
    n = len(df)
    out: dict[str, dict[str, Any]] = {}

    tcn_list = TCN_ALL if include_supplementary else TCN_PRIORITY
    for variant, budget in tcn_list:
        err_A = np.empty((n, 3), dtype=np.int64)
        err_B = np.empty((n, 3), dtype=np.int64)
        for s_idx, seed in enumerate(SEEDS):
            col_a = f"A_{variant}_b{budget}_s{seed}"
            col_b = f"B_{variant}_b{budget}_s{seed}"
            require(col_a in df.columns and col_b in df.columns, f"{panel}: missing {col_a} or {col_b}")
            pa = df[col_a].to_numpy(dtype=np.int64)
            pb = df[col_b].to_numpy(dtype=np.int64)
            require(bool(np.isin(pa, GRID_250).all()), f"{panel}: {col_a} outside 250-point grid")
            require(bool(np.isin(pb, GRID_250).all()), f"{panel}: {col_b} outside 250-point grid")
            err_A[:, s_idx] = np.abs(pa * 10_000_000 - p_rel)
            err_B[:, s_idx] = np.abs(pb * 10_000_000 - p_rel)
        diff = err_B - err_A
        name = model_label(variant, budget)
        out[name] = {
            "model": name,
            "tier": "priority" if budget == 40 else "supplementary",
            "variant": variant,
            "budget": budget,
            "err_A_ns": err_A,
            "err_B_ns": err_B,
            "diff_ns": diff,
            "pooled_A_s": err_A.mean(axis=1) / SECOND,
            "pooled_B_s": err_B.mean(axis=1) / SECOND,
            "pooled_diff_s": diff.mean(axis=1) / SECOND,
        }

    for pn_name, pn_prefix in [("PhaseNet_static", "PhaseNet"), ("PhaseNet_dynamic", "PhaseNet_dynamic")]:
        pn_key = f"{pn_prefix}_{panel}"
        if include_phasenet and pn_key in paths and paths[pn_key].exists():
            pn_df = pd.read_parquet(paths[pn_key]).reset_index(drop=True)
            require(len(pn_df) == n, f"{panel} ({pn_name}): PhaseNet row count mismatch")
            if not np.array_equal(pn_df["window_id"].to_numpy(), df["window_id"].to_numpy()):
                pn_df = pn_df.set_index("window_id").loc[df["window_id"]].reset_index()
            np.testing.assert_array_equal(pn_df["window_id"].to_numpy(), df["window_id"].to_numpy())
            np.testing.assert_array_equal(pn_df["p_rel_ns"].to_numpy(np.int64), p_rel)
            err_A = np.empty((n, 3), dtype=np.int64)
            err_B = np.empty((n, 3), dtype=np.int64)
            for s_idx, seed in enumerate(SEEDS):
                if f"A_{seed}_pick_sample" in pn_df.columns:
                    pa = pn_df[f"A_{seed}_pick_sample"].to_numpy(dtype=np.int64)
                    pb = pn_df[f"B_{seed}_pick_sample"].to_numpy(dtype=np.int64)
                    ref_a = pn_df[f"A_{seed}_abs_error_s"].to_numpy(np.float64)
                    ref_b = pn_df[f"B_{seed}_abs_error_s"].to_numpy(np.float64)
                else:
                    pa = pn_df[f"A_{seed}_pred_sample_7_2993"].to_numpy(dtype=np.int64)
                    pb = pn_df[f"B_{seed}_pred_sample_7_2993"].to_numpy(dtype=np.int64)
                    ref_a = pn_df[f"A_{seed}_abs_err_7_2993_s"].to_numpy(np.float64)
                    ref_b = pn_df[f"B_{seed}_abs_err_7_2993_s"].to_numpy(np.float64)
                ea = np.abs(pa * 10_000_000 - p_rel)
                eb = np.abs(pb * 10_000_000 - p_rel)
                np.testing.assert_allclose(ea / SECOND, ref_a, atol=1e-12, rtol=0)
                np.testing.assert_allclose(eb / SECOND, ref_b, atol=1e-12, rtol=0)
                err_A[:, s_idx] = ea
                err_B[:, s_idx] = eb
            diff = err_B - err_A
            out[pn_name] = {
                "model": pn_name,
                "tier": "priority",
                "variant": pn_name,
                "budget": 40,
                "err_A_ns": err_A,
                "err_B_ns": err_B,
                "diff_ns": diff,
                "pooled_A_s": err_A.mean(axis=1) / SECOND,
                "pooled_B_s": err_B.mean(axis=1) / SECOND,
                "pooled_diff_s": diff.mean(axis=1) / SECOND,
            }

    return out


def compute_weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Exact weighted quantile matching EXP-114/115 (first sorted value with cum_w >= q)."""
    vals = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    require(len(vals) == len(w) and len(vals) > 0, "Invalid quantile input")
    mask = w > 0
    vals = vals[mask]
    w = w[mask]
    w = w / w.sum()
    order = np.argsort(vals, kind="mergesort")
    vals_s = vals[order]
    w_s = w[order]
    cum = np.cumsum(w_s)
    idx = int(np.searchsorted(cum, q, side="left"))
    if idx >= len(vals_s):
        idx = len(vals_s) - 1
    # Check boundary tie within 1e-10 using exact Fraction accumulation when near threshold
    if abs(cum[idx] - q) < 1e-10 and idx + 1 < len(vals_s):
        qf = Fraction(str(q))
        acc = Fraction(0)
        total = sum(Fraction(float(x)) for x in w_s)
        for j, x in enumerate(w_s):
            acc += Fraction(float(x))
            if acc >= qf * total:
                idx = j
                break
    return float(vals_s[idx])


def compute_weighted_metrics(
    err_A_ns: np.ndarray,
    err_B_ns: np.ndarray,
    weights: np.ndarray,
    include_quantiles: bool = True,
) -> dict[str, Any]:
    """Compute full suite of weighted metrics (pooled 3-seed + per-seed) for paired A/B errors."""
    w = np.asarray(weights, dtype=np.float64)
    require(abs(float(w.sum()) - 1.0) < 1e-12, f"Metric weights must sum to 1: {w.sum():.17g}")
    n, n_seeds = err_A_ns.shape
    require(n_seeds == 3 and err_B_ns.shape == (n, 3), "Expected (N, 3) error arrays")

    ea_s = err_A_ns.astype(np.float64) / SECOND
    eb_s = err_B_ns.astype(np.float64) / SECOND

    mae_a_seeds = w @ ea_s
    mae_b_seeds = w @ eb_s
    hit500_a_seeds = w @ (err_A_ns <= SECOND // 2).astype(np.float64)
    hit500_b_seeds = w @ (err_B_ns <= SECOND // 2).astype(np.float64)
    hit1000_a_seeds = w @ (err_A_ns <= SECOND).astype(np.float64)
    hit1000_b_seeds = w @ (err_B_ns <= SECOND).astype(np.float64)
    gross1_a_seeds = w @ (err_A_ns > SECOND).astype(np.float64)
    gross1_b_seeds = w @ (err_B_ns > SECOND).astype(np.float64)
    gross2_a_seeds = w @ (err_A_ns > 2 * SECOND).astype(np.float64)
    gross2_b_seeds = w @ (err_B_ns > 2 * SECOND).astype(np.float64)

    res: dict[str, Any] = {
        "MAE_A_s": float(mae_a_seeds.mean()),
        "MAE_B_s": float(mae_b_seeds.mean()),
        "Delta_MAE_s": float((mae_b_seeds - mae_a_seeds).mean()),
        "hit_500ms_A": float(hit500_a_seeds.mean()),
        "hit_500ms_B": float(hit500_b_seeds.mean()),
        "Delta_hit_500ms": float((hit500_b_seeds - hit500_a_seeds).mean()),
        "hit_1000ms_A": float(hit1000_a_seeds.mean()),
        "hit_1000ms_B": float(hit1000_b_seeds.mean()),
        "Delta_hit_1000ms": float((hit1000_b_seeds - hit1000_a_seeds).mean()),
        "gross_gt1_A": float(gross1_a_seeds.mean()),
        "gross_gt1_B": float(gross1_b_seeds.mean()),
        "Delta_gross_gt1": float((gross1_b_seeds - gross1_a_seeds).mean()),
        "gross_gt2_A": float(gross2_a_seeds.mean()),
        "gross_gt2_B": float(gross2_b_seeds.mean()),
        "Delta_gross_gt2": float((gross2_b_seeds - gross2_a_seeds).mean()),
        "per_seed": [],
    }

    if include_quantiles:
        w3 = np.repeat(w / 3.0, 3)
        med_a = compute_weighted_quantile(ea_s.ravel(), w3, 0.50)
        med_b = compute_weighted_quantile(eb_s.ravel(), w3, 0.50)
        q95_a = compute_weighted_quantile(ea_s.ravel(), w3, 0.95)
        q95_b = compute_weighted_quantile(eb_s.ravel(), w3, 0.95)
        res.update({
            "MedAE_A_s": med_a,
            "MedAE_B_s": med_b,
            "Delta_MedAE_s": med_b - med_a,
            "Q95_A_s": q95_a,
            "Q95_B_s": q95_b,
            "Delta_Q95_s": q95_b - q95_a,
        })

    for s_idx, seed in enumerate(SEEDS):
        s_dict = {
            "seed": seed,
            "MAE_A_s": float(mae_a_seeds[s_idx]),
            "MAE_B_s": float(mae_b_seeds[s_idx]),
            "Delta_MAE_s": float(mae_b_seeds[s_idx] - mae_a_seeds[s_idx]),
            "hit_500ms_A": float(hit500_a_seeds[s_idx]),
            "hit_500ms_B": float(hit500_b_seeds[s_idx]),
            "Delta_hit_500ms": float(hit500_b_seeds[s_idx] - hit500_a_seeds[s_idx]),
            "gross_gt1_A": float(gross1_a_seeds[s_idx]),
            "gross_gt1_B": float(gross1_b_seeds[s_idx]),
            "Delta_gross_gt1": float(gross1_b_seeds[s_idx] - gross1_a_seeds[s_idx]),
            "gross_gt2_A": float(gross2_a_seeds[s_idx]),
            "gross_gt2_B": float(gross2_b_seeds[s_idx]),
            "Delta_gross_gt2": float(gross2_b_seeds[s_idx] - gross2_a_seeds[s_idx]),
        }
        if include_quantiles:
            ma = compute_weighted_quantile(ea_s[:, s_idx], w, 0.50)
            mb = compute_weighted_quantile(eb_s[:, s_idx], w, 0.50)
            qa = compute_weighted_quantile(ea_s[:, s_idx], w, 0.95)
            qb = compute_weighted_quantile(eb_s[:, s_idx], w, 0.95)
            s_dict.update({
                "MedAE_A_s": ma, "MedAE_B_s": mb, "Delta_MedAE_s": mb - ma,
                "Q95_A_s": qa, "Q95_B_s": qb, "Delta_Q95_s": qb - qa,
            })
        res["per_seed"].append(s_dict)

    return res


def compute_segment_weighted_means(
    pooled_A_s: np.ndarray,
    pooled_B_s: np.ndarray,
    weights: np.ndarray,
    seg_labels: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute W_g, K_g, mae_A_g, mae_B_g, mu_g = K_g / W_g preserving original within-segment weights."""
    w = np.asarray(weights, dtype=np.float64)
    require(abs(float(w.sum()) - 1.0) < 1e-12, f"Weights must sum to 1: {w.sum():.17g}")
    d = pooled_B_s - pooled_A_s
    total_delta = float(w @ d)
    out: dict[str, dict[str, float]] = {}
    sum_w = 0.0
    sum_k = 0.0
    for code, name in enumerate(SEGMENT_NAMES):
        mask = seg_labels == code
        n_win = int(mask.sum())
        W_g = float(w[mask].sum()) if n_win else 0.0
        K_A = float(w[mask] @ pooled_A_s[mask]) if n_win else 0.0
        K_B = float(w[mask] @ pooled_B_s[mask]) if n_win else 0.0
        K_g = float(w[mask] @ d[mask]) if n_win else 0.0
        if W_g > 0.0:
            mae_A_g = K_A / W_g
            mae_B_g = K_B / W_g
            mu_g = K_g / W_g
            require(abs((mae_B_g - mae_A_g) - mu_g) < 1e-12, f"mu_g mismatch in {name}")
        else:
            mae_A_g = float("nan")
            mae_B_g = float("nan")
            mu_g = float("nan")
        out[name] = {
            "windows": n_win,
            "W_g": W_g,
            "K_A_s": K_A,
            "K_B_s": K_B,
            "K_g_s": K_g,
            "mae_A_g_s": mae_A_g,
            "mae_B_g_s": mae_B_g,
            "mu_g_s": mu_g,
        }
        sum_w += W_g
        sum_k += K_g
    require(abs(sum_w - 1.0) < 1e-12, f"W_L+W_I+W_T != 1: {sum_w:.17g}")
    require(abs(sum_k - total_delta) < 1e-12, f"K_L+K_I+K_T != Delta: {sum_k} vs {total_delta}")
    out["_total"] = {
        "W_sum": sum_w,
        "K_sum_s": sum_k,
        "Delta_s": total_delta,
        "MAE_A_s": float(w @ pooled_A_s),
        "MAE_B_s": float(w @ pooled_B_s),
    }
    return out


def compute_segment_contributions(
    df: pd.DataFrame,
    err_A_ns: np.ndarray,
    err_B_ns: np.ndarray,
    weights: np.ndarray,
    seg_labels: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute BOTH full-sample additive contributions (W_g, K_g, mu_g) AND
    conditional segment metrics (recomputed hierarchical weights w_i^(g))."""
    pooled_A = err_A_ns.mean(axis=1) / SECOND
    pooled_B = err_B_ns.mean(axis=1) / SECOND
    base = compute_segment_weighted_means(pooled_A, pooled_B, weights, seg_labels)
    for code, name in enumerate(SEGMENT_NAMES):
        mask = seg_labels == code
        if int(mask.sum()) > 0:
            sub_df = df.iloc[np.flatnonzero(mask)]
            w_cond = compute_event_equal_weights(sub_df)
            cond_a = float(w_cond @ pooled_A[mask])
            cond_b = float(w_cond @ pooled_B[mask])
            base[name].update({
                "events": int(sub_df["event_id"].nunique()),
                "stations": int(sub_df["station_id"].nunique()),
                "records": int(sub_df["record_id"].nunique()),
                "cond_MAE_A_s": cond_a,
                "cond_MAE_B_s": cond_b,
                "cond_Delta_s": cond_b - cond_a,
                "mu_minus_cond_Delta_s": base[name]["mu_g_s"] - (cond_b - cond_a),
            })
        else:
            base[name].update({
                "events": 0, "stations": 0, "records": 0,
                "cond_MAE_A_s": float("nan"), "cond_MAE_B_s": float("nan"),
                "cond_Delta_s": float("nan"), "mu_minus_cond_Delta_s": float("nan"),
            })
    return base


def reweight_by_target_position_distribution(
    weights: np.ndarray,
    group_labels: np.ndarray,
    target_q: dict[int, float],
) -> tuple[np.ndarray, dict[str, float]]:
    """Reweight windows by w'_i = w_i * q_g / W_g without extrapolating unsupported groups."""
    w = np.asarray(weights, dtype=np.float64)
    g = np.asarray(group_labels)
    q_sum = sum(float(v) for v in target_q.values())
    require(abs(q_sum - 1.0) < 1e-12, f"Target distribution must sum to 1: {q_sum:.17g}")
    require(all(float(v) >= -1e-15 for v in target_q.values()), "Negative target weight")

    w_new = np.zeros_like(w, dtype=np.float64)
    mults = np.zeros_like(w, dtype=np.float64)
    for grp, q_val in target_q.items():
        q_val = float(q_val)
        mask = g == grp
        W_g = float(w[mask].sum()) if np.any(mask) else 0.0
        if q_val > 0.0:
            require(W_g > 0.0, f"Cannot extrapolate into unsupported group {grp} with q={q_val}")
            factor = q_val / W_g
            w_new[mask] = w[mask] * factor
            mults[mask] = factor
        else:
            w_new[mask] = 0.0
            mults[mask] = 0.0

    require(abs(float(w_new.sum()) - 1.0) < 1e-12, f"Reweighted sum != 1: {w_new.sum():.17g}")
    pos = w_new > 0
    w_pos = w_new[pos]
    m_pos = mults[pos]
    hhi = float(np.sum(w_pos ** 2))
    ess = 1.0 / hhi if hhi > 0 else 0.0
    w_sorted = np.sort(w_pos)[::-1]
    n_pos = len(w_pos)
    top1_k = max(1, int(np.ceil(0.01 * n_pos)))
    top5_k = max(1, int(np.ceil(0.05 * n_pos)))
    diag = {
        "n_supported": int(n_pos),
        "weight_sum": float(w_new.sum()),
        "max_multiplier": float(m_pos.max()) if n_pos else 0.0,
        "min_positive_multiplier": float(m_pos.min()) if n_pos else 0.0,
        "ess": float(ess),
        "ess_ratio": float(ess / n_pos) if n_pos else 0.0,
        "herfindahl": hhi,
        "max_weight": float(w_sorted[0]) if n_pos else 0.0,
        "top1pct_mass": float(w_sorted[:top1_k].sum()) if n_pos else 0.0,
        "top5pct_mass": float(w_sorted[:top5_k].sum()) if n_pos else 0.0,
    }
    return w_new, diag


def compute_ranking_transition(
    mu_L: float,
    mu_I: float,
    mu_T: float,
    W_L: float,
    W_I: float,
    W_T: float,
    r_L: float | None = None,
    r_I: float | None = None,
    tol: float = 1e-12,
) -> dict[str, Any]:
    """Unified analytical 1D trailing-weight and 2D ternary ranking-transition solver.

    Used by BOTH E9 and E11 to guarantee 100% consistent statistical definitions.
    """
    if any(not np.isfinite(x) for x in (mu_L, mu_I, mu_T)) or (W_L + W_I) <= 0.0 or W_T <= 0.0:
        return {
            "status_1d": "inestimable_missing_segment",
            "has_valid_transition_1d": False,
            "p_star": float("nan"),
            "delta_at_p_star_s": float("nan"),
            "mu_non_tail_s": float("nan"),
            "r_L": float("nan"),
            "r_I": float("nan"),
            "direction_1d": "inestimable",
            "margin_p_star_minus_WT": float("nan"),
            "has_ternary_boundary": False,
            "ternary_status": "inestimable_missing_segment",
            "ternary_boundary_endpoints": "",
            "min_L1_dist_to_boundary": float("nan"),
            "min_L2_dist_to_boundary": float("nan"),
        }

    if r_L is None or r_I is None:
        non_tail_w = W_L + W_I
        r_L = W_L / non_tail_w
        r_I = W_I / non_tail_w

    mu_non_tail = r_L * mu_L + r_I * mu_I
    denom = mu_non_tail - mu_T

    # 1D transition analysis
    if abs(mu_non_tail) <= tol and abs(mu_T) <= tol:
        status_1d = "all_zero_equal"
        has_trans_1d = False
        p_star = float("nan")
        delta_check = 0.0
        direction_1d = "equal_everywhere"
    elif abs(denom) <= tol:
        status_1d = "no_transition_constant_sign"
        has_trans_1d = False
        p_star = float("nan")
        delta_check = float("nan")
        direction_1d = "A_favored_everywhere" if mu_non_tail > 0 else "B_favored_everywhere"
    else:
        raw_p = mu_non_tail / denom
        # Check strict sign change across [0, 1] or exact endpoint zero
        if -tol <= raw_p <= 1.0 + tol and (mu_non_tail * mu_T <= tol):
            p_star = float(np.clip(raw_p, 0.0, 1.0))
            delta_check = float((1.0 - p_star) * mu_non_tail + p_star * mu_T)
            require(abs(delta_check) < 1e-10, f"p* residual check failed: {delta_check}")
            if tol < p_star < 1.0 - tol:
                status_1d = "valid_interior_transition"
            else:
                status_1d = "boundary_transition"
            has_trans_1d = True
            direction_1d = "A_to_B_as_p_increases" if (mu_non_tail > 0 and mu_T < 0) else "B_to_A_as_p_increases"
        else:
            status_1d = "no_transition_same_sign"
            has_trans_1d = False
            p_star = float("nan")
            delta_check = float("nan")
            direction_1d = "A_favored_everywhere" if (mu_non_tail > 0 and mu_T > 0) else "B_favored_everywhere"

    # 2D analytical ternary boundary: q_L * mu_L + q_I * mu_I + q_T * mu_T = 0 on simplex
    mus = [mu_L, mu_I, mu_T]
    names = ["L", "I", "T"]
    verts = np.eye(3, dtype=np.float64)
    pts: list[np.ndarray] = []
    # Check vertices
    for i in range(3):
        if abs(mus[i]) <= tol:
            pts.append(verts[i].copy())
    # Check edges (i, j)
    for i in range(3):
        for j in range(i + 1, 3):
            if mus[i] * mus[j] < -tol * tol:
                t = mus[i] / (mus[i] - mus[j])  # weight on j
                pt = (1.0 - t) * verts[i] + t * verts[j]
                pts.append(pt)
    # Deduplicate endpoints
    uniq_pts: list[np.ndarray] = []
    for pt in pts:
        if not any(np.linalg.norm(pt - u) < 1e-9 for u in uniq_pts):
            uniq_pts.append(pt)

    w_emp = np.array([W_L, W_I, W_T], dtype=np.float64)
    if all(abs(m) <= tol for m in mus):
        has_tern = False
        tern_status = "all_zero_equal"
        end_str = "all_simplex"
        min_l1, min_l2 = 0.0, 0.0
    elif len(uniq_pts) >= 2:
        has_tern = True
        tern_status = "interior_boundary_exists"
        p0, p1 = uniq_pts[0], uniq_pts[1]
        end_str = "; ".join(
            f"({p[0]:.6f}, {p[1]:.6f}, {p[2]:.6f})" for p in uniq_pts
        )
        # Minimum L2 and L1 distance from w_emp to segment [p0, p1]
        seg = p1 - p0
        seg_len2 = float(np.dot(seg, seg))
        if seg_len2 > 0:
            alpha_l2 = float(np.clip(np.dot(w_emp - p0, seg) / seg_len2, 0.0, 1.0))
            closest_l2 = p0 + alpha_l2 * seg
            min_l2 = float(np.linalg.norm(w_emp - closest_l2))
            # Exact minimum L1 on a line segment occurs at endpoints or where any coordinate matches w_emp
            cand_alphas = [0.0, 1.0]
            for k in range(3):
                if abs(seg[k]) > 1e-15:
                    a = (w_emp[k] - p0[k]) / seg[k]
                    if 0.0 <= a <= 1.0:
                        cand_alphas.append(float(a))
            min_l1 = min(float(np.sum(np.abs(w_emp - (p0 + a * seg)))) for a in cand_alphas)
        else:
            min_l2 = float(np.linalg.norm(w_emp - p0))
            min_l1 = float(np.sum(np.abs(w_emp - p0)))
    elif len(uniq_pts) == 1:
        has_tern = True
        tern_status = "single_vertex_zero"
        p0 = uniq_pts[0]
        end_str = f"({p0[0]:.6f}, {p0[1]:.6f}, {p0[2]:.6f})"
        min_l2 = float(np.linalg.norm(w_emp - p0))
        min_l1 = float(np.sum(np.abs(w_emp - p0)))
    else:
        has_tern = False
        tern_status = "no_boundary_all_A_favored" if mu_I > 0 else "no_boundary_all_B_favored"
        end_str = ""
        min_l1, min_l2 = float("nan"), float("nan")

    return {
        "status_1d": status_1d,
        "has_valid_transition_1d": has_trans_1d,
        "p_star": p_star,
        "delta_at_p_star_s": delta_check,
        "mu_non_tail_s": float(mu_non_tail),
        "r_L": float(r_L),
        "r_I": float(r_I),
        "direction_1d": direction_1d,
        "margin_p_star_minus_WT": float(p_star - W_T) if np.isfinite(p_star) else float("nan"),
        "has_ternary_boundary": has_tern,
        "ternary_status": tern_status,
        "ternary_boundary_endpoints": end_str,
        "min_L1_dist_to_boundary": min_l1,
        "min_L2_dist_to_boundary": min_l2,
    }


def load_resampling_matrices(
    domain: str,
    base_df: pd.DataFrame,
    paths: dict[str, Path],
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[pd.Series, pd.Series]]:
    """Regenerate exact EXP-115 PCG64 Poisson(1) crossed event x station multiplier matrices."""
    manifests = json.loads(paths["draws_json"].read_bytes()) if paths["draws_json"].exists() else None
    manifest = manifests[domain] if manifests is not None else None
    seed = manifest["seed"] if manifest is not None else DOMAIN_SEEDS[domain]
    gen = np.random.Generator(np.random.PCG64(seed))
    arrays: list[np.ndarray] = []
    lookups: list[pd.Series] = []
    combined = hashlib.sha256()

    for role, fname in [("event", "component"), ("station", "station")]:
        key = role + "_id"
        if domain == "CEED":
            lookup = pd.read_csv(paths[f"ceed_{fname}"], index_col=key)["draw_id"]
        else:
            ids = set(base_df[key])
            if domain == "PNSN" and paths["voltage"].exists():
                ids.update(pd.read_csv(paths["voltage"], usecols=[key])[key])
            lookup = pd.Series(np.arange(len(ids), dtype=np.int64), index=sorted(ids))
        width = int(lookup.max()) + 1 if domain == "CEED" else len(lookup)
        if manifest is not None:
            info = manifest[role]
            id_hash = hashlib.sha256("".join(str(v) + "\n" for v in lookup.index).encode()).hexdigest()
            require(lookup.index.is_unique and id_hash == info["ids_sha256"], f"{domain} {key} index digest mismatch")
            require(tuple(info["shape"]) == (DRAWS, width), f"{domain} {key} shape mismatch")
        mat = np.empty((DRAWS, width), dtype=np.uint8)
        for offset in range(0, DRAWS, 250):
            block = gen.poisson(1, size=(250, width)).astype("<i8", copy=False)
            require(int(block.max()) < 256, "Poisson multiplier overflow")
            combined.update(block)
            mat[offset : offset + 250] = block
        arrays.append(mat)
        lookups.append(lookup)

    if manifest is not None:
        require(combined.hexdigest() == manifest["sha256"], f"{domain}: multiplier SHA-256 mismatch")

    return (arrays[0], arrays[1]), (lookups[0], lookups[1])


def crossed_event_station_bootstrap(
    events: np.ndarray,
    stations: np.ndarray,
    matrices: tuple[np.ndarray, np.ndarray],
    weights: np.ndarray,
    values: np.ndarray,
    workers: int = 16,
    block_size: int = 64,
) -> np.ndarray:
    """Vectorized crossed event-by-station multiplier bootstrap for weighted means.

    values: shape (N, M) float64. Returns (DRAWS, M) float64; NaN where resample weight == 0.
    """
    ev_mat, st_mat = matrices
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    w = np.asarray(weights, dtype=np.float64)
    coeffs = np.column_stack((w, w[:, None] * v))

    def _run_block(start: int) -> np.ndarray:
        stop = min(start + block_size, DRAWS)
        freq = ev_mat[start:stop, events].astype(np.float64) * st_mat[start:stop, stations]
        totals = freq @ coeffs
        denom = totals[:, :1]
        return np.divide(
            totals[:, 1:],
            denom,
            out=np.full((stop - start, v.shape[1]), np.nan, dtype=np.float64),
            where=denom > 0.0,
        )

    starts = list(range(0, DRAWS, block_size))
    if workers <= 1:
        chunks = [_run_block(s) for s in starts]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            chunks = list(ex.map(_run_block, starts))
    return np.concatenate(chunks, axis=0)


def event_only_bootstrap(
    events: np.ndarray,
    ev_mat: np.ndarray,
    weights: np.ndarray,
    values: np.ndarray,
    workers: int = 8,
    block_size: int = 128,
) -> np.ndarray:
    """Within-station event-level multiplier bootstrap (for single-station descriptive intervals)."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    w = np.asarray(weights, dtype=np.float64)
    coeffs = np.column_stack((w, w[:, None] * v))

    def _run_block(start: int) -> np.ndarray:
        stop = min(start + block_size, DRAWS)
        freq = ev_mat[start:stop, events].astype(np.float64)
        totals = freq @ coeffs
        denom = totals[:, :1]
        return np.divide(
            totals[:, 1:],
            denom,
            out=np.full((stop - start, v.shape[1]), np.nan, dtype=np.float64),
            where=denom > 0.0,
        )

    starts = list(range(0, DRAWS, block_size))
    if workers <= 1:
        chunks = [_run_block(s) for s in starts]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            chunks = list(ex.map(_run_block, starts))
    return np.concatenate(chunks, axis=0)


def summarize_bootstrap_draws(samples: np.ndarray) -> dict[str, float]:
    """Summarize 1D bootstrap draw vector into descriptive 95% interval and sign proportions."""
    valid = samples[np.isfinite(samples)]
    n_valid = int(len(valid))
    if n_valid == 0:
        return {
            "valid_draws": 0,
            "inestimable_draws": int(len(samples)),
            "boot_mean": float("nan"),
            "boot_sd": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "prop_lt_0": float("nan"),
            "prop_gt_0": float("nan"),
        }
    lo, hi = np.quantile(valid, [0.025, 0.975], method="linear")
    return {
        "valid_draws": n_valid,
        "inestimable_draws": int(len(samples) - n_valid),
        "boot_mean": float(valid.mean()),
        "boot_sd": float(valid.std(ddof=1)) if n_valid > 1 else 0.0,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "prop_lt_0": float(np.mean(valid < 0.0)),
        "prop_gt_0": float(np.mean(valid > 0.0)),
    }


def compute_e1_baseline_errors(df: pd.DataFrame, weights: np.ndarray) -> dict[str, dict[str, float]]:
    """Compute E1 no-waveform constant-position baseline metrics on any panel or subset."""
    p_rel = df["p_rel_ns"].to_numpy(dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    require(abs(float(w.sum()) - 1.0) < 1e-12, "E1 weights must sum to 1")
    oracle_s = compute_weighted_quantile(p_rel / SECOND, w, 0.50)
    oracle_ns = int(np.rint(oracle_s * SECOND))
    out: dict[str, dict[str, float]] = {}
    for name, c_ns in [
        ("E1_fixed_center_15s", E1_FIXED_CENTER_NS),
        ("E1_train_B_event_15p06s", E1_TRAIN_B_EVENT_NS),
        ("E1_oracle_constant", oracle_ns),
    ]:
        abs_ns = np.abs(c_ns - p_rel)
        abs_s = abs_ns.astype(np.float64) / SECOND
        out[name] = {
            "const_s": float(c_ns) / SECOND,
            "MAE_s": float(w @ abs_s),
            "MedAE_s": compute_weighted_quantile(abs_s, w, 0.50),
            "Q95_s": compute_weighted_quantile(abs_s, w, 0.95),
            "hit_500ms": float(w @ (abs_ns <= SECOND // 2).astype(np.float64)),
            "gross_gt1": float(w @ (abs_ns > SECOND).astype(np.float64)),
            "gross_gt2": float(w @ (abs_ns > 2 * SECOND).astype(np.float64)),
        }
    return out


def matched_record_rule_contrast(
    df_R: pd.DataFrame,
    df_E: pd.DataFrame,
    err_R: dict[str, Any],
    err_E: dict[str, Any],
) -> dict[str, Any]:
    """Compute E10 Layers 1-4 matched-record evaluation-rule contrasts for one model.

    Verifies exact 1-to-1 pairing of record_id, event_id, station_id, reference_P_ns.
    """
    for col in ("record_id", "event_id", "station_id", "reference_P_ns"):
        np.testing.assert_array_equal(df_R[col].to_numpy(), df_E[col].to_numpy())
    w_all = compute_event_equal_weights(df_R)
    np.testing.assert_allclose(w_all, compute_event_equal_weights(df_E), atol=1e-14, rtol=0)

    seg_E = assign_segments(df_E, "CRLBD_B")
    seg_R = assign_segments(df_R, "CRLBD_A")
    require(bool(np.all(seg_R == 1)), "R-all must be 100% interior [3, 27) s")

    d_R = err_R["pooled_diff_s"]
    d_E = err_E["pooled_diff_s"]
    h_r = d_E - d_R

    # Layer 4: Exact additive decomposition on full 7,979 records
    I_all = float(w_all @ h_r)
    H_L = float(w_all[seg_E == 0] @ h_r[seg_E == 0])
    H_I = float(w_all[seg_E == 1] @ h_r[seg_E == 1])
    H_T = float(w_all[seg_E == 2] @ h_r[seg_E == 2])
    require(abs((H_L + H_I + H_T) - I_all) < 1e-12, "E10 additive decomposition failed")

    # Layer 1 & Layer 2 subsets (recomputed event-equal weights on shared record sets)
    subsets = {
        "all": np.ones(len(df_R), dtype=bool),
        "interior": seg_E == 1,
        "edge": seg_E != 1,
        "leading": seg_E == 0,
        "trailing": seg_E == 2,
    }
    subset_stats: dict[str, dict[str, float]] = {}
    for sname, mask in subsets.items():
        idx = np.flatnonzero(mask)
        w_sub = compute_event_equal_weights(df_R.iloc[idx])
        delta_R = float(w_sub @ d_R[idx])
        delta_E = float(w_sub @ d_E[idx])
        subset_stats[sname] = {
            "records": int(len(idx)),
            "events": int(df_R.iloc[idx]["event_id"].nunique()),
            "stations": int(df_R.iloc[idx]["station_id"].nunique()),
            "MAE_A_R_s": float(w_sub @ err_R["pooled_A_s"][idx]),
            "MAE_B_R_s": float(w_sub @ err_R["pooled_B_s"][idx]),
            "Delta_R_s": delta_R,
            "MAE_A_E_s": float(w_sub @ err_E["pooled_A_s"][idx]),
            "MAE_B_E_s": float(w_sub @ err_E["pooled_B_s"][idx]),
            "Delta_E_s": delta_E,
            "I_rule_s": delta_E - delta_R,
        }

    # Layer 3: 12 2-s interior bins [3,5)..[25,27) on matched interior records
    int_idx = np.flatnonzero(seg_E == 1)
    w_int = compute_event_equal_weights(df_R.iloc[int_idx])
    edges_ns = np.arange(3, 29, 2, dtype=np.int64) * SECOND
    bins_R = np.searchsorted(edges_ns[1:-1], df_R["p_rel_ns"].to_numpy(np.int64)[int_idx], side="right")
    bins_E = np.searchsorted(edges_ns[1:-1], df_E["p_rel_ns"].to_numpy(np.int64)[int_idx], side="right")
    W_R_bin = np.array([w_int[bins_R == k].sum() for k in range(12)], dtype=np.float64)
    W_E_bin = np.array([w_int[bins_E == k].sum() for k in range(12)], dtype=np.float64)
    supported = (W_R_bin > 0) & (W_E_bin > 0)
    sup_bins = np.flatnonzero(supported)
    require(len(sup_bins) == 12, f"Missing common bin support: {sup_bins}")

    q_uniform = {int(k): 1.0 / len(sup_bins) for k in sup_bins}
    avg_raw = 0.5 * (W_R_bin + W_E_bin)
    avg_raw = avg_raw / avg_raw.sum()
    q_avg = {int(k): float(avg_raw[k]) for k in sup_bins}

    std_results = {}
    for scheme, target_q in [("uniform_12bin", q_uniform), ("average_empirical_12bin", q_avg)]:
        wR_std, diag_R = reweight_by_target_position_distribution(w_int, bins_R, target_q)
        wE_std, diag_E = reweight_by_target_position_distribution(w_int, bins_E, target_q)
        dR_std = float(wR_std @ d_R[int_idx])
        dE_std = float(wE_std @ d_E[int_idx])
        std_results[scheme] = {
            "MAE_A_R_std_s": float(wR_std @ err_R["pooled_A_s"][int_idx]),
            "MAE_B_R_std_s": float(wR_std @ err_R["pooled_B_s"][int_idx]),
            "Delta_R_std_s": dR_std,
            "MAE_A_E_std_s": float(wE_std @ err_E["pooled_A_s"][int_idx]),
            "MAE_B_E_std_s": float(wE_std @ err_E["pooled_B_s"][int_idx]),
            "Delta_E_std_s": dE_std,
            "I_standardized_s": dE_std - dR_std,
            "diag_R": diag_R,
            "diag_E": diag_E,
            "target_q": target_q,
        }

    return {
        "I_all_s": I_all,
        "H_L_s": H_L,
        "H_I_s": H_I,
        "H_T_s": H_T,
        "W_L": float(w_all[seg_E == 0].sum()),
        "W_I": float(w_all[seg_E == 1].sum()),
        "W_T": float(w_all[seg_E == 2].sum()),
        "subsets": subset_stats,
        "bin_W_R": W_R_bin,
        "bin_W_E": W_E_bin,
        "standardized": std_results,
    }


def leave_one_station_out(
    df: pd.DataFrame,
    err_A_ns: np.ndarray,
    err_B_ns: np.ndarray,
    panel: str,
    weighting_mode: str = "recomputed",
) -> list[dict[str, Any]]:
    """Run deterministic 13-round leave-one-station-out for one model on BR fixed or dense."""
    stations = sorted(df["station_id"].unique().tolist())
    w_full = df["weight"].to_numpy(dtype=np.float64)
    seg_all = assign_segments(df, panel)
    pooled_A = err_A_ns.mean(axis=1) / SECOND
    pooled_B = err_B_ns.mean(axis=1) / SECOND
    full_delta = float(w_full @ (pooled_B - pooled_A))

    rows: list[dict[str, Any]] = []
    for st in stations:
        keep_mask = df["station_id"].to_numpy() != st
        keep_idx = np.flatnonzero(keep_mask)
        sub_df = df.iloc[keep_idx]
        require(st not in set(sub_df["station_id"]), f"Excluded station {st} still present!")
        if weighting_mode == "recomputed":
            w_sub = compute_event_equal_weights(sub_df)
        elif weighting_mode == "fixed_renormalized":
            w_raw = w_full[keep_idx]
            w_sub = w_raw / w_raw.sum()
            require(abs(float(w_sub.sum()) - 1.0) < 1e-13, "Renormalized weights != 1")
        else:
            raise ValueError(f"Unknown weighting_mode: {weighting_mode}")

        ea_sub = err_A_ns[keep_idx]
        eb_sub = err_B_ns[keep_idx]
        seg_sub = seg_all[keep_idx]
        m_sub = compute_weighted_metrics(ea_sub, eb_sub, w_sub, include_quantiles=True)
        seg_sub_res = compute_segment_contributions(sub_df, ea_sub, eb_sub, w_sub, seg_sub)
        trans = compute_ranking_transition(
            seg_sub_res["leading"]["mu_g_s"],
            seg_sub_res["interior"]["mu_g_s"],
            seg_sub_res["trailing"]["mu_g_s"],
            seg_sub_res["leading"]["W_g"],
            seg_sub_res["interior"]["W_g"],
            seg_sub_res["trailing"]["W_g"],
        )
        e1 = compute_e1_baseline_errors(sub_df, w_sub)
        delta_sub = m_sub["Delta_MAE_s"]
        rows.append({
            "excluded_station": st,
            "weighting_mode": weighting_mode,
            "events": int(sub_df["event_id"].nunique()),
            "stations": int(sub_df["station_id"].nunique()),
            "records": int(sub_df["record_id"].nunique()),
            "windows": int(len(sub_df)),
            "metrics": m_sub,
            "segments": seg_sub_res,
            "transition": trans,
            "e1": e1,
            "Delta_full_s": full_delta,
            "Delta_loso_s": delta_sub,
            "Influence_s": full_delta - delta_sub,
            "sign_reversed": bool((full_delta > 0 and delta_sub <= 0) or (full_delta < 0 and delta_sub >= 0)),
        })
    return rows
