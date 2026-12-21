"""Experiment E11: Brazil RSBR Leave-One-Station-Out Robustness & BR.ITTB Diagnostic.

Strictly imports and uses esin_e9_e11_core.py for all statistical computations:
- Exact int64-ns residual arithmetic
- Exact hierarchical event-equal weighting (recomputed & fixed-renormalized sensitivity)
- Exact unified ranking-transition solver (compute_ranking_transition)
- Exact 10,000-draw EXP-115 PCG64 crossed event-by-station multiplier bootstrap
- Exact within-station event-only bootstrap for single-station descriptive table
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

LIB_DIR = Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_E9_E11_20261220/lib")
if not LIB_DIR.exists():
    LIB_DIR = Path("<ESIN_ROOT>/work/esin_e9_e11_20261220/lib")
sys.path.insert(0, str(LIB_DIR))

import esin_e9_e11_core as core  # noqa: E402


SECOND = core.SECOND
DRAWS = core.DRAWS
SEEDS = core.SEEDS
CI_TYPE_CROSSED = "exploratory_descriptive_crossed_event_station_bootstrap"
CI_TYPE_EVENT = "exploratory_descriptive_within_station_event_bootstrap"


def bootstrap_delta_and_pstar(
    events: np.ndarray,
    stations: np.ndarray,
    matrices: tuple[np.ndarray, np.ndarray],
    weights: np.ndarray,
    seg_labels: np.ndarray,
    model_diffs: dict[str, np.ndarray],
    workers: int = 16,
    block_size: int = 64,
) -> dict[str, dict[str, dict[str, float]]]:
    """Vectorized 10,000-draw crossed bootstrap for Delta_MAE and p_star across all models."""
    ev_mat, st_mat = matrices
    w = np.asarray(weights, dtype=np.float64)
    model_names = list(model_diffs.keys())
    m_cnt = len(model_names)

    m0 = (seg_labels == 0).astype(np.float64)
    m1 = (seg_labels == 1).astype(np.float64)
    m2 = (seg_labels == 2).astype(np.float64)
    w0 = w * m0
    w1 = w * m1
    w2 = w * m2

    # Columns: [w_total, w0, w1, w2, (k0, k1, k2) for each model]
    cols = [w, w0, w1, w2]
    for name in model_names:
        d = np.asarray(model_diffs[name], dtype=np.float64)
        cols.extend([w0 * d, w1 * d, w2 * d])
    coeffs = np.column_stack(cols)

    def _run_block(start: int) -> tuple[np.ndarray, np.ndarray]:
        stop = min(start + block_size, DRAWS)
        freq = ev_mat[start:stop, events].astype(np.float64) * st_mat[start:stop, stations]
        totals = freq @ coeffs
        wt = totals[:, 0]
        wl = totals[:, 1]
        wi = totals[:, 2]
        wtr = totals[:, 3]
        wnt = wl + wi

        b_len = stop - start
        delta_out = np.full((b_len, m_cnt), np.nan, dtype=np.float64)
        pstar_out = np.full((b_len, m_cnt), np.nan, dtype=np.float64)

        pos_tot = wt > 0.0
        has_all_segs = (wl > 0.0) & (wi > 0.0) & (wtr > 0.0)

        for j in range(m_cnt):
            base = 4 + 3 * j
            kl = totals[:, base]
            ki = totals[:, base + 1]
            ktr = totals[:, base + 2]
            ktot = kl + ki + ktr
            np.divide(ktot, wt, out=delta_out[:, j], where=pos_tot)

            # Analytical 1D p* matching core.compute_ranking_transition
            mu_nt = np.divide(kl + ki, wnt, out=np.full(b_len, np.nan), where=has_all_segs)
            mu_tr = np.divide(ktr, wtr, out=np.full(b_len, np.nan), where=has_all_segs)
            denom = mu_nt - mu_tr
            valid = has_all_segs & (np.abs(denom) > 1e-12) & (mu_nt * mu_tr <= 1e-12)
            raw_p = np.divide(mu_nt, denom, out=np.full(b_len, np.nan), where=valid)
            in_range = valid & (raw_p >= -1e-12) & (raw_p <= 1.0 + 1e-12)
            pstar_out[in_range, j] = np.clip(raw_p[in_range], 0.0, 1.0)
        return delta_out, pstar_out

    starts = list(range(0, DRAWS, block_size))
    if workers <= 1:
        parts = [_run_block(s) for s in starts]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_run_block, starts))

    delta_all = np.concatenate([p[0] for p in parts], axis=0)
    pstar_all = np.concatenate([p[1] for p in parts], axis=0)

    out: dict[str, dict[str, dict[str, float]]] = {}
    for j, name in enumerate(model_names):
        out[name] = {
            "delta": core.summarize_bootstrap_draws(delta_all[:, j]),
            "p_star": core.summarize_bootstrap_draws(pstar_all[:, j]),
        }
    return out


def compute_pair_errors(
    pairs_df: pd.DataFrame,
    br_fix: pd.DataFrame,
    paths: dict[str, Path],
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Load TCN pair signed drifts and compute exact PhaseNet_static & PhaseNet_dynamic pair signed drifts.

    Verifies exact 0 ns max diff of the pair drift formula on TCN CZ40 before computing PhaseNet_static
    and PhaseNet_dynamic overlapping-pair signed drifts.
    """
    wmap = br_fix.set_index("window_id")
    w1 = wmap.loc[pairs_df["window_id"]]
    w2 = wmap.loc[pairs_df["second_window_id"]]
    c1 = w1["core_start_ns"].to_numpy(np.int64)
    c2 = w2["core_start_ns"].to_numpy(np.int64)

    formula_checks: dict[str, int] = {}
    for seed in SEEDS:
        for strat in ("A", "B"):
            col = f"{strat}_CZ_b40_s{seed}"
            p1 = w1[col].to_numpy(np.int64)
            p2 = w2[col].to_numpy(np.int64)
            calc = (c2 + p2 * 10_000_000) - (c1 + p1 * 10_000_000)
            ref = pairs_df[col].to_numpy(np.int64)
            max_diff = int(np.abs(calc - ref).max())
            core.require(max_diff == 0, f"Pair formula mismatch on {col}: max_diff={max_diff} ns")
            formula_checks[col] = max_diff

    out: dict[str, dict[str, Any]] = {}
    n = len(pairs_df)
    for variant, budget in core.TCN_ALL:
        signed_A = np.empty((n, 3), dtype=np.int64)
        signed_B = np.empty((n, 3), dtype=np.int64)
        for s_idx, seed in enumerate(SEEDS):
            signed_A[:, s_idx] = pairs_df[f"A_{variant}_b{budget}_s{seed}"].to_numpy(np.int64)
            signed_B[:, s_idx] = pairs_df[f"B_{variant}_b{budget}_s{seed}"].to_numpy(np.int64)
        abs_A = np.abs(signed_A)
        abs_B = np.abs(signed_B)
        name = core.model_label(variant, budget)
        out[name] = {
            "model": name,
            "tier": "priority" if budget == 40 else "supplementary",
            "variant": variant,
            "budget": budget,
            "signed_A_ns": signed_A,
            "signed_B_ns": signed_B,
            "err_A_ns": abs_A,
            "err_B_ns": abs_B,
            "pooled_A_s": abs_A.mean(axis=1) / SECOND,
            "pooled_B_s": abs_B.mean(axis=1) / SECOND,
            "pooled_diff_s": (abs_B - abs_A).mean(axis=1) / SECOND,
            "pooled_signed_A_s": signed_A.mean(axis=1) / SECOND,
            "pooled_signed_B_s": signed_B.mean(axis=1) / SECOND,
        }

    # PhaseNet_static exact pair signed drift
    pn_df = pd.read_parquet(paths["PhaseNet_BR"]).set_index("window_id")
    pn1 = pn_df.loc[pairs_df["window_id"]]
    pn2 = pn_df.loc[pairs_df["second_window_id"]]
    np.testing.assert_array_equal(pn1["core_start_ns"].to_numpy(np.int64), c1)
    np.testing.assert_array_equal(pn2["core_start_ns"].to_numpy(np.int64), c2)

    signed_A = np.empty((n, 3), dtype=np.int64)
    signed_B = np.empty((n, 3), dtype=np.int64)
    for s_idx, seed in enumerate(SEEDS):
        p1a = pn1[f"A_{seed}_pick_sample"].to_numpy(np.int64)
        p2a = pn2[f"A_{seed}_pick_sample"].to_numpy(np.int64)
        p1b = pn1[f"B_{seed}_pick_sample"].to_numpy(np.int64)
        p2b = pn2[f"B_{seed}_pick_sample"].to_numpy(np.int64)
        signed_A[:, s_idx] = (c2 + p2a * 10_000_000) - (c1 + p1a * 10_000_000)
        signed_B[:, s_idx] = (c2 + p2b * 10_000_000) - (c1 + p1b * 10_000_000)
    abs_A = np.abs(signed_A)
    abs_B = np.abs(signed_B)
    out["PhaseNet_static"] = {
        "model": "PhaseNet_static",
        "tier": "priority",
        "variant": "PhaseNet_static",
        "budget": 40,
        "signed_A_ns": signed_A,
        "signed_B_ns": signed_B,
        "err_A_ns": abs_A,
        "err_B_ns": abs_B,
        "pooled_A_s": abs_A.mean(axis=1) / SECOND,
        "pooled_B_s": abs_B.mean(axis=1) / SECOND,
        "pooled_diff_s": (abs_B - abs_A).mean(axis=1) / SECOND,
        "pooled_signed_A_s": signed_A.mean(axis=1) / SECOND,
        "pooled_signed_B_s": signed_B.mean(axis=1) / SECOND,
    }

    # PhaseNet_dynamic exact pair signed drift (from read-only E5 BR per-window picks)
    pnd_path = paths["PhaseNet_dynamic_BR"]
    core.require(pnd_path.exists(), f"Missing PhaseNet_dynamic_BR parquet: {pnd_path}")
    pnd_raw = pd.read_parquet(pnd_path)
    core.require(len(pnd_raw) == len(br_fix), f"PhaseNet_dynamic_BR len mismatch: {len(pnd_raw)} vs {len(br_fix)}")
    core.require(bool(pnd_raw["window_id"].is_unique), "PhaseNet_dynamic_BR duplicate window_id")
    pnd_df = pnd_raw.set_index("window_id")
    pnd1 = pnd_df.loc[pairs_df["window_id"]]
    pnd2 = pnd_df.loc[pairs_df["second_window_id"]]
    np.testing.assert_array_equal(pnd1["p_rel_ns"].to_numpy(np.int64), w1["p_rel_ns"].to_numpy(np.int64))
    np.testing.assert_array_equal(pnd2["p_rel_ns"].to_numpy(np.int64), w2["p_rel_ns"].to_numpy(np.int64))

    dyn_signed_A = np.empty((n, 3), dtype=np.int64)
    dyn_signed_B = np.empty((n, 3), dtype=np.int64)
    for s_idx, seed in enumerate(SEEDS):
        p1a = pnd1[f"A_{seed}_pick_sample"].to_numpy(np.int64)
        p2a = pnd2[f"A_{seed}_pick_sample"].to_numpy(np.int64)
        p1b = pnd1[f"B_{seed}_pick_sample"].to_numpy(np.int64)
        p2b = pnd2[f"B_{seed}_pick_sample"].to_numpy(np.int64)
        for arr, lbl in [(p1a, f"A_{seed}_w1"), (p2a, f"A_{seed}_w2"), (p1b, f"B_{seed}_w1"), (p2b, f"B_{seed}_w2")]:
            core.require(bool(np.all((arr >= 7) & (arr <= 2993))), f"PhaseNet_dynamic pick outside [7,2993] in {lbl}")
        dyn_signed_A[:, s_idx] = (c2 + p2a * 10_000_000) - (c1 + p1a * 10_000_000)
        dyn_signed_B[:, s_idx] = (c2 + p2b * 10_000_000) - (c1 + p1b * 10_000_000)
    dyn_abs_A = np.abs(dyn_signed_A)
    dyn_abs_B = np.abs(dyn_signed_B)
    out["PhaseNet_dynamic"] = {
        "model": "PhaseNet_dynamic",
        "tier": "priority",
        "variant": "PhaseNet_dynamic",
        "budget": 40,
        "signed_A_ns": dyn_signed_A,
        "signed_B_ns": dyn_signed_B,
        "err_A_ns": dyn_abs_A,
        "err_B_ns": dyn_abs_B,
        "pooled_A_s": dyn_abs_A.mean(axis=1) / SECOND,
        "pooled_B_s": dyn_abs_B.mean(axis=1) / SECOND,
        "pooled_diff_s": (dyn_abs_B - dyn_abs_A).mean(axis=1) / SECOND,
        "pooled_signed_A_s": dyn_signed_A.mean(axis=1) / SECOND,
        "pooled_signed_B_s": dyn_signed_B.mean(axis=1) / SECOND,
    }
    return out, formula_checks


def run_window_panel_loso(
    panel_name: str,
    core_panel_key: str,
    df: pd.DataFrame,
    model_errs: dict[str, dict[str, Any]],
    matrices: tuple[np.ndarray, np.ndarray],
    ev_lkp: pd.Series,
    st_lkp: pd.Series,
    workers: int = 16,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run full + 13 LOSO x 2 weighting modes for BR fixed or BR dense."""
    stations = sorted(df["station_id"].unique().tolist())
    w_full = df["weight"].to_numpy(dtype=np.float64)
    seg_all = core.assign_segments(df, core_panel_key)
    ev_all = ev_lkp.loc[df["event_id"]].to_numpy(np.int64)
    st_all = st_lkp.loc[df["station_id"]].to_numpy(np.int64)
    model_names = list(model_errs.keys())

    # Full-sample baselines for influence calculation
    full_refs: dict[str, dict[str, float]] = {}
    full_seed_refs: dict[tuple[str, int], float] = {}

    subset_specs: list[tuple[str, str, str, np.ndarray, np.ndarray]] = [
        ("full", "NONE_FULL", "full", np.arange(len(df), dtype=np.int64), w_full)
    ]
    for st in stations:
        keep_idx = np.flatnonzero(df["station_id"].to_numpy() != st)
        sub_df = df.iloc[keep_idx]
        core.require(st not in set(sub_df["station_id"]), f"{panel_name}: {st} still present!")
        w_recomp = core.compute_event_equal_weights(sub_df)
        w_raw = w_full[keep_idx]
        w_renorm = w_raw / w_raw.sum()
        core.require(abs(float(w_renorm.sum()) - 1.0) < 1e-13, f"{panel_name}: renorm sum != 1")
        subset_specs.append(("loso", st, "recomputed", keep_idx, w_recomp))
        subset_specs.append(("loso", st, "fixed_renormalized", keep_idx, w_renorm))

    main_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []

    for subset_type, excl_st, w_mode, idx, w_sub in subset_specs:
        sub_df = df.iloc[idx]
        seg_sub = seg_all[idx]
        ev_sub = ev_all[idx]
        st_sub = st_all[idx]

        # E1 baselines on this subset
        e1 = core.compute_e1_baseline_errors(sub_df, w_sub)
        n_ev = int(sub_df["event_id"].nunique())
        n_st = int(sub_df["station_id"].nunique())
        n_rec = int(sub_df["record_id"].nunique())
        n_win = int(len(sub_df))

        # Vectorized 10,000-draw crossed bootstrap for all models simultaneously
        diffs_sub = {m: model_errs[m]["pooled_diff_s"][idx] for m in model_names}
        boot = bootstrap_delta_and_pstar(
            ev_sub, st_sub, matrices, w_sub, seg_sub, diffs_sub, workers=workers
        )

        # Model rows
        for m in model_names:
            me = model_errs[m]
            ea_sub = me["err_A_ns"][idx]
            eb_sub = me["err_B_ns"][idx]
            met = core.compute_weighted_metrics(ea_sub, eb_sub, w_sub, include_quantiles=True)
            seg_res = core.compute_segment_contributions(sub_df, ea_sub, eb_sub, w_sub, seg_sub)
            trans = core.compute_ranking_transition(
                seg_res["leading"]["mu_g_s"],
                seg_res["interior"]["mu_g_s"],
                seg_res["trailing"]["mu_g_s"],
                seg_res["leading"]["W_g"],
                seg_res["interior"]["W_g"],
                seg_res["trailing"]["W_g"],
            )

            if subset_type == "full":
                full_refs[m] = {
                    "Delta_MAE_s": met["Delta_MAE_s"],
                    "Delta_hit_500ms": met["Delta_hit_500ms"],
                    "p_star": trans["p_star"],
                }
                for sd in met["per_seed"]:
                    full_seed_refs[(m, sd["seed"])] = sd["Delta_MAE_s"]

            fref = full_refs[m]
            d_full = fref["Delta_MAE_s"]
            d_cur = met["Delta_MAE_s"]
            sign_rev = bool((d_full > 0 and d_cur <= 0) or (d_full < 0 and d_cur >= 0))
            b_d = boot[m]["delta"]
            b_p = boot[m]["p_star"]

            row = {
                "panel": panel_name,
                "subset_type": subset_type,
                "excluded_station": excl_st,
                "weighting_mode": w_mode,
                "model": m,
                "tier": me["tier"],
                "variant": me["variant"],
                "budget": me["budget"],
                "events": n_ev,
                "stations": n_st,
                "records": n_rec,
                "windows": n_win,
                "MAE_A_s": met["MAE_A_s"],
                "MAE_B_s": met["MAE_B_s"],
                "Delta_MAE_s": d_cur,
                "MedAE_A_s": met["MedAE_A_s"],
                "MedAE_B_s": met["MedAE_B_s"],
                "Delta_MedAE_s": met["Delta_MedAE_s"],
                "Q95_A_s": met["Q95_A_s"],
                "Q95_B_s": met["Q95_B_s"],
                "Delta_Q95_s": met["Delta_Q95_s"],
                "hit_500ms_A": met["hit_500ms_A"],
                "hit_500ms_B": met["hit_500ms_B"],
                "Delta_hit_500ms": met["Delta_hit_500ms"],
                "hit_1000ms_A": met["hit_1000ms_A"],
                "hit_1000ms_B": met["hit_1000ms_B"],
                "Delta_hit_1000ms": met["Delta_hit_1000ms"],
                "gross_gt1_A": met["gross_gt1_A"],
                "gross_gt1_B": met["gross_gt1_B"],
                "Delta_gross_gt1": met["Delta_gross_gt1"],
                "gross_gt2_A": met["gross_gt2_A"],
                "gross_gt2_B": met["gross_gt2_B"],
                "Delta_gross_gt2": met["Delta_gross_gt2"],
                # Additive segment decomposition
                "W_L": seg_res["leading"]["W_g"],
                "W_I": seg_res["interior"]["W_g"],
                "W_T": seg_res["trailing"]["W_g"],
                "K_L_s": seg_res["leading"]["K_g_s"],
                "K_I_s": seg_res["interior"]["K_g_s"],
                "K_T_s": seg_res["trailing"]["K_g_s"],
                "mu_L_s": seg_res["leading"]["mu_g_s"],
                "mu_I_s": seg_res["interior"]["mu_g_s"],
                "mu_T_s": seg_res["trailing"]["mu_g_s"],
                # Conditional segment metrics
                "cond_MAE_A_L_s": seg_res["leading"]["cond_MAE_A_s"],
                "cond_MAE_B_L_s": seg_res["leading"]["cond_MAE_B_s"],
                "cond_Delta_L_s": seg_res["leading"]["cond_Delta_s"],
                "cond_MAE_A_I_s": seg_res["interior"]["cond_MAE_A_s"],
                "cond_MAE_B_I_s": seg_res["interior"]["cond_MAE_B_s"],
                "cond_Delta_I_s": seg_res["interior"]["cond_Delta_s"],
                "cond_MAE_A_T_s": seg_res["trailing"]["cond_MAE_A_s"],
                "cond_MAE_B_T_s": seg_res["trailing"]["cond_MAE_B_s"],
                "cond_Delta_T_s": seg_res["trailing"]["cond_Delta_s"],
                # Unified ranking transition
                "status_1d": trans["status_1d"],
                "has_valid_transition_1d": trans["has_valid_transition_1d"],
                "p_star": trans["p_star"],
                "delta_at_p_star_s": trans["delta_at_p_star_s"],
                "mu_non_tail_s": trans["mu_non_tail_s"],
                "r_L": trans["r_L"],
                "r_I": trans["r_I"],
                "direction_1d": trans["direction_1d"],
                "margin_p_star_minus_WT": trans["margin_p_star_minus_WT"],
                "has_ternary_boundary": trans["has_ternary_boundary"],
                "ternary_status": trans["ternary_status"],
                "min_L1_dist_to_boundary": trans["min_L1_dist_to_boundary"],
                "min_L2_dist_to_boundary": trans["min_L2_dist_to_boundary"],
                # Influence & sign
                "Delta_full_s": d_full,
                "Influence_s": 0.0 if subset_type == "full" else (d_full - d_cur),
                "sign_reversed": sign_rev,
                "Influence_hit_500ms": 0.0 if subset_type == "full" else (fref["Delta_hit_500ms"] - met["Delta_hit_500ms"]),
                "Influence_p_star": 0.0 if subset_type == "full" else (fref["p_star"] - trans["p_star"]),
                # E1 baseline gaps
                "E1_fixed_center_15s_MAE_s": e1["E1_fixed_center_15s"]["MAE_s"],
                "E1_train_B_event_15p06s_MAE_s": e1["E1_train_B_event_15p06s"]["MAE_s"],
                "E1_oracle_constant_MAE_s": e1["E1_oracle_constant"]["MAE_s"],
                "E1_oracle_const_s": e1["E1_oracle_constant"]["const_s"],
                "MAE_A_minus_E1_center_s": met["MAE_A_s"] - e1["E1_fixed_center_15s"]["MAE_s"],
                "MAE_B_minus_E1_center_s": met["MAE_B_s"] - e1["E1_fixed_center_15s"]["MAE_s"],
                "MAE_A_minus_E1_trainB_s": met["MAE_A_s"] - e1["E1_train_B_event_15p06s"]["MAE_s"],
                "MAE_B_minus_E1_trainB_s": met["MAE_B_s"] - e1["E1_train_B_event_15p06s"]["MAE_s"],
                "MAE_A_minus_E1_oracle_s": met["MAE_A_s"] - e1["E1_oracle_constant"]["MAE_s"],
                "MAE_B_minus_E1_oracle_s": met["MAE_B_s"] - e1["E1_oracle_constant"]["MAE_s"],
                # Crossed bootstrap (exploratory descriptive uncertainty interval)
                "ci_type": CI_TYPE_CROSSED,
                "boot_Delta_MAE_valid_draws": b_d["valid_draws"],
                "boot_Delta_MAE_mean_s": b_d["boot_mean"],
                "boot_Delta_MAE_sd_s": b_d["boot_sd"],
                "boot_Delta_MAE_ci_low_s": b_d["ci_low"],
                "boot_Delta_MAE_ci_high_s": b_d["ci_high"],
                "boot_Delta_MAE_prop_gt_0": b_d["prop_gt_0"],
                "boot_p_star_valid_draws": b_p["valid_draws"],
                "boot_p_star_inestimable_draws": b_p["inestimable_draws"],
                "boot_p_star_mean": b_p["boot_mean"],
                "boot_p_star_sd": b_p["boot_sd"],
                "boot_p_star_ci_low": b_p["ci_low"],
                "boot_p_star_ci_high": b_p["ci_high"],
            }
            main_rows.append(row)

            # Per-seed rows
            for sd in met["per_seed"]:
                s_full = full_seed_refs[(m, sd["seed"])]
                s_cur = sd["Delta_MAE_s"]
                s_rev = bool((s_full > 0 and s_cur <= 0) or (s_full < 0 and s_cur >= 0))
                seed_rows.append({
                    "panel": panel_name,
                    "subset_type": subset_type,
                    "excluded_station": excl_st,
                    "weighting_mode": w_mode,
                    "model": m,
                    "tier": me["tier"],
                    "seed": sd["seed"],
                    "events": n_ev,
                    "stations": n_st,
                    "records": n_rec,
                    "windows_or_pairs": n_win,
                    "A_s": sd["MAE_A_s"],
                    "B_s": sd["MAE_B_s"],
                    "Delta_s": s_cur,
                    "MedAE_A_s": sd["MedAE_A_s"],
                    "MedAE_B_s": sd["MedAE_B_s"],
                    "Delta_MedAE_s": sd["Delta_MedAE_s"],
                    "Q95_A_s": sd["Q95_A_s"],
                    "Q95_B_s": sd["Q95_B_s"],
                    "Delta_Q95_s": sd["Delta_Q95_s"],
                    "hit_500ms_A": sd["hit_500ms_A"],
                    "hit_500ms_B": sd["hit_500ms_B"],
                    "Delta_hit_500ms": sd["Delta_hit_500ms"],
                    "gross_gt1_A": sd["gross_gt1_A"],
                    "gross_gt1_B": sd["gross_gt1_B"],
                    "Delta_gross_gt1": sd["Delta_gross_gt1"],
                    "gross_gt2_A": sd["gross_gt2_A"],
                    "gross_gt2_B": sd["gross_gt2_B"],
                    "Delta_gross_gt2": sd["Delta_gross_gt2"],
                    "Delta_full_seed_s": s_full,
                    "Influence_seed_s": 0.0 if subset_type == "full" else (s_full - s_cur),
                    "sign_reversed_vs_full": s_rev,
                    "favors_A": bool(s_cur > 0.0),
                })

        # Add explicit E1 baseline reference rows for this subset
        for e1_name in ("E1_fixed_center_15s", "E1_train_B_event_15p06s", "E1_oracle_constant"):
            eb = e1[e1_name]
            main_rows.append({
                "panel": panel_name,
                "subset_type": subset_type,
                "excluded_station": excl_st,
                "weighting_mode": w_mode,
                "model": e1_name,
                "tier": "baseline",
                "variant": e1_name,
                "budget": 0,
                "events": n_ev,
                "stations": n_st,
                "records": n_rec,
                "windows": n_win,
                "MAE_A_s": eb["MAE_s"],
                "MAE_B_s": eb["MAE_s"],
                "Delta_MAE_s": 0.0,
                "MedAE_A_s": eb["MedAE_s"],
                "MedAE_B_s": eb["MedAE_s"],
                "Delta_MedAE_s": 0.0,
                "Q95_A_s": eb["Q95_s"],
                "Q95_B_s": eb["Q95_s"],
                "Delta_Q95_s": 0.0,
                "hit_500ms_A": eb["hit_500ms"],
                "hit_500ms_B": eb["hit_500ms"],
                "Delta_hit_500ms": 0.0,
                "gross_gt1_A": eb["gross_gt1"],
                "gross_gt1_B": eb["gross_gt1"],
                "Delta_gross_gt1": 0.0,
                "gross_gt2_A": eb["gross_gt2"],
                "gross_gt2_B": eb["gross_gt2"],
                "Delta_gross_gt2": 0.0,
                "E1_fixed_center_15s_MAE_s": e1["E1_fixed_center_15s"]["MAE_s"],
                "E1_train_B_event_15p06s_MAE_s": e1["E1_train_B_event_15p06s"]["MAE_s"],
                "E1_oracle_constant_MAE_s": e1["E1_oracle_constant"]["MAE_s"],
                "E1_oracle_const_s": eb["const_s"],
                "ci_type": "baseline_deterministic",
            })

    return main_rows, seed_rows


def run_pairs_loso(
    pairs_df: pd.DataFrame,
    pair_errs: dict[str, dict[str, Any]],
    matrices: tuple[np.ndarray, np.ndarray],
    ev_lkp: pd.Series,
    st_lkp: pd.Series,
    workers: int = 16,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run full + 13 LOSO x 2 weighting modes on BR overlapping-window pairs."""
    stations = sorted(pairs_df["station_id"].unique().tolist())
    w_full = core.compute_pair_event_equal_weights(pairs_df)
    np.testing.assert_allclose(pairs_df["weight"].to_numpy(np.float64), w_full, atol=1e-14, rtol=0)
    ev_all = ev_lkp.loc[pairs_df["event_id"]].to_numpy(np.int64)
    st_all = st_lkp.loc[pairs_df["station_id"]].to_numpy(np.int64)
    model_names = list(pair_errs.keys())

    subset_specs: list[tuple[str, str, str, np.ndarray, np.ndarray]] = [
        ("full", "NONE_FULL", "full", np.arange(len(pairs_df), dtype=np.int64), w_full)
    ]
    for st in stations:
        keep_idx = np.flatnonzero(pairs_df["station_id"].to_numpy() != st)
        sub_df = pairs_df.iloc[keep_idx]
        core.require(st not in set(sub_df["station_id"]), f"BR_pairs: {st} still present!")
        w_recomp = core.compute_pair_event_equal_weights(sub_df)
        w_raw = w_full[keep_idx]
        w_renorm = w_raw / w_raw.sum()
        core.require(abs(float(w_renorm.sum()) - 1.0) < 1e-13, "BR_pairs: renorm sum != 1")
        subset_specs.append(("loso", st, "recomputed", keep_idx, w_recomp))
        subset_specs.append(("loso", st, "fixed_renormalized", keep_idx, w_renorm))

    full_refs: dict[str, dict[str, float]] = {}
    full_seed_refs: dict[tuple[str, int], float] = {}
    main_rows: list[dict[str, Any]] = []
    seed_rows: list[dict[str, Any]] = []

    for subset_type, excl_st, w_mode, idx, w_sub in subset_specs:
        sub_df = pairs_df.iloc[idx]
        ev_sub = ev_all[idx]
        st_sub = st_all[idx]
        n_ev = int(sub_df["event_id"].nunique())
        n_st = int(sub_df["station_id"].nunique())
        n_rec = int(sub_df["record_id"].nunique())
        n_pairs = int(len(sub_df))

        diff_mat = np.column_stack([pair_errs[m]["pooled_diff_s"][idx] for m in model_names])
        draws = core.crossed_event_station_bootstrap(
            ev_sub, st_sub, matrices, w_sub, diff_mat, workers=workers
        )

        for j, m in enumerate(model_names):
            pe = pair_errs[m]
            ea_sub = pe["err_A_ns"][idx]
            eb_sub = pe["err_B_ns"][idx]
            met = core.compute_weighted_metrics(ea_sub, eb_sub, w_sub, include_quantiles=True)
            signed_A_mean = float(w_sub @ pe["pooled_signed_A_s"][idx])
            signed_B_mean = float(w_sub @ pe["pooled_signed_B_s"][idx])
            b_d = core.summarize_bootstrap_draws(draws[:, j])

            if subset_type == "full":
                full_refs[m] = {
                    "Delta_drift_s": met["Delta_MAE_s"],
                    "Delta_hit_500ms": met["Delta_hit_500ms"],
                }
                for sd in met["per_seed"]:
                    full_seed_refs[(m, sd["seed"])] = sd["Delta_MAE_s"]

            fref = full_refs[m]
            d_full = fref["Delta_drift_s"]
            d_cur = met["Delta_MAE_s"]
            sign_rev = bool((d_full > 0 and d_cur <= 0) or (d_full < 0 and d_cur >= 0))

            main_rows.append({
                "panel": "BR_pairs",
                "subset_type": subset_type,
                "excluded_station": excl_st,
                "weighting_mode": w_mode,
                "model": m,
                "tier": pe["tier"],
                "variant": pe["variant"],
                "budget": pe["budget"],
                "events": n_ev,
                "stations": n_st,
                "records": n_rec,
                "pairs": n_pairs,
                "drift_MAE_A_s": met["MAE_A_s"],
                "drift_MAE_B_s": met["MAE_B_s"],
                "Delta_drift_s": d_cur,
                "drift_MedAE_A_s": met["MedAE_A_s"],
                "drift_MedAE_B_s": met["MedAE_B_s"],
                "Delta_drift_MedAE_s": met["Delta_MedAE_s"],
                "drift_Q95_A_s": met["Q95_A_s"],
                "drift_Q95_B_s": met["Q95_B_s"],
                "Delta_drift_Q95_s": met["Delta_Q95_s"],
                "signed_drift_mean_A_s": signed_A_mean,
                "signed_drift_mean_B_s": signed_B_mean,
                "hit_500ms_A": met["hit_500ms_A"],
                "hit_500ms_B": met["hit_500ms_B"],
                "Delta_hit_500ms": met["Delta_hit_500ms"],
                "hit_1000ms_A": met["hit_1000ms_A"],
                "hit_1000ms_B": met["hit_1000ms_B"],
                "Delta_hit_1000ms": met["Delta_hit_1000ms"],
                "gross_gt1_A": met["gross_gt1_A"],
                "gross_gt1_B": met["gross_gt1_B"],
                "Delta_gross_gt1": met["Delta_gross_gt1"],
                "gross_gt2_A": met["gross_gt2_A"],
                "gross_gt2_B": met["gross_gt2_B"],
                "Delta_gross_gt2": met["Delta_gross_gt2"],
                "Delta_full_s": d_full,
                "Influence_s": 0.0 if subset_type == "full" else (d_full - d_cur),
                "sign_reversed": sign_rev,
                "Influence_hit_500ms": 0.0 if subset_type == "full" else (fref["Delta_hit_500ms"] - met["Delta_hit_500ms"]),
                "ci_type": CI_TYPE_CROSSED,
                "boot_Delta_drift_valid_draws": b_d["valid_draws"],
                "boot_Delta_drift_mean_s": b_d["boot_mean"],
                "boot_Delta_drift_sd_s": b_d["boot_sd"],
                "boot_Delta_drift_ci_low_s": b_d["ci_low"],
                "boot_Delta_drift_ci_high_s": b_d["ci_high"],
                "boot_Delta_drift_prop_gt_0": b_d["prop_gt_0"],
            })

            for sd in met["per_seed"]:
                s_full = full_seed_refs[(m, sd["seed"])]
                s_cur = sd["Delta_MAE_s"]
                s_rev = bool((s_full > 0 and s_cur <= 0) or (s_full < 0 and s_cur >= 0))
                seed_rows.append({
                    "panel": "BR_pairs",
                    "subset_type": subset_type,
                    "excluded_station": excl_st,
                    "weighting_mode": w_mode,
                    "model": m,
                    "tier": pe["tier"],
                    "seed": sd["seed"],
                    "events": n_ev,
                    "stations": n_st,
                    "records": n_rec,
                    "windows_or_pairs": n_pairs,
                    "A_s": sd["MAE_A_s"],
                    "B_s": sd["MAE_B_s"],
                    "Delta_s": s_cur,
                    "MedAE_A_s": sd["MedAE_A_s"],
                    "MedAE_B_s": sd["MedAE_B_s"],
                    "Delta_MedAE_s": sd["Delta_MedAE_s"],
                    "Q95_A_s": sd["Q95_A_s"],
                    "Q95_B_s": sd["Q95_B_s"],
                    "Delta_Q95_s": sd["Delta_Q95_s"],
                    "hit_500ms_A": sd["hit_500ms_A"],
                    "hit_500ms_B": sd["hit_500ms_B"],
                    "Delta_hit_500ms": sd["Delta_hit_500ms"],
                    "gross_gt1_A": sd["gross_gt1_A"],
                    "gross_gt1_B": sd["gross_gt1_B"],
                    "Delta_gross_gt1": sd["Delta_gross_gt1"],
                    "gross_gt2_A": sd["gross_gt2_A"],
                    "gross_gt2_B": sd["gross_gt2_B"],
                    "Delta_gross_gt2": sd["Delta_gross_gt2"],
                    "Delta_full_seed_s": s_full,
                    "Influence_seed_s": 0.0 if subset_type == "full" else (s_full - s_cur),
                    "sign_reversed_vs_full": s_rev,
                    "favors_A": bool(s_cur > 0.0),
                })

    return main_rows, seed_rows


def run_individual_station_table(
    br_fix: pd.DataFrame,
    fix_errs: dict[str, dict[str, Any]],
    br_dense: pd.DataFrame,
    dense_errs: dict[str, dict[str, Any]],
    br_pairs: pd.DataFrame,
    pair_errs: dict[str, dict[str, Any]],
    ev_mat: np.ndarray,
    ev_lkp: pd.Series,
    workers: int = 8,
) -> list[dict[str, Any]]:
    """Strictly separate individual-station descriptive table with within-station event-equal weights."""
    stations = sorted(br_fix["station_id"].unique().tolist())
    rows: list[dict[str, Any]] = []

    # 1. Window panels: BR_fixed and BR_dense
    for panel_name, core_key, df, errs in [
        ("BR_fixed", "BR", br_fix, fix_errs),
        ("BR_dense", "BR_dense", br_dense, dense_errs),
    ]:
        w_full = df["weight"].to_numpy(np.float64)
        seg_all = core.assign_segments(df, core_key)
        model_names = list(errs.keys())

        for st in stations:
            idx = np.flatnonzero(df["station_id"].to_numpy() == st)
            sub_df = df.iloc[idx]
            # Verify 1 record per event within station (so w_i^((s)) = 1 / (E_s * W_{se}))
            max_rec_per_ev = int(sub_df.groupby("event_id")["record_id"].nunique().max())
            core.require(max_rec_per_ev == 1, f"{panel_name} {st}: >1 record per event ({max_rec_per_ev})")
            w_s = core.compute_event_equal_weights(sub_df)
            core.require(abs(float(w_s.sum()) - 1.0) < 1e-13, f"{panel_name} {st}: w_s sum != 1")
            full_w_share = float(w_full[idx].sum())
            seg_s = seg_all[idx]
            ev_s = ev_lkp.loc[sub_df["event_id"]].to_numpy(np.int64)
            e1 = core.compute_e1_baseline_errors(sub_df, w_s)

            diff_mat = np.column_stack([errs[m]["pooled_diff_s"][idx] for m in model_names])
            draws = core.event_only_bootstrap(ev_s, ev_mat, w_s, diff_mat, workers=workers)

            n_ev = int(sub_df["event_id"].nunique())
            n_rec = int(sub_df["record_id"].nunique())
            n_win = int(len(sub_df))

            for j, m in enumerate(model_names):
                me = errs[m]
                ea = me["err_A_ns"][idx]
                eb = me["err_B_ns"][idx]
                met = core.compute_weighted_metrics(ea, eb, w_s, include_quantiles=True)
                seg_res = core.compute_segment_contributions(sub_df, ea, eb, w_s, seg_s)
                trans = core.compute_ranking_transition(
                    seg_res["leading"]["mu_g_s"],
                    seg_res["interior"]["mu_g_s"],
                    seg_res["trailing"]["mu_g_s"],
                    seg_res["leading"]["W_g"],
                    seg_res["interior"]["W_g"],
                    seg_res["trailing"]["W_g"],
                )
                b_d = core.summarize_bootstrap_draws(draws[:, j])
                rows.append({
                    "panel": panel_name,
                    "station_id": st,
                    "model": m,
                    "tier": me["tier"],
                    "events": n_ev,
                    "records": n_rec,
                    "windows_or_pairs": n_win,
                    "full_sample_weight_share": full_w_share,
                    "A_s": met["MAE_A_s"],
                    "B_s": met["MAE_B_s"],
                    "Delta_s": met["Delta_MAE_s"],
                    "favors_A": bool(met["Delta_MAE_s"] > 0.0),
                    "MedAE_A_s": met["MedAE_A_s"],
                    "MedAE_B_s": met["MedAE_B_s"],
                    "Delta_MedAE_s": met["Delta_MedAE_s"],
                    "Q95_A_s": met["Q95_A_s"],
                    "Q95_B_s": met["Q95_B_s"],
                    "Delta_Q95_s": met["Delta_Q95_s"],
                    "hit_500ms_A": met["hit_500ms_A"],
                    "hit_500ms_B": met["hit_500ms_B"],
                    "Delta_hit_500ms": met["Delta_hit_500ms"],
                    "gross_gt1_A": met["gross_gt1_A"],
                    "gross_gt1_B": met["gross_gt1_B"],
                    "Delta_gross_gt1": met["Delta_gross_gt1"],
                    "gross_gt2_A": met["gross_gt2_A"],
                    "gross_gt2_B": met["gross_gt2_B"],
                    "Delta_gross_gt2": met["Delta_gross_gt2"],
                    "W_L": seg_res["leading"]["W_g"],
                    "W_I": seg_res["interior"]["W_g"],
                    "W_T": seg_res["trailing"]["W_g"],
                    "mu_L_s": seg_res["leading"]["mu_g_s"],
                    "mu_I_s": seg_res["interior"]["mu_g_s"],
                    "mu_T_s": seg_res["trailing"]["mu_g_s"],
                    "p_star": trans["p_star"],
                    "status_1d": trans["status_1d"],
                    "E1_fixed_center_15s_MAE_s": e1["E1_fixed_center_15s"]["MAE_s"],
                    "E1_train_B_event_15p06s_MAE_s": e1["E1_train_B_event_15p06s"]["MAE_s"],
                    "E1_oracle_constant_MAE_s": e1["E1_oracle_constant"]["MAE_s"],
                    "A_minus_E1_center_s": met["MAE_A_s"] - e1["E1_fixed_center_15s"]["MAE_s"],
                    "B_minus_E1_center_s": met["MAE_B_s"] - e1["E1_fixed_center_15s"]["MAE_s"],
                    "A_minus_E1_oracle_s": met["MAE_A_s"] - e1["E1_oracle_constant"]["MAE_s"],
                    "B_minus_E1_oracle_s": met["MAE_B_s"] - e1["E1_oracle_constant"]["MAE_s"],
                    "ci_type": CI_TYPE_EVENT,
                    "boot_valid_draws": b_d["valid_draws"],
                    "boot_mean_s": b_d["boot_mean"],
                    "boot_sd_s": b_d["boot_sd"],
                    "boot_ci_low_s": b_d["ci_low"],
                    "boot_ci_high_s": b_d["ci_high"],
                    "boot_prop_gt_0": b_d["prop_gt_0"],
                })

            for e1_name in ("E1_fixed_center_15s", "E1_train_B_event_15p06s", "E1_oracle_constant"):
                eb = e1[e1_name]
                rows.append({
                    "panel": panel_name,
                    "station_id": st,
                    "model": e1_name,
                    "tier": "baseline",
                    "events": n_ev,
                    "records": n_rec,
                    "windows_or_pairs": n_win,
                    "full_sample_weight_share": full_w_share,
                    "A_s": eb["MAE_s"],
                    "B_s": eb["MAE_s"],
                    "Delta_s": 0.0,
                    "favors_A": False,
                    "MedAE_A_s": eb["MedAE_s"],
                    "MedAE_B_s": eb["MedAE_s"],
                    "Delta_MedAE_s": 0.0,
                    "Q95_A_s": eb["Q95_s"],
                    "Q95_B_s": eb["Q95_s"],
                    "Delta_Q95_s": 0.0,
                    "hit_500ms_A": eb["hit_500ms"],
                    "hit_500ms_B": eb["hit_500ms"],
                    "Delta_hit_500ms": 0.0,
                    "gross_gt1_A": eb["gross_gt1"],
                    "gross_gt1_B": eb["gross_gt1"],
                    "Delta_gross_gt1": 0.0,
                    "gross_gt2_A": eb["gross_gt2"],
                    "gross_gt2_B": eb["gross_gt2"],
                    "Delta_gross_gt2": 0.0,
                    "E1_fixed_center_15s_MAE_s": e1["E1_fixed_center_15s"]["MAE_s"],
                    "E1_train_B_event_15p06s_MAE_s": e1["E1_train_B_event_15p06s"]["MAE_s"],
                    "E1_oracle_constant_MAE_s": e1["E1_oracle_constant"]["MAE_s"],
                    "ci_type": "baseline_deterministic",
                })

    # 2. Pairs panel: BR_pairs
    w_pair_full = core.compute_pair_event_equal_weights(br_pairs)
    pair_models = list(pair_errs.keys())
    for st in stations:
        idx = np.flatnonzero(br_pairs["station_id"].to_numpy() == st)
        sub_df = br_pairs.iloc[idx]
        w_s = core.compute_pair_event_equal_weights(sub_df)
        core.require(abs(float(w_s.sum()) - 1.0) < 1e-13, f"BR_pairs {st}: w_s sum != 1")
        full_w_share = float(w_pair_full[idx].sum())
        ev_s = ev_lkp.loc[sub_df["event_id"]].to_numpy(np.int64)
        diff_mat = np.column_stack([pair_errs[m]["pooled_diff_s"][idx] for m in pair_models])
        draws = core.event_only_bootstrap(ev_s, ev_mat, w_s, diff_mat, workers=workers)

        for j, m in enumerate(pair_models):
            pe = pair_errs[m]
            met = core.compute_weighted_metrics(pe["err_A_ns"][idx], pe["err_B_ns"][idx], w_s, include_quantiles=True)
            b_d = core.summarize_bootstrap_draws(draws[:, j])
            rows.append({
                "panel": "BR_pairs",
                "station_id": st,
                "model": m,
                "tier": pe["tier"],
                "events": int(sub_df["event_id"].nunique()),
                "records": int(sub_df["record_id"].nunique()),
                "windows_or_pairs": int(len(sub_df)),
                "full_sample_weight_share": full_w_share,
                "A_s": met["MAE_A_s"],
                "B_s": met["MAE_B_s"],
                "Delta_s": met["Delta_MAE_s"],
                "favors_A": bool(met["Delta_MAE_s"] > 0.0),
                "MedAE_A_s": met["MedAE_A_s"],
                "MedAE_B_s": met["MedAE_B_s"],
                "Delta_MedAE_s": met["Delta_MedAE_s"],
                "Q95_A_s": met["Q95_A_s"],
                "Q95_B_s": met["Q95_B_s"],
                "Delta_Q95_s": met["Delta_Q95_s"],
                "hit_500ms_A": met["hit_500ms_A"],
                "hit_500ms_B": met["hit_500ms_B"],
                "Delta_hit_500ms": met["Delta_hit_500ms"],
                "gross_gt1_A": met["gross_gt1_A"],
                "gross_gt1_B": met["gross_gt1_B"],
                "Delta_gross_gt1": met["Delta_gross_gt1"],
                "gross_gt2_A": met["gross_gt2_A"],
                "gross_gt2_B": met["gross_gt2_B"],
                "Delta_gross_gt2": met["Delta_gross_gt2"],
                "ci_type": CI_TYPE_EVENT,
                "boot_valid_draws": b_d["valid_draws"],
                "boot_mean_s": b_d["boot_mean"],
                "boot_sd_s": b_d["boot_sd"],
                "boot_ci_low_s": b_d["ci_low"],
                "boot_ci_high_s": b_d["ci_high"],
                "boot_prop_gt_0": b_d["prop_gt_0"],
            })

    return rows


def build_station_inventory_and_ittb_audit(
    br_rec: pd.DataFrame,
    br_elig: pd.DataFrame,
    wpd: pd.DataFrame,
    br_fix: pd.DataFrame,
    br_dense: pd.DataFrame,
    br_pairs: pd.DataFrame,
    loso_fix_df: pd.DataFrame,
    loso_dense_df: pd.DataFrame,
    loso_pairs_df: pd.DataFrame,
    indiv_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build E11_br_station_inventory.csv and comprehensive E11_ittb_diagnostic.csv."""
    all_stations = sorted(br_rec["station_id"].unique().tolist())
    surviving_set = set(br_fix["station_id"].unique().tolist())

    fix_seg = core.assign_segments(br_fix, "BR")
    br_fix_aug = br_fix[["window_id", "record_id", "event_id", "station_id", "weight"]].copy()
    br_fix_aug["seg"] = fix_seg
    wpd_join = br_fix_aug.merge(
        wpd[["window_id", "snr_z_db", "snr_3c_db", "distance_deg", "distance_km", "magnitude",
             "stalta_peak_z", "spectral_centroid_hz", "rectilinearity_3c"]],
        on="window_id",
        how="left",
    )
    core.require(len(wpd_join) == len(br_fix), "WPD join length mismatch")

    dense_rec_cnt = br_dense.groupby(["station_id", "record_id"]).size().reset_index(name="n_off")
    total_fix_events = int(br_fix["event_id"].nunique())

    def _med_iqr_mean(series: pd.Series) -> tuple[float, float, float]:
        s = series.dropna().to_numpy(np.float64)
        if len(s) == 0:
            return float("nan"), float("nan"), float("nan")
        q25, q50, q75 = np.quantile(s, [0.25, 0.50, 0.75])
        return float(q50), float(q75 - q25), float(s.mean())

    inv_rows: list[dict[str, Any]] = []
    for st in all_stations:
        code = st.split(".")[-1]
        r_sub = br_rec[br_rec["station_id"] == st]
        e_sub = br_elig[br_elig["station"] == code]
        f_sub = br_fix_aug[br_fix_aug["station_id"] == st]
        w_sub = wpd_join[wpd_join["station_id"] == st]
        d_sub = br_dense[br_dense["station_id"] == st]
        dr_sub = dense_rec_cnt[dense_rec_cnt["station_id"] == st]
        p_sub = br_pairs[br_pairs["station_id"] == st]

        raw_n = int(len(r_sub))
        qc_pass = int((r_sub["qc_status"] == "PASS").sum())
        qc_fail = int((r_sub["qc_status"] == "FAIL").sum())
        excl_vc = r_sub["exclusion_reason"].value_counts()

        elig_cand = int(len(e_sub))
        elig_ret = int(e_sub["retained"].sum()) if elig_cand else 0
        elig_exc = int((~e_sub["retained"]).sum()) if elig_cand else 0

        in_panel = st in surviving_set
        if in_panel:
            ev_without = int(br_fix.loc[br_fix["station_id"] != st, "event_id"].nunique())
            sole_ev = total_fix_events - ev_without
            w_st_local = core.compute_event_equal_weights(f_sub)
            w_l = float(w_st_local[f_sub["seg"].to_numpy() == 0].sum())
            w_i = float(w_st_local[f_sub["seg"].to_numpy() == 1].sum())
            w_t = float(w_st_local[f_sub["seg"].to_numpy() == 2].sum())
        else:
            sole_ev = 0
            w_l = w_i = w_t = float("nan")

        snr_z_med, snr_z_iqr, snr_z_mean = _med_iqr_mean(w_sub["snr_z_db"])
        snr_3c_med, snr_3c_iqr, snr_3c_mean = _med_iqr_mean(w_sub["snr_3c_db"])
        ddeg_med, _, _ = _med_iqr_mean(w_sub["distance_deg"])
        dkm_med, dkm_iqr, dkm_mean = _med_iqr_mean(w_sub["distance_km"])
        mag_med, mag_iqr, mag_mean = _med_iqr_mean(w_sub["magnitude"])
        stalta_med, _, _ = _med_iqr_mean(w_sub["stalta_peak_z"])
        spec_med, _, _ = _med_iqr_mean(w_sub["spectral_centroid_hz"])
        rect_med, _, _ = _med_iqr_mean(w_sub["rectilinearity_3c"])

        inv_rows.append({
            "station_id": st,
            "station_code": code,
            "in_analysis_panel": in_panel,
            "raw_records": raw_n,
            "qc_pass_records": qc_pass,
            "qc_fail_records": qc_fail,
            "fail_missing_channel": int(excl_vc.get("missing_channel", 0)),
            "fail_zero_variance": int(excl_vc.get("zero_variance_channel", 0)),
            "fail_gaps_or_overlaps": int(excl_vc.get("gaps_or_overlaps", 0)),
            "fail_insufficient_span": int(excl_vc.get("insufficient_continuous_span_lt_45s", 0)),
            "record_qc_fail_rate": float(qc_fail / raw_n) if raw_n else float("nan"),
            "elig_candidate_windows": elig_cand,
            "elig_retained_windows": elig_ret,
            "elig_excluded_windows": elig_exc,
            "elig_exclusion_rate": float(elig_exc / elig_cand) if elig_cand else float("nan"),
            "fixed_events": int(f_sub["event_id"].nunique()),
            "fixed_records": int(f_sub["record_id"].nunique()),
            "fixed_windows": int(len(f_sub)),
            "fixed_weight_share": float(f_sub["weight"].sum()),
            "fixed_sole_events": sole_ev,
            "fixed_within_W_L": w_l,
            "fixed_within_W_I": w_i,
            "fixed_within_W_T": w_t,
            "fixed_n_L": int((f_sub["seg"] == 0).sum()),
            "fixed_n_I": int((f_sub["seg"] == 1).sum()),
            "fixed_n_T": int((f_sub["seg"] == 2).sum()),
            "dense_events": int(d_sub["event_id"].nunique()),
            "dense_records": int(d_sub["record_id"].nunique()),
            "dense_windows": int(len(d_sub)),
            "dense_complete_19_records": int((dr_sub["n_off"] == 19).sum()),
            "dense_incomplete_records": int((dr_sub["n_off"] != 19).sum()),
            "dense_weight_share": float(d_sub["weight"].sum()),
            "pairs_events": int(p_sub["event_id"].nunique()),
            "pairs_count": int(len(p_sub)),
            "pairs_weight_share": float(p_sub["weight"].sum()),
            "snr_z_db_median": snr_z_med,
            "snr_z_db_iqr": snr_z_iqr,
            "snr_z_db_mean": snr_z_mean,
            "snr_3c_db_median": snr_3c_med,
            "snr_3c_db_iqr": snr_3c_iqr,
            "snr_3c_db_mean": snr_3c_mean,
            "distance_deg_median": ddeg_med,
            "distance_km_median": dkm_med,
            "distance_km_iqr": dkm_iqr,
            "distance_km_mean": dkm_mean,
            "magnitude_median": mag_med,
            "magnitude_iqr": mag_iqr,
            "magnitude_mean": mag_mean,
            "stalta_peak_z_median": stalta_med,
            "spectral_centroid_hz_median": spec_med,
            "rectilinearity_3c_median": rect_med,
        })

    inv_df = pd.DataFrame(inv_rows)

    # Build tidy E11_ittb_diagnostic.csv
    diag_rows: list[dict[str, Any]] = []

    def _add_diag(sec: str, ent: str, pnl: str, mdl: str, metric: str, val: float, comp: float, unit: str, note: str) -> None:
        diag_rows.append({
            "diagnostic_section": sec,
            "entity": ent,
            "panel": pnl,
            "model": mdl,
            "metric_name": metric,
            "value": val,
            "comparison_value": comp,
            "delta_value": val - comp if (np.isfinite(val) and np.isfinite(comp)) else float("nan"),
            "unit": unit,
            "note": note,
        })

    # Section 1: Pool, QC, eligibility & dense completeness: BR.ITTB vs Other 12 surviving stations
    ittb_inv = inv_df[inv_df["station_id"] == "BR.ITTB"].iloc[0]
    oth12_inv = inv_df[(inv_df["in_analysis_panel"]) & (inv_df["station_id"] != "BR.ITTB")]
    sgc2_inv = inv_df[inv_df["station_id"] == "BR.SGC2"].iloc[0]

    o12_raw = float(oth12_inv["raw_records"].sum())
    o12_qcfail = float(oth12_inv["qc_fail_records"].sum())
    o12_zv = float(oth12_inv["fail_zero_variance"].sum())
    o12_elig_cand = float(oth12_inv["elig_candidate_windows"].sum())
    o12_elig_exc = float(oth12_inv["elig_excluded_windows"].sum())
    o12_fix_rec = float(oth12_inv["fixed_records"].sum())
    o12_fix_win = float(oth12_inv["fixed_windows"].sum())
    o12_fix_w = float(oth12_inv["fixed_weight_share"].sum())
    o12_dense_inc = float(oth12_inv["dense_incomplete_records"].sum())

    _add_diag("qc_and_eligibility", "BR.ITTB_vs_other12_total", "BR_pool", "ALL", "raw_records", float(ittb_inv["raw_records"]), o12_raw, "records", "BR.SGC2 had 227 raw records (0 PASS: 182 missing_channel, 45 gaps_or_overlaps)")
    _add_diag("qc_and_eligibility", "BR.ITTB_vs_other12_pooled", "BR_pool", "ALL", "record_qc_fail_rate", float(ittb_inv["record_qc_fail_rate"]), o12_qcfail / o12_raw, "proportion", "84/218 FAIL at BR.ITTB (all zero_variance_channel) vs 36/5799 across other 12")
    _add_diag("qc_and_eligibility", "BR.ITTB_vs_other12_total", "BR_pool", "ALL", "fail_zero_variance_records", float(ittb_inv["fail_zero_variance"]), o12_zv, "records", "100% of zero_variance_channel failures across entire RSBR pool occur at BR.ITTB")
    _add_diag("qc_and_eligibility", "BR.ITTB_vs_other12_pooled", "BR_fixed", "ALL", "elig_candidate_windows", float(ittb_inv["elig_candidate_windows"]), o12_elig_cand, "windows", "268 candidate fixed windows at BR.ITTB vs 11473 across other 12")
    _add_diag("qc_and_eligibility", "BR.ITTB_vs_other12_pooled", "BR_fixed", "ALL", "elig_excluded_windows", float(ittb_inv["elig_excluded_windows"]), o12_elig_exc, "windows", "All 101 ineligible fixed windows in BR_fixed_eligibility belong to BR.ITTB")
    _add_diag("qc_and_eligibility", "BR.ITTB_vs_other12_pooled", "BR_fixed", "ALL", "elig_exclusion_rate", float(ittb_inv["elig_exclusion_rate"]), o12_elig_exc / o12_elig_cand, "proportion", "37.69% of BR.ITTB candidate windows excluded vs 0.00% across other 12")
    _add_diag("qc_and_eligibility", "BR.ITTB_vs_other12_total", "BR_fixed", "ALL", "surviving_fixed_records", float(ittb_inv["fixed_records"]), o12_fix_rec, "records", "85 surviving records at BR.ITTB out of 134 QC-PASS records (49 lost all windows)")
    _add_diag("qc_and_eligibility", "BR.ITTB_vs_other12_total", "BR_fixed", "ALL", "surviving_fixed_windows", float(ittb_inv["fixed_windows"]), o12_fix_win, "windows", "167 surviving windows at BR.ITTB (1.43% of 11640)")
    _add_diag("qc_and_eligibility", "BR.ITTB_vs_other12_total", "BR_fixed", "ALL", "fixed_weight_share", float(ittb_inv["fixed_weight_share"]), o12_fix_w, "weight_share", f"BR.ITTB carries {float(ittb_inv['fixed_weight_share'])*100:.2f}% of full-sample BR fixed event-equal weight")
    _add_diag("qc_and_eligibility", "BR.ITTB_vs_other12_total", "BR_dense", "ALL", "dense_incomplete_19_records", float(ittb_inv["dense_incomplete_records"]), o12_dense_inc, "records", "Both incomplete dense records (9 and 10 offsets instead of 19) belong to BR.ITTB")
    _add_diag("qc_and_eligibility", "BR.SGC2_fully_excluded", "BR_pool", "ALL", "raw_records_all_failed", float(sgc2_inv["raw_records"]), 0.0, "records", "182 missing_channel + 45 gaps_or_overlaps; 0 surviving records in analysis panels")

    # Section 2: Segment composition & physical waveform diagnostics (BR.ITTB retained vs Other 12 retained, AND BR.ITTB retained vs BR.ITTB excluded 101)
    ittb_wpd_ret = wpd_join[wpd_join["station_id"] == "BR.ITTB"]
    oth12_wpd_ret = wpd_join[wpd_join["station_id"] != "BR.ITTB"]
    ittb_elig_exc_ids = set(br_elig.loc[(br_elig["station"] == "ITTB") & (~br_elig["retained"]), "window_id"])
    ittb_wpd_exc = wpd[wpd["window_id"].isin(ittb_elig_exc_ids)]

    for seg_col, seg_name in [("fixed_within_W_L", "W_L"), ("fixed_within_W_I", "W_I"), ("fixed_within_W_T", "W_T")]:
        # Compare BR.ITTB within-station W_g vs full other-12 W_g
        oth_fix = br_fix[br_fix["station_id"] != "BR.ITTB"]
        w_oth = core.compute_event_equal_weights(oth_fix)
        seg_oth = core.assign_segments(oth_fix, "BR")
        code_idx = {"W_L": 0, "W_I": 1, "W_T": 2}[seg_name]
        _add_diag(
            "segment_composition", "BR.ITTB_vs_other12", "BR_fixed", "ALL", seg_name,
            float(ittb_inv[seg_col]), float(w_oth[seg_oth == code_idx].sum()), "weight_share",
            "Within-station event-equal segment mass at BR.ITTB vs recomputed 12-station pool"
        )

    for col, unit in [
        ("snr_z_db", "dB"),
        ("snr_3c_db", "dB"),
        ("distance_deg", "deg"),
        ("distance_km", "km"),
        ("magnitude", "mag"),
        ("stalta_peak_z", "ratio"),
        ("spectral_centroid_hz", "Hz"),
        ("rectilinearity_3c", "unitless"),
    ]:
        im, iiqr, imean = _med_iqr_mean(ittb_wpd_ret[col])
        om, oiqr, omean = _med_iqr_mean(oth12_wpd_ret[col])
        em, eiqr, emean = _med_iqr_mean(ittb_wpd_exc[col])
        _add_diag("physical_diagnostics", "BR.ITTB_retained_vs_other12_retained", "BR_fixed", "ALL", f"{col}_median", im, om, unit, f"ITTB IQR={iiqr:.3f} vs Other12 IQR={oiqr:.3f}")
        _add_diag("physical_diagnostics", "BR.ITTB_retained_vs_other12_retained", "BR_fixed", "ALL", f"{col}_mean", imean, omean, unit, f"n_ITTB={ittb_wpd_ret[col].notna().sum()}, n_other12={oth12_wpd_ret[col].notna().sum()}")
        _add_diag("physical_diagnostics", "BR.ITTB_retained_vs_ITTB_excluded101", "BR_fixed", "ALL", f"{col}_median", im, em, unit, f"ITTB excluded n_non_na={ittb_wpd_exc[col].notna().sum()}/101, IQR={eiqr:.3f}")

    # Section 3: Individual-station performance of BR.ITTB vs full-sample across models
    for pnl, loso_df in [("BR_fixed", loso_fix_df), ("BR_dense", loso_dense_df), ("BR_pairs", loso_pairs_df)]:
        delta_col = "Delta_drift_s" if pnl == "BR_pairs" else "Delta_MAE_s"
        a_col = "drift_MAE_A_s" if pnl == "BR_pairs" else "MAE_A_s"
        b_col = "drift_MAE_B_s" if pnl == "BR_pairs" else "MAE_B_s"
        full_sub = loso_df[loso_df["subset_type"] == "full"].set_index("model")
        drop_sub = loso_df[(loso_df["excluded_station"] == "BR.ITTB") & (loso_df["weighting_mode"] == "recomputed")].set_index("model")
        ind_sub = indiv_df[(indiv_df["panel"] == pnl) & (indiv_df["station_id"] == "BR.ITTB")].set_index("model")

        for m in full_sub.index:
            tier = str(full_sub.loc[m, "tier"])
            if tier == "baseline":
                if pnl != "BR_pairs" and m == "E1_fixed_center_15s":
                    _add_diag("drop_ittb_impact", "omit_BR.ITTB_vs_full", pnl, m, "E1_MAE_s",
                              float(drop_sub.loc[m, a_col]), float(full_sub.loc[m, a_col]), "s",
                              "Change in E1 constant baseline MAE when dropping BR.ITTB")
                    _add_diag("ittb_individual_vs_full", "BR.ITTB_alone_vs_full", pnl, m, "E1_MAE_s",
                              float(ind_sub.loc[m, "A_s"]), float(full_sub.loc[m, a_col]), "s",
                              "Single-station BR.ITTB E1 baseline MAE vs full-sample")
                continue
            _add_diag("drop_ittb_impact", "omit_BR.ITTB_vs_full", pnl, m, delta_col,
                      float(drop_sub.loc[m, delta_col]), float(full_sub.loc[m, delta_col]), "s",
                      f"Influence_ITTB = Delta_full - Delta^(-ITTB) = {float(drop_sub.loc[m, 'Influence_s']):+.6f} s")
            _add_diag("ittb_individual_vs_full", "BR.ITTB_alone_vs_full", pnl, m, delta_col,
                      float(ind_sub.loc[m, "Delta_s"]), float(full_sub.loc[m, delta_col]), "s",
                      f"BR.ITTB alone A={float(ind_sub.loc[m, 'A_s']):.4f} s, B={float(ind_sub.loc[m, 'B_s']):.4f} s")
            if pnl != "BR_pairs":
                _add_diag("drop_ittb_impact", "omit_BR.ITTB_vs_full", pnl, m, "p_star",
                          float(drop_sub.loc[m, "p_star"]), float(full_sub.loc[m, "p_star"]), "weight_share",
                          "Ranking transition threshold p* after dropping BR.ITTB vs full")
                _add_diag("drop_ittb_impact", "omit_BR.ITTB_vs_full", pnl, m, "MAE_A_minus_E1_center_s",
                          float(drop_sub.loc[m, "MAE_A_minus_E1_center_s"]), float(full_sub.loc[m, "MAE_A_minus_E1_center_s"]), "s",
                          "Strategy A margin vs E1_fixed_center_15s after dropping BR.ITTB vs full")

    return inv_df, pd.DataFrame(diag_rows)


def build_influence_ranking(
    loso_fix_df: pd.DataFrame,
    loso_dense_df: pd.DataFrame,
    loso_pairs_df: pd.DataFrame,
    indiv_df: pd.DataFrame,
    inv_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build E11_station_influence_ranking.csv across fixed, dense, and pairs."""
    inv_map = inv_df.set_index("station_id")
    rows: list[dict[str, Any]] = []

    for pnl, df, delta_col, wshare_col in [
        ("BR_fixed", loso_fix_df, "Delta_MAE_s", "fixed_weight_share"),
        ("BR_dense", loso_dense_df, "Delta_MAE_s", "dense_weight_share"),
        ("BR_pairs", loso_pairs_df, "Delta_drift_s", "pairs_weight_share"),
    ]:
        models = [m for m in df["model"].unique() if df.loc[df["model"] == m, "tier"].iloc[0] != "baseline"]
        ind_p = indiv_df[indiv_df["panel"] == pnl].set_index(["model", "station_id"])
        for m in models:
            sub_rec = df[(df["model"] == m) & (df["weighting_mode"] == "recomputed")].copy()
            sub_ren = df[(df["model"] == m) & (df["weighting_mode"] == "fixed_renormalized")].set_index("excluded_station")
            sub_rec["abs_inf"] = sub_rec["Influence_s"].abs()
            sub_rec = sub_rec.sort_values("abs_inf", ascending=False).reset_index(drop=True)
            for rank_idx, r in sub_rec.iterrows():
                st = r["excluded_station"]
                ren_inf = float(sub_ren.loc[st, "Influence_s"])
                ind_row = ind_p.loc[(m, st)]
                rows.append({
                    "panel": pnl,
                    "model": m,
                    "tier": r["tier"],
                    "excluded_station": st,
                    "rank_by_abs_Influence": int(rank_idx + 1),
                    "Delta_full_s": float(r["Delta_full_s"]),
                    "Delta_loso_recomputed_s": float(r[delta_col]),
                    "Influence_recomputed_s": float(r["Influence_s"]),
                    "abs_Influence_recomputed_s": float(r["abs_inf"]),
                    "Influence_fixed_renorm_s": ren_inf,
                    "Influence_recomp_minus_renorm_s": float(r["Influence_s"]) - ren_inf,
                    "Influence_hit_500ms": float(r["Influence_hit_500ms"]),
                    "Influence_p_star": float(r["Influence_p_star"]) if "Influence_p_star" in r else float("nan"),
                    "full_weight_share": float(inv_map.loc[st, wshare_col]),
                    "sole_events_lost": int(inv_map.loc[st, "fixed_sole_events"]) if pnl == "BR_fixed" else int(df.loc[(df["model"] == m) & (df["subset_type"] == "full"), "events"].iloc[0] - r["events"]),
                    "individual_station_Delta_s": float(ind_row["Delta_s"]),
                    "individual_minus_full_Delta_s": float(ind_row["Delta_s"]) - float(r["Delta_full_s"]),
                })
    return pd.DataFrame(rows)


def cross_check_references(
    paths: dict[str, Path],
    loso_fix_df: pd.DataFrame,
    loso_dense_df: pd.DataFrame,
    loso_pairs_df: pd.DataFrame,
    br_dense: pd.DataFrame,
    dense_errs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Exact numerical cross-check against paired.csv and BR_robustness.csv."""
    paired = pd.read_csv(paths["paired_ref"])
    rob = pd.read_csv(paths["BR_robustness_ref"])

    # 1. Cross-check full-sample BR and BR_dense against paired.csv
    paired_diffs: list[float] = []
    paired_matched = 0
    for pnl_ref, df_out in [("BR", loso_fix_df), ("BR_dense", loso_dense_df)]:
        ref_sub = paired[(paired["panel"] == pnl_ref) & (paired["position_s"] == "all") & (paired["seed"] == "pooled")]
        full_out = df_out[df_out["subset_type"] == "full"].set_index("model")
        for _, rr in ref_sub.iterrows():
            m = core.model_label(str(rr["variant"]), int(rr["epoch_budget"]))
            ro = full_out.loc[m]
            for c_ref, c_out in [
                ("A_MAE_s", "MAE_A_s"),
                ("B_MAE_s", "MAE_B_s"),
                ("B_minus_A_MAE_s", "Delta_MAE_s"),
                ("A_MedAE_s", "MedAE_A_s"),
                ("B_MedAE_s", "MedAE_B_s"),
                ("A_Q95_s", "Q95_A_s"),
                ("B_Q95_s", "Q95_B_s"),
                ("A_hit_500ms", "hit_500ms_A"),
                ("B_hit_500ms", "hit_500ms_B"),
                ("ci_low_s", "boot_Delta_MAE_ci_low_s"),
                ("ci_high_s", "boot_Delta_MAE_ci_high_s"),
            ]:
                d = abs(float(rr[c_ref]) - float(ro[c_out]))
                paired_diffs.append(d)
                core.require(d < 1e-11, f"paired.csv mismatch {pnl_ref} {m} {c_ref}: ref={rr[c_ref]} vs out={ro[c_out]}")
            paired_matched += 1

    # 2. Cross-check ALL 173 rows of BR_robustness.csv
    rob_diffs: list[float] = []
    rob_matched_by_panel = {"BR_fixed": 0, "BR_dense": 0, "BR_pairs": 0}
    rob_max_diff_by_panel = {"BR_fixed": 0.0, "BR_dense": 0.0, "BR_pairs": 0.0}

    fix_idx = loso_fix_df[loso_fix_df["weighting_mode"] == "recomputed"].set_index(["excluded_station", "model"])
    den_idx = loso_dense_df[loso_dense_df["weighting_mode"] == "recomputed"].set_index(["excluded_station", "model"])
    pair_idx = loso_pairs_df[loso_pairs_df["weighting_mode"] == "recomputed"].set_index(["excluded_station", "model"])

    # Also compute complete_19_offsets (1,984 records) for Z40 dense to cross-check those 4 rows
    rec_cnt = br_dense.groupby("record_id")["window_id"].transform("size")
    c19_mask = rec_cnt == 19
    c19_idx = np.flatnonzero(c19_mask.to_numpy())
    c19_df = br_dense.iloc[c19_idx]
    w_c19 = core.compute_event_equal_weights(c19_df)
    seg_c19 = core.assign_segments(c19_df, "BR_dense")
    z40_c19_seg = core.compute_segment_contributions(
        c19_df, dense_errs["Z40"]["err_A_ns"][c19_idx], dense_errs["Z40"]["err_B_ns"][c19_idx], w_c19, seg_c19
    )

    for _, rr in rob.iterrows():
        test = str(rr["test"])
        pnl = str(rr["panel"])
        scope = str(rr["scope"])
        m = core.model_label(str(rr["model"]), int(rr["budget"]))

        if test == "complete_19_offsets":
            if scope == "all":
                oa, ob, od = z40_c19_seg["_total"]["MAE_A_s"], z40_c19_seg["_total"]["MAE_B_s"], z40_c19_seg["_total"]["Delta_s"]
            else:
                oa, ob, od = z40_c19_seg[scope]["cond_MAE_A_s"], z40_c19_seg[scope]["cond_MAE_B_s"], z40_c19_seg[scope]["cond_Delta_s"]
            d = max(abs(oa - rr["A_s"]), abs(ob - rr["B_s"]), abs(od - rr["B_minus_A_s"]))
            core.require(d < 1e-11, f"BR_robustness complete_19_offsets mismatch {scope}: diff={d}")
            rob_diffs.append(d)
            rob_matched_by_panel["BR_dense"] += 1
            rob_max_diff_by_panel["BR_dense"] = max(rob_max_diff_by_panel["BR_dense"], d)
            continue

        st = str(rr["excluded_station"])
        if pnl == "fixed":
            ro = fix_idx.loc[(st, m)]
            if scope == "all":
                oa, ob, od = float(ro["MAE_A_s"]), float(ro["MAE_B_s"]), float(ro["Delta_MAE_s"])
            else:
                sc_code = {"leading": "L", "interior": "I", "trailing": "T"}[scope]
                oa = float(ro[f"cond_MAE_A_{sc_code}_s"])
                ob = float(ro[f"cond_MAE_B_{sc_code}_s"])
                od = float(ro[f"cond_Delta_{sc_code}_s"])
            key = "BR_fixed"
        elif pnl == "dense":
            ro = den_idx.loc[(st, m)]
            if scope == "all":
                oa, ob, od = float(ro["MAE_A_s"]), float(ro["MAE_B_s"]), float(ro["Delta_MAE_s"])
            else:
                sc_code = {"leading": "L", "interior": "I", "trailing": "T"}[scope]
                oa = float(ro[f"cond_MAE_A_{sc_code}_s"])
                ob = float(ro[f"cond_MAE_B_{sc_code}_s"])
                od = float(ro[f"cond_Delta_{sc_code}_s"])
            key = "BR_dense"
        elif pnl == "pair":
            ro = pair_idx.loc[(st, m)]
            oa, ob, od = float(ro["drift_MAE_A_s"]), float(ro["drift_MAE_B_s"]), float(ro["Delta_drift_s"])
            key = "BR_pairs"
        else:
            raise ValueError(f"Unexpected BR_robustness panel: {pnl}")

        d = max(abs(oa - rr["A_s"]), abs(ob - rr["B_s"]), abs(od - rr["B_minus_A_s"]))
        core.require(d < 1e-11, f"BR_robustness mismatch {pnl} {scope} {st} {m}: diff={d}")
        rob_diffs.append(d)
        rob_matched_by_panel[key] += 1
        rob_max_diff_by_panel[key] = max(rob_max_diff_by_panel[key], d)

    core.require(len(rob_diffs) == len(rob), f"Not all BR_robustness rows checked: {len(rob_diffs)}/{len(rob)}")
    return {
        "paired_rows_matched": paired_matched,
        "paired_max_abs_diff": max(paired_diffs),
        "br_robustness_rows_matched": len(rob_diffs),
        "br_robustness_total_rows": len(rob),
        "br_robustness_max_abs_diff": max(rob_diffs),
        "br_robustness_matched_by_panel": rob_matched_by_panel,
        "br_robustness_max_diff_by_panel": rob_max_diff_by_panel,
    }


def build_robustness_summary(
    loso_fix_df: pd.DataFrame,
    loso_dense_df: pd.DataFrame,
    loso_pairs_df: pd.DataFrame,
    per_seed_df: pd.DataFrame,
    xcheck: dict[str, Any],
) -> pd.DataFrame:
    """Build E11_robustness_summary.csv across panels, weighting modes, and models."""
    rows: list[dict[str, Any]] = []
    for pnl, df, is_pair in [
        ("BR_fixed", loso_fix_df, False),
        ("BR_dense", loso_dense_df, False),
        ("BR_pairs", loso_pairs_df, True),
    ]:
        a_col = "drift_MAE_A_s" if is_pair else "MAE_A_s"
        b_col = "drift_MAE_B_s" if is_pair else "MAE_B_s"
        d_col = "Delta_drift_s" if is_pair else "Delta_MAE_s"
        med_col = "Delta_drift_MedAE_s" if is_pair else "Delta_MedAE_s"
        ci_lo_col = "boot_Delta_drift_ci_low_s" if is_pair else "boot_Delta_MAE_ci_low_s"
        ci_hi_col = "boot_Delta_drift_ci_high_s" if is_pair else "boot_Delta_MAE_ci_high_s"

        models = [m for m in df["model"].unique() if df.loc[df["model"] == m, "tier"].iloc[0] != "baseline"]
        for m in models:
            full_row = df[(df["model"] == m) & (df["subset_type"] == "full")].iloc[0]
            recomp = df[(df["model"] == m) & (df["weighting_mode"] == "recomputed")].set_index("excluded_station")
            renorm = df[(df["model"] == m) & (df["weighting_mode"] == "fixed_renormalized")].set_index("excluded_station")
            max_mode_diff = float(np.abs(recomp[d_col] - renorm[d_col]).max())

            for w_mode, sub in [("recomputed", recomp.reset_index()), ("fixed_renormalized", renorm.reset_index())]:
                d_vals = sub[d_col].to_numpy(np.float64)
                min_i = int(np.argmin(d_vals))
                max_i = int(np.argmax(d_vals))
                inf_abs = sub["Influence_s"].abs().to_numpy(np.float64)
                max_inf_i = int(np.argmax(inf_abs))

                ps_sub = per_seed_df[
                    (per_seed_df["panel"] == pnl)
                    & (per_seed_df["model"] == m)
                    & (per_seed_df["weighting_mode"] == w_mode)
                ]
                seed_revs = int(ps_sub["sign_reversed_vs_full"].sum())
                seed_favors_a = int(ps_sub["favors_A"].sum())

                ci_excl_0 = int(((sub[ci_lo_col] > 0.0) | (sub[ci_hi_col] < 0.0)).sum())
                row = {
                    "panel": pnl,
                    "weighting_mode": w_mode,
                    "model": m,
                    "tier": str(full_row["tier"]),
                    "full_A_s": float(full_row[a_col]),
                    "full_B_s": float(full_row[b_col]),
                    "full_Delta_s": float(full_row[d_col]),
                    "full_boot_ci_low_s": float(full_row[ci_lo_col]),
                    "full_boot_ci_high_s": float(full_row[ci_hi_col]),
                    "loso_Delta_min_s": float(d_vals[min_i]),
                    "loso_Delta_min_station": str(sub.iloc[min_i]["excluded_station"]),
                    "loso_Delta_median_s": float(np.median(d_vals)),
                    "loso_Delta_max_s": float(d_vals[max_i]),
                    "loso_Delta_max_station": str(sub.iloc[max_i]["excluded_station"]),
                    "loso_Delta_span_s": float(d_vals[max_i] - d_vals[min_i]),
                    "loso_MedAE_Delta_min_s": float(sub[med_col].min()),
                    "loso_MedAE_Delta_max_s": float(sub[med_col].max()),
                    "loso_hit500_Delta_min": float(sub["Delta_hit_500ms"].min()),
                    "loso_hit500_Delta_max": float(sub["Delta_hit_500ms"].max()),
                    "loso_gross1_Delta_min": float(sub["Delta_gross_gt1"].min()),
                    "loso_gross1_Delta_max": float(sub["Delta_gross_gt1"].max()),
                    "loso_gross2_Delta_min": float(sub["Delta_gross_gt2"].min()),
                    "loso_gross2_Delta_max": float(sub["Delta_gross_gt2"].max()),
                    "n_sign_reversals_of_13": int(sub["sign_reversed"].sum()),
                    "n_boot_ci_excludes_zero_of_13": ci_excl_0,
                    "max_abs_Influence_s": float(inf_abs[max_inf_i]),
                    "max_Influence_signed_s": float(sub.iloc[max_inf_i]["Influence_s"]),
                    "max_Influence_station": str(sub.iloc[max_inf_i]["excluded_station"]),
                    "max_abs_diff_recomp_vs_renorm_s": max_mode_diff,
                    "per_seed_sign_reversals_of_39": seed_revs,
                    "per_seed_favors_A_of_39": seed_favors_a,
                    "ref_xcheck_panel_rows": int(xcheck["br_robustness_matched_by_panel"][pnl]),
                    "ref_xcheck_panel_max_diff_s": float(xcheck["br_robustness_max_diff_by_panel"][pnl]),
                }
                if not is_pair:
                    pvals = sub["p_star"].dropna().to_numpy(np.float64)
                    mvals = sub["margin_p_star_minus_WT"].dropna().to_numpy(np.float64)
                    row.update({
                        "full_p_star": float(full_row["p_star"]),
                        "full_W_T": float(full_row["W_T"]),
                        "full_margin_p_star_minus_WT": float(full_row["margin_p_star_minus_WT"]),
                        "loso_p_star_valid_of_13": int(len(pvals)),
                        "loso_p_star_min": float(pvals.min()) if len(pvals) else float("nan"),
                        "loso_p_star_median": float(np.median(pvals)) if len(pvals) else float("nan"),
                        "loso_p_star_max": float(pvals.max()) if len(pvals) else float("nan"),
                        "loso_margin_min": float(mvals.min()) if len(mvals) else float("nan"),
                        "loso_margin_max": float(mvals.max()) if len(mvals) else float("nan"),
                        "full_MAE_A_minus_E1_center_s": float(full_row["MAE_A_minus_E1_center_s"]),
                        "full_MAE_B_minus_E1_center_s": float(full_row["MAE_B_minus_E1_center_s"]),
                        "loso_MAE_A_minus_E1_center_min_s": float(sub["MAE_A_minus_E1_center_s"].min()),
                        "loso_MAE_A_minus_E1_center_max_s": float(sub["MAE_A_minus_E1_center_s"].max()),
                        "loso_MAE_B_minus_E1_center_min_s": float(sub["MAE_B_minus_E1_center_s"].min()),
                        "loso_MAE_B_minus_E1_center_max_s": float(sub["MAE_B_minus_E1_center_s"].max()),
                        "n_A_beats_E1_center_of_13": int((sub["MAE_A_minus_E1_center_s"] < 0.0).sum()),
                        "n_B_beats_E1_center_of_13": int((sub["MAE_B_minus_E1_center_s"] < 0.0).sum()),
                    })
                rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path(os.environ.get("E11_OUT_DIR", "<HPC_PROJECTS_ROOT>/JEPA_ESIN_E9_E11_20261220/out_e11"))
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = int(os.environ.get("E11_WORKERS", "20"))

    paths = core.resolve_paths("auto")
    print(f"[E11] mode={paths['mode']} out_dir={out_dir} workers={workers}", flush=True)

    # 1. Load datasets
    br_fix = core.load_panel_dataframe("BR", paths)
    br_dense = core.load_panel_dataframe("BR_dense", paths)
    br_pairs = pd.read_parquet(paths["BR_pairs"]).reset_index(drop=True)
    br_rec = pd.read_parquet(paths["BR_records"])
    br_elig = pd.read_parquet(paths["BR_fixed_eligibility"])
    wpd = pd.read_csv(paths["BR_waveform_diagnostics"], sep="\t", compression="gzip")

    print(f"[E11] Loaded BR_fixed={len(br_fix)} BR_dense={len(br_dense)} BR_pairs={len(br_pairs)}", flush=True)

    # 2. Load exact EXP-115 BR resampling matrices (verified SHA-256 against draws.json)
    matrices, (ev_lkp, st_lkp) = core.load_resampling_matrices("BR", br_fix, paths)
    ev_mat, _ = matrices
    print(f"[E11] Verified BR resampling matrices: ev={ev_mat.shape}, st={matrices[1].shape}", flush=True)

    # 3. Compute paired window & pair errors (including PhaseNet_dynamic on BR_fixed, BR_dense, AND BR_pairs)
    fix_errs = core.compute_paired_window_errors(br_fix, "BR", paths, include_supplementary=True, include_phasenet=True)
    dense_errs = core.compute_paired_window_errors(br_dense, "BR_dense", paths, include_supplementary=True, include_phasenet=True)
    pair_errs, pair_formula_checks = compute_pair_errors(br_pairs, br_fix, paths)
    core.require("PhaseNet_dynamic" in fix_errs, "PhaseNet_dynamic missing from BR_fixed")
    core.require("PhaseNet_dynamic" in dense_errs, "PhaseNet_dynamic missing from BR_dense")
    core.require("PhaseNet_dynamic" in pair_errs, "PhaseNet_dynamic missing from BR_pairs")
    core.require("PhaseNet_static" in fix_errs and "PhaseNet_static" in pair_errs, "PhaseNet_static missing from BR_fixed/BR_pairs")
    print(f"[E11] Models loaded: BR_fixed={list(fix_errs.keys())}, BR_dense={list(dense_errs.keys())}, BR_pairs={list(pair_errs.keys())}", flush=True)
    print(f"[E11] Pair formula CZ40 verification (all 0 ns): {pair_formula_checks}", flush=True)

    # 4. Run LOSO across BR fixed, BR dense, and BR pairs
    t1 = time.perf_counter()
    fix_rows, fix_seed_rows = run_window_panel_loso("BR_fixed", "BR", br_fix, fix_errs, matrices, ev_lkp, st_lkp, workers=workers)
    print(f"[E11] BR_fixed LOSO done in {time.perf_counter() - t1:.2f}s ({len(fix_rows)} rows)", flush=True)

    t2 = time.perf_counter()
    dense_rows, dense_seed_rows = run_window_panel_loso("BR_dense", "BR_dense", br_dense, dense_errs, matrices, ev_lkp, st_lkp, workers=workers)
    print(f"[E11] BR_dense LOSO done in {time.perf_counter() - t2:.2f}s ({len(dense_rows)} rows)", flush=True)

    t3 = time.perf_counter()
    pair_rows, pair_seed_rows = run_pairs_loso(br_pairs, pair_errs, matrices, ev_lkp, st_lkp, workers=workers)
    print(f"[E11] BR_pairs LOSO done in {time.perf_counter() - t3:.2f}s ({len(pair_rows)} rows)", flush=True)

    loso_fix_df = pd.DataFrame(fix_rows)
    loso_dense_df = pd.DataFrame(dense_rows)
    loso_pairs_df = pd.DataFrame(pair_rows)
    per_seed_df = pd.DataFrame(fix_seed_rows + dense_seed_rows + pair_seed_rows)

    # 5. Cross-check against paired.csv & ALL 173 rows of BR_robustness.csv
    xcheck = cross_check_references(paths, loso_fix_df, loso_dense_df, loso_pairs_df, br_dense, dense_errs)
    print(f"[E11] Reference cross-check PASSED: {json.dumps(xcheck)}", flush=True)

    # 6. Individual-station descriptive table (strictly separate, within-station event-only bootstrap)
    t4 = time.perf_counter()
    indiv_rows = run_individual_station_table(
        br_fix, fix_errs, br_dense, dense_errs, br_pairs, pair_errs, ev_mat, ev_lkp, workers=min(workers, 12)
    )
    indiv_df = pd.DataFrame(indiv_rows)
    print(f"[E11] Individual-station table done in {time.perf_counter() - t4:.2f}s ({len(indiv_df)} rows)", flush=True)

    # 7. Station inventory, BR.ITTB diagnostic, influence ranking, robustness summary
    inv_df, ittb_df = build_station_inventory_and_ittb_audit(
        br_rec, br_elig, wpd, br_fix, br_dense, br_pairs,
        loso_fix_df, loso_dense_df, loso_pairs_df, indiv_df
    )
    inf_df = build_influence_ranking(loso_fix_df, loso_dense_df, loso_pairs_df, indiv_df, inv_df)
    sum_df = build_robustness_summary(loso_fix_df, loso_dense_df, loso_pairs_df, per_seed_df, xcheck)

    # 8. Save all 9 required CSV deliverables
    outputs = {
        "E11_br_station_inventory.csv": inv_df,
        "E11_loso_fixed_grid.csv": loso_fix_df,
        "E11_loso_dense_shift.csv": loso_dense_df,
        "E11_loso_overlapping_pairs.csv": loso_pairs_df,
        "E11_loso_per_seed.csv": per_seed_df,
        "E11_individual_station_performance.csv": indiv_df,
        "E11_station_influence_ranking.csv": inf_df,
        "E11_ittb_diagnostic.csv": ittb_df,
        "E11_robustness_summary.csv": sum_df,
    }
    sha_manifest: dict[str, dict[str, Any]] = {}
    for fname, df_out in outputs.items():
        fpath = out_dir / fname
        df_out.to_csv(fpath, index=False)
        sha_manifest[fname] = {
            "rows": int(len(df_out)),
            "cols": int(len(df_out.columns)),
            "sha256": core.sha256_file(fpath),
        }
        print(f"[E11] Wrote {fname}: {len(df_out)} rows x {len(df_out.columns)} cols", flush=True)

    receipt = {
        "experiment": "E11",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "models_by_panel": {
            "BR_fixed": list(fix_errs.keys()),
            "BR_dense": list(dense_errs.keys()),
            "BR_pairs": list(pair_errs.keys()),
        },
        "pair_formula_checks_max_abs_diff_ns": pair_formula_checks,
        "reference_cross_check": xcheck,
        "csv_manifest": sha_manifest,
        "dynamic_phasenet_e5_status": "included_from_readonly_e5_outputs",
        "dynamic_phasenet_e5_provenance": (
            "Read-only E5 predictions (restricted_A selection, restricted [7, 2993] decoder, "
            "exact 36/36 MAE match vs E5_per_seed_results.csv within 2.67e-15 s; "
            "E5_verification.json reports status COMPLETE_WITH_TRAINING_REPLAY_DISCREPANCY "
            "with training_epoch1_bitwise=False)."
        ),
    }
    (out_dir / "e11_verification_summary.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[E11] ALL DONE in {receipt['elapsed_s']}s", flush=True)


if __name__ == "__main__":
    main()
