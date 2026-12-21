"""Experiment E10: Matched Interior-Window Evaluation (CRLBD Restricted vs Expanded).

Runs on hpc via SLURM comp partition using the unified core library:
  <HPC_PROJECTS_ROOT>/JEPA_ESIN_E9_E11_20261220/lib/esin_e9_e11_core.py

Generates all 10 required CSV deliverables in --out-dir and verifies every
statistical invariant (exact 1-to-1 pairing, exact additive decomposition,
exact agreement with core.matched_record_rule_contrast and EXP-115 paired.csv,
in-draw bin-weight renormalization bootstrap, exact nonlinear weighted quantiles).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd


LIB_CANDIDATES = [
    Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_E9_E11_20261220/lib"),
    Path(__file__).resolve().parent.parent / "lib",
]
for _p in LIB_CANDIDATES:
    if _p.exists():
        sys.path.insert(0, str(_p))
        break

import esin_e9_e11_core as core  # noqa: E402


MODEL_ORDER = ["C40", "CZ40", "Z40", "PhaseNet_static", "PhaseNet_dynamic", "C20", "CZ20", "Z20"]
CI_TYPE_LABEL = "exploratory_descriptive_95pct_crossed_bootstrap"


def detailed_boot_summary(samples: np.ndarray, point_est: float) -> dict[str, float]:
    """Extended summary of 10,000 crossed bootstrap draws."""
    base = core.summarize_bootstrap_draws(samples)
    valid = samples[np.isfinite(samples)]
    if len(valid) > 0:
        qs = np.quantile(valid, [0.025, 0.05, 0.25, 0.50, 0.75, 0.95, 0.975], method="linear")
        p025, p05, p25, p50, p75, p95, p975 = [float(x) for x in qs]
    else:
        p025 = p05 = p25 = p50 = p75 = p95 = p975 = float("nan")
    return {
        "point_est": float(point_est),
        "boot_mean": base["boot_mean"],
        "boot_sd": base["boot_sd"],
        "p025": p025,
        "p05": p05,
        "p25": p25,
        "p50": p50,
        "p75": p75,
        "p95": p95,
        "p975": p975,
        "ci_low": base["ci_low"],
        "ci_high": base["ci_high"],
        "valid_draws": int(base["valid_draws"]),
        "inestimable_draws": int(base["inestimable_draws"]),
        "prop_lt_0": base["prop_lt_0"],
        "prop_gt_0": base["prop_gt_0"],
    }


def extract_metric_vectors(err: dict[str, Any]) -> dict[str, np.ndarray]:
    """Return per-window (N,) float64 metric vectors (pooled and per-seed)."""
    ea = err["err_A_ns"]  # (N, 3)
    eb = err["err_B_ns"]  # (N, 3)
    ea_s = ea.astype(np.float64) / core.SECOND
    eb_s = eb.astype(np.float64) / core.SECOND
    diff_s = eb_s - ea_s

    hit500_a = (ea <= core.SECOND // 2).astype(np.float64)
    hit500_b = (eb <= core.SECOND // 2).astype(np.float64)
    hit1000_a = (ea <= core.SECOND).astype(np.float64)
    hit1000_b = (eb <= core.SECOND).astype(np.float64)
    gross1_a = (ea > core.SECOND).astype(np.float64)
    gross1_b = (eb > core.SECOND).astype(np.float64)
    gross2_a = (ea > 2 * core.SECOND).astype(np.float64)
    gross2_b = (eb > 2 * core.SECOND).astype(np.float64)

    out: dict[str, np.ndarray] = {
        "d_pooled": diff_s.mean(axis=1),
        "d_hit500_pooled": (hit500_b - hit500_a).mean(axis=1),
        "d_hit1000_pooled": (hit1000_b - hit1000_a).mean(axis=1),
        "d_gross1_pooled": (gross1_b - gross1_a).mean(axis=1),
        "d_gross2_pooled": (gross2_b - gross2_a).mean(axis=1),
    }
    for s_idx, seed in enumerate(core.SEEDS):
        out[f"d_s{seed}"] = diff_s[:, s_idx]
        out[f"d_hit500_s{seed}"] = hit500_b[:, s_idx] - hit500_a[:, s_idx]
        out[f"d_hit1000_s{seed}"] = hit1000_b[:, s_idx] - hit1000_a[:, s_idx]
        out[f"d_gross1_s{seed}"] = gross1_b[:, s_idx] - gross1_a[:, s_idx]
        out[f"d_gross2_s{seed}"] = gross2_b[:, s_idx] - gross2_a[:, s_idx]
    return out


def bootstrap_standardized_bins(
    ev_int: np.ndarray,
    st_int: np.ndarray,
    matrices: tuple[np.ndarray, np.ndarray],
    w_int: np.ndarray,
    bins_R: np.ndarray,
    bins_E: np.ndarray,
    values_R: np.ndarray,
    values_E: np.ndarray,
    q_uniform_vec: np.ndarray,
    q_avg_vec: np.ndarray,
    workers: int = 24,
    block_size: int = 64,
) -> dict[str, Any]:
    """Exact 10,000-draw crossed bootstrap with in-draw bin-weight renormalization.

    Inside every draw b:
      - Computes W_{R,k}*(b) and W_{E,k}*(b) for all 12 bins k=0..11.
      - If ANY bin has W_{R,k}*(b) == 0 or W_{E,k}*(b) == 0, marks draw b as NaN
        (inestimable) and tracks exact count; never silently drops or extrapolates.
      - Computes standardized Delta_R*(b), Delta_E*(b), I_std*(b) = Delta_E*(b) - Delta_R*(b)
        for:
          1. uniform_12bin: fixed q_k = 1/12 with in-draw renormalized W_{R,k}*(b), W_{E,k}*(b)
          2. average_empirical_12bin: fixed target q_avg_k with in-draw renormalized W_{R,k}*(b), W_{E,k}*(b)
          3. average_empirical_12bin_drawq (sensitivity check): draw-varying q_k*(b) = 0.5*(Wtilde_R*(b)+Wtilde_E*(b))
    """
    ev_mat, st_mat = matrices
    vR = np.asarray(values_R, dtype=np.float64)
    vE = np.asarray(values_E, dtype=np.float64)
    n_cols = vR.shape[1]
    core.require(vE.shape == vR.shape, "values_R and values_E shape mismatch")

    # Pre-split indices and weighted coefficient matrices per bin for speed
    bin_data_R = []
    bin_data_E = []
    for k in range(12):
        idx_r = np.flatnonzero(bins_R == k)
        idx_e = np.flatnonzero(bins_E == k)
        w_r = w_int[idx_r]
        w_e = w_int[idx_e]
        bin_data_R.append((ev_int[idx_r], st_int[idx_r], np.column_stack((w_r, w_r[:, None] * vR[idx_r]))))
        bin_data_E.append((ev_int[idx_e], st_int[idx_e], np.column_stack((w_e, w_e[:, None] * vE[idx_e]))))

    def _run_block(start: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        stop = min(start + block_size, core.DRAWS)
        B = stop - start
        ev_b = ev_mat[start:stop]
        st_b = st_mat[start:stop]

        W_R_bins = np.empty((B, 12), dtype=np.float64)
        W_E_bins = np.empty((B, 12), dtype=np.float64)
        mean_R_bins = np.empty((B, 12, n_cols), dtype=np.float64)
        mean_E_bins = np.empty((B, 12, n_cols), dtype=np.float64)

        for k in range(12):
            er, sr, cr = bin_data_R[k]
            fr = ev_b[:, er].astype(np.float64) * st_b[:, sr]
            tr = fr @ cr
            wr = tr[:, 0]
            W_R_bins[:, k] = wr
            mean_R_bins[:, k, :] = np.divide(
                tr[:, 1:], wr[:, None],
                out=np.full((B, n_cols), np.nan, dtype=np.float64),
                where=wr[:, None] > 0.0,
            )

            ee, se, ce = bin_data_E[k]
            fe = ev_b[:, ee].astype(np.float64) * st_b[:, se]
            te = fe @ ce
            we = te[:, 0]
            W_E_bins[:, k] = we
            mean_E_bins[:, k, :] = np.divide(
                te[:, 1:], we[:, None],
                out=np.full((B, n_cols), np.nan, dtype=np.float64),
                where=we[:, None] > 0.0,
            )

        valid_mask = np.all(W_R_bins > 0.0, axis=1) & np.all(W_E_bins > 0.0, axis=1)

        # uniform_12bin
        dR_unif = np.einsum("k,bkm->bm", q_uniform_vec, mean_R_bins)
        dE_unif = np.einsum("k,bkm->bm", q_uniform_vec, mean_E_bins)
        dR_unif[~valid_mask] = np.nan
        dE_unif[~valid_mask] = np.nan

        # average_empirical_12bin (fixed empirical target q_avg, in-draw renormalized W_{R,k}*, W_{E,k}*)
        dR_avg = np.einsum("k,bkm->bm", q_avg_vec, mean_R_bins)
        dE_avg = np.einsum("k,bkm->bm", q_avg_vec, mean_E_bins)
        dR_avg[~valid_mask] = np.nan
        dE_avg[~valid_mask] = np.nan

        # sensitivity: draw-varying q_avg*(b)
        W_R_tot = W_R_bins.sum(axis=1, keepdims=True)
        W_E_tot = W_E_bins.sum(axis=1, keepdims=True)
        q_draw = 0.5 * (
            np.divide(W_R_bins, W_R_tot, out=np.zeros_like(W_R_bins), where=W_R_tot > 0.0)
            + np.divide(W_E_bins, W_E_tot, out=np.zeros_like(W_E_bins), where=W_E_tot > 0.0)
        )
        dR_avg_dq = np.einsum("bk,bkm->bm", q_draw, mean_R_bins)
        dE_avg_dq = np.einsum("bk,bkm->bm", q_draw, mean_E_bins)
        dR_avg_dq[~valid_mask] = np.nan
        dE_avg_dq[~valid_mask] = np.nan

        return dR_unif, dE_unif, dR_avg, dE_avg, dR_avg_dq, dE_avg_dq, valid_mask

    starts = list(range(0, core.DRAWS, block_size))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        chunks = list(ex.map(_run_block, starts))

    dR_unif = np.concatenate([c[0] for c in chunks], axis=0)
    dE_unif = np.concatenate([c[1] for c in chunks], axis=0)
    dR_avg = np.concatenate([c[2] for c in chunks], axis=0)
    dE_avg = np.concatenate([c[3] for c in chunks], axis=0)
    dR_avg_dq = np.concatenate([c[4] for c in chunks], axis=0)
    dE_avg_dq = np.concatenate([c[5] for c in chunks], axis=0)
    valid_mask = np.concatenate([c[6] for c in chunks], axis=0)

    return {
        "uniform_12bin": {"R": dR_unif, "E": dE_unif, "I": dE_unif - dR_unif},
        "average_empirical_12bin": {"R": dR_avg, "E": dE_avg, "I": dE_avg - dR_avg},
        "average_empirical_12bin_drawq": {"R": dR_avg_dq, "E": dE_avg_dq, "I": dE_avg_dq - dR_avg_dq},
        "valid_draws": int(valid_mask.sum()),
        "inestimable_draws": int((~valid_mask).sum()),
    }


def main() -> None:
    t0 = time.time()
    parser = argparse.ArgumentParser(description="Run Experiment E10 (Matched Interior-Window Evaluation).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_E9_E11_20261220/out_e10"),
        help="Output directory for E10 CSV deliverables.",
    )
    parser.add_argument("--workers", type=int, default=24, help="ThreadPoolExecutor worker count.")
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = args.workers

    paths = core.resolve_paths("auto")
    print(f"[E10] Mode={paths['mode']}, workers={workers}, out_dir={out_dir}", flush=True)

    # 1. Load CRLBD_A (Restricted, R) and CRLBD_B (Expanded, E)
    df_R = core.load_panel_dataframe("CRLBD_A", paths)
    df_E = core.load_panel_dataframe("CRLBD_B", paths)

    # Exact 1-to-1 pairing assertions
    core.require(len(df_R) == 7979 and len(df_E) == 7979, f"Unexpected row counts: {len(df_R)}, {len(df_E)}")
    for col in ("record_id", "event_id", "station_id", "reference_P_ns", "trace_start_ns"):
        if col in df_R.columns and col in df_E.columns:
            np.testing.assert_array_equal(df_R[col].to_numpy(), df_E[col].to_numpy())
    w_R_all = core.compute_event_equal_weights(df_R)
    w_E_all = core.compute_event_equal_weights(df_E)
    max_w_diff = float(np.max(np.abs(w_R_all - w_E_all)))
    core.require(max_w_diff < 1e-15, f"Full-sample weights differ: {max_w_diff}")
    w_all = w_R_all

    seg_R = core.assign_segments(df_R, "CRLBD_A")
    seg_E = core.assign_segments(df_E, "CRLBD_B")
    core.require(bool(np.all(seg_R == 1)), "R-all must be 100% interior [3, 27) s")
    core.require(int((seg_R == 0).sum()) == 0 and int((seg_R == 2).sum()) == 0, "R-all has edge records!")

    # Load paired window errors for all 8 models (5 priority + 3 supplementary)
    err_R = core.compute_paired_window_errors(df_R, "CRLBD_A", paths, include_supplementary=True, include_phasenet=True)
    err_E = core.compute_paired_window_errors(df_E, "CRLBD_B", paths, include_supplementary=True, include_phasenet=True)
    for m in MODEL_ORDER:
        core.require(m in err_R and m in err_E, f"Missing model {m}")

    # Load exact EXP-115 CRLBD crossed event-by-station bootstrap matrices (verifies draws.json SHA-256)
    matrices, (ev_lookup, st_lookup) = core.load_resampling_matrices("CRLBD", df_R, paths)
    ev_idx = ev_lookup.loc[df_R["event_id"]].to_numpy(dtype=np.int64)
    st_idx = st_lookup.loc[df_R["station_id"]].to_numpy(dtype=np.int64)
    # Verify E maps to identical indices
    np.testing.assert_array_equal(ev_idx, ev_lookup.loc[df_E["event_id"]].to_numpy(dtype=np.int64))
    np.testing.assert_array_equal(st_idx, st_lookup.loc[df_E["station_id"]].to_numpy(dtype=np.int64))
    print(f"[E10] Loaded CRLBD_A/B (N={len(df_R)}) + {len(MODEL_ORDER)} models + EXP-115 bootstrap matrices in {time.time()-t0:.2f}s", flush=True)

    # Cross-check against published/frozen EXP-115 paired.csv for all 6 TCN models on CRLBD_A and CRLBD_B
    paired_ref = pd.read_csv(paths["paired_ref"])
    max_ref_mae_diff = 0.0
    max_ref_ci_diff = 0.0
    for panel_name, df_p, err_p in [("CRLBD_A", df_R, err_R), ("CRLBD_B", df_E, err_E)]:
        sub_ref = paired_ref[(paired_ref["panel"] == panel_name) & (paired_ref["position_s"] == "all") & (paired_ref["seed"] == "pooled")]
        for variant, budget in core.TCN_ALL:
            m = core.model_label(variant, budget)
            row = sub_ref[(sub_ref["variant"] == variant) & (sub_ref["epoch_budget"] == budget)]
            core.require(len(row) == 1, f"paired.csv missing {panel_name} {m}")
            row = row.iloc[0]
            met = core.compute_weighted_metrics(err_p[m]["err_A_ns"], err_p[m]["err_B_ns"], w_all, include_quantiles=True)
            for k_our, k_ref in [
                ("MAE_A_s", "A_MAE_s"),
                ("MAE_B_s", "B_MAE_s"),
                ("Delta_MAE_s", "B_minus_A_MAE_s"),
                ("hit_500ms_A", "A_hit_500ms"),
                ("hit_500ms_B", "B_hit_500ms"),
                ("gross_gt1_A", "A_gross_gt1"),
                ("gross_gt1_B", "B_gross_gt1"),
                ("gross_gt2_A", "A_gross_gt2"),
                ("gross_gt2_B", "B_gross_gt2"),
                ("MedAE_A_s", "A_MedAE_s"),
                ("MedAE_B_s", "B_MedAE_s"),
                ("Q95_A_s", "A_Q95_s"),
                ("Q95_B_s", "B_Q95_s"),
            ]:
                diff_v = abs(met[k_our] - float(row[k_ref]))
                max_ref_mae_diff = max(max_ref_mae_diff, diff_v)
                core.require(diff_v < 1e-12, f"Ref mismatch {panel_name} {m} {k_our}: {met[k_our]} vs {row[k_ref]}")
            # Also verify bootstrap CI against paired.csv
            b_draws = core.crossed_event_station_bootstrap(
                ev_idx, st_idx, matrices, w_all, err_p[m]["pooled_diff_s"], workers=workers
            )[:, 0]
            b_sum = core.summarize_bootstrap_draws(b_draws)
            max_ref_ci_diff = max(
                max_ref_ci_diff,
                abs(b_sum["ci_low"] - float(row["ci_low_s"])),
                abs(b_sum["ci_high"] - float(row["ci_high_s"])),
            )
            core.require(
                abs(b_sum["ci_low"] - float(row["ci_low_s"])) < 1e-12
                and abs(b_sum["ci_high"] - float(row["ci_high_s"])) < 1e-12,
                f"CI ref mismatch {panel_name} {m}: ({b_sum['ci_low']}, {b_sum['ci_high']}) vs ({row['ci_low_s']}, {row['ci_high_s']})",
            )
    print(f"[E10] Verified exact agreement with EXP-115 paired.csv (max_metric_diff={max_ref_mae_diff:.3e}, max_ci_diff={max_ref_ci_diff:.3e})", flush=True)

    # Cross-check core.matched_record_rule_contrast for all 7 models
    core_ref = {m: core.matched_record_rule_contrast(df_R, df_E, err_R[m], err_E[m]) for m in MODEL_ORDER}

    # Define subsets
    subset_masks = {
        "all": np.ones(len(df_R), dtype=bool),
        "interior": seg_E == 1,
        "edge": seg_E != 1,
        "leading": seg_E == 0,
        "trailing": seg_E == 2,
    }
    subset_indices = {k: np.flatnonzero(v) for k, v in subset_masks.items()}
    subset_weights = {k: core.compute_event_equal_weights(df_R.iloc[idx]) for k, idx in subset_indices.items()}

    # ------------------------------------------------------------------
    # Deliverable 1: E10_record_pairing_audit.csv
    # ------------------------------------------------------------------
    p_rel_R_s = df_R["p_rel_ns"].to_numpy(dtype=np.float64) / core.SECOND
    p_rel_E_s = df_E["p_rel_ns"].to_numpy(dtype=np.float64) / core.SECOND
    abs_shift_s = np.abs(p_rel_E_s - p_rel_R_s)

    audit_rows: list[dict[str, Any]] = []
    for sname in ["all", "interior", "edge", "leading", "trailing"]:
        idx = subset_indices[sname]
        sub_R = df_R.iloc[idx]
        sub_E = df_E.iloc[idx]
        w_sub = subset_weights[sname]
        audit_rows.append({
            "audit_section": "subset_pairing",
            "subset": sname,
            "records": int(len(idx)),
            "record_fraction": float(len(idx) / len(df_R)),
            "full_sample_weight_mass": float(w_all[idx].sum()),
            "recomputed_weight_sum": float(w_sub.sum()),
            "events": int(sub_R["event_id"].nunique()),
            "stations": int(sub_R["station_id"].nunique()),
            "record_id_exact_match": bool(np.array_equal(sub_R["record_id"].to_numpy(), sub_E["record_id"].to_numpy())),
            "event_id_exact_match": bool(np.array_equal(sub_R["event_id"].to_numpy(), sub_E["event_id"].to_numpy())),
            "station_id_exact_match": bool(np.array_equal(sub_R["station_id"].to_numpy(), sub_E["station_id"].to_numpy())),
            "reference_P_ns_exact_match": bool(np.array_equal(sub_R["reference_P_ns"].to_numpy(), sub_E["reference_P_ns"].to_numpy())),
            "window_id_exact_match_count": int(np.sum(sub_R["window_id"].to_numpy() == sub_E["window_id"].to_numpy())),
            "p_rel_R_min_s": float(p_rel_R_s[idx].min()),
            "p_rel_R_median_s": float(np.median(p_rel_R_s[idx])),
            "p_rel_R_max_s": float(p_rel_R_s[idx].max()),
            "p_rel_E_min_s": float(p_rel_E_s[idx].min()),
            "p_rel_E_median_s": float(np.median(p_rel_E_s[idx])),
            "p_rel_E_max_s": float(p_rel_E_s[idx].max()),
            "abs_p_rel_shift_mean_s": float(abs_shift_s[idx].mean()),
            "abs_p_rel_shift_median_s": float(np.median(abs_shift_s[idx])),
            "abs_p_rel_shift_max_s": float(abs_shift_s[idx].max()),
            "R_leading_count": int((seg_R[idx] == 0).sum()),
            "R_interior_count": int((seg_R[idx] == 1).sum()),
            "R_trailing_count": int((seg_R[idx] == 2).sum()),
            "E_leading_count": int((seg_E[idx] == 0).sum()),
            "E_interior_count": int((seg_E[idx] == 1).sum()),
            "E_trailing_count": int((seg_E[idx] == 2).sum()),
            "max_weight_diff": max_w_diff,
            "paired_csv_max_metric_diff": max_ref_mae_diff,
            "paired_csv_max_ci_diff": max_ref_ci_diff,
            "draws_sha256_verified": True,
            "phasenet_aligned_verified": True,
            "phasenet_dynamic_aligned_verified": ("PhaseNet_dynamic" in err_R and "PhaseNet_dynamic" in err_E),
            "status": "PASS",
        })
    pd.DataFrame(audit_rows).to_csv(out_dir / "E10_record_pairing_audit.csv", index=False)

    # Pre-extract per-window metric vectors for all models
    vecs_R = {m: extract_metric_vectors(err_R[m]) for m in MODEL_ORDER}
    vecs_E = {m: extract_metric_vectors(err_E[m]) for m in MODEL_ORDER}

    # ------------------------------------------------------------------
    # Vectorized Crossed Bootstrap for ALL subsets (Layer 1 & Layer 2 + all)
    # ------------------------------------------------------------------
    # For each subset, stack all 7 models x (pooled + 3 seeds) x (R, E, I) + pooled hit500/gross1/gross2 I
    subset_boot_draws: dict[str, dict[str, np.ndarray]] = {}
    for sname in ["all", "interior", "edge", "leading", "trailing"]:
        idx = subset_indices[sname]
        w_sub = subset_weights[sname]
        col_names: list[str] = []
        col_list: list[np.ndarray] = []
        for m in MODEL_ORDER:
            vR = vecs_R[m]
            vE = vecs_E[m]
            for tag in ["pooled"] + [f"s{s}" for s in core.SEEDS]:
                dR = vR[f"d_{tag}"][idx]
                dE = vE[f"d_{tag}"][idx]
                col_names.extend([f"{m}|{tag}|Delta_R", f"{m}|{tag}|Delta_E", f"{m}|{tag}|I_rule"])
                col_list.extend([dR, dE, dE - dR])
                # Also hit_500ms, gross_gt1, gross_gt2 rule contrasts
                for mk in ["hit500", "gross1", "gross2"]:
                    mR = vR[f"d_{mk}_{tag}"][idx]
                    mE = vE[f"d_{mk}_{tag}"][idx]
                    col_names.append(f"{m}|{tag}|I_{mk}")
                    col_list.append(mE - mR)
        V = np.column_stack(col_list)
        B = core.crossed_event_station_bootstrap(ev_idx[idx], st_idx[idx], matrices, w_sub, V, workers=workers)
        subset_boot_draws[sname] = {name: B[:, j] for j, name in enumerate(col_names)}
    print(f"[E10] Finished Layers 1 & 2 crossed bootstrap across 5 subsets in {time.time()-t0:.2f}s", flush=True)

    # Helper to build rows for Layer 1 (interior) and Layer 2 (edge/leading/trailing) and all
    def build_subset_rows(sname: str, contrast_col_name: str) -> list[dict[str, Any]]:
        idx = subset_indices[sname]
        w_sub = subset_weights[sname]
        sub_R = df_R.iloc[idx]
        n_rec = int(len(idx))
        n_ev = int(sub_R["event_id"].nunique())
        n_st = int(sub_R["station_id"].nunique())
        bmap = subset_boot_draws[sname]
        rows: list[dict[str, Any]] = []

        for m in MODEL_ORDER:
            met_R = core.compute_weighted_metrics(err_R[m]["err_A_ns"][idx], err_R[m]["err_B_ns"][idx], w_sub, include_quantiles=True)
            met_E = core.compute_weighted_metrics(err_E[m]["err_A_ns"][idx], err_E[m]["err_B_ns"][idx], w_sub, include_quantiles=True)
            # Verify against core.matched_record_rule_contrast
            ref_s = core_ref[m]["subsets"][sname]
            core.require(abs(met_R["Delta_MAE_s"] - ref_s["Delta_R_s"]) < 1e-12, f"Delta_R mismatch {m} {sname}")
            core.require(abs(met_E["Delta_MAE_s"] - ref_s["Delta_E_s"]) < 1e-12, f"Delta_E mismatch {m} {sname}")

            entries = [("pooled", met_R, met_E)]
            for s_idx, seed in enumerate(core.SEEDS):
                entries.append((str(seed), met_R["per_seed"][s_idx], met_E["per_seed"][s_idx]))

            for seed_label, mR, mE in entries:
                tag = "pooled" if seed_label == "pooled" else f"s{seed_label}"
                bR = core.summarize_bootstrap_draws(bmap[f"{m}|{tag}|Delta_R"])
                bE = core.summarize_bootstrap_draws(bmap[f"{m}|{tag}|Delta_E"])
                bI = core.summarize_bootstrap_draws(bmap[f"{m}|{tag}|I_rule"])
                bh5 = core.summarize_bootstrap_draws(bmap[f"{m}|{tag}|I_hit500"])
                bg1 = core.summarize_bootstrap_draws(bmap[f"{m}|{tag}|I_gross1"])
                bg2 = core.summarize_bootstrap_draws(bmap[f"{m}|{tag}|I_gross2"])

                delta_R = mR["Delta_MAE_s"]
                delta_E = mE["Delta_MAE_s"]
                I_val = delta_E - delta_R
                sign_rev = bool((delta_R > 0 and delta_E <= 0) or (delta_R < 0 and delta_E >= 0))

                # hit_1000ms for per-seed computed explicitly if not in per_seed dict
                if "hit_1000ms_A" in mR:
                    h1000_a_R, h1000_b_R, dh1000_R = mR["hit_1000ms_A"], mR["hit_1000ms_B"], mR["Delta_hit_1000ms"]
                    h1000_a_E, h1000_b_E, dh1000_E = mE["hit_1000ms_A"], mE["hit_1000ms_B"], mE["Delta_hit_1000ms"]
                else:
                    s_idx = core.SEEDS.index(int(seed_label))
                    h1000_a_R = float(w_sub @ (err_R[m]["err_A_ns"][idx, s_idx] <= core.SECOND).astype(np.float64))
                    h1000_b_R = float(w_sub @ (err_R[m]["err_B_ns"][idx, s_idx] <= core.SECOND).astype(np.float64))
                    dh1000_R = h1000_b_R - h1000_a_R
                    h1000_a_E = float(w_sub @ (err_E[m]["err_A_ns"][idx, s_idx] <= core.SECOND).astype(np.float64))
                    h1000_b_E = float(w_sub @ (err_E[m]["err_B_ns"][idx, s_idx] <= core.SECOND).astype(np.float64))
                    dh1000_E = h1000_b_E - h1000_a_E

                row = {
                    "subset": sname,
                    "model": m,
                    "tier": err_R[m]["tier"],
                    "variant": err_R[m]["variant"],
                    "budget": err_R[m]["budget"],
                    "seed": seed_label,
                    "records": n_rec,
                    "events": n_ev,
                    "stations": n_st,
                    "MAE_A_R_s": mR["MAE_A_s"],
                    "MAE_B_R_s": mR["MAE_B_s"],
                    "Delta_R_s": delta_R,
                    "Delta_R_ci_low_s": bR["ci_low"],
                    "Delta_R_ci_high_s": bR["ci_high"],
                    "MAE_A_E_s": mE["MAE_A_s"],
                    "MAE_B_E_s": mE["MAE_B_s"],
                    "Delta_E_s": delta_E,
                    "Delta_E_ci_low_s": bE["ci_low"],
                    "Delta_E_ci_high_s": bE["ci_high"],
                    contrast_col_name: I_val,
                    f"{contrast_col_name}_ci_low_s": bI["ci_low"],
                    f"{contrast_col_name}_ci_high_s": bI["ci_high"],
                    f"{contrast_col_name}_boot_sd_s": bI["boot_sd"],
                    f"{contrast_col_name}_prop_lt_0": bI["prop_lt_0"],
                    f"{contrast_col_name}_prop_gt_0": bI["prop_gt_0"],
                    "MedAE_A_R_s": mR["MedAE_A_s"],
                    "MedAE_B_R_s": mR["MedAE_B_s"],
                    "Delta_MedAE_R_s": mR["Delta_MedAE_s"],
                    "MedAE_A_E_s": mE["MedAE_A_s"],
                    "MedAE_B_E_s": mE["MedAE_B_s"],
                    "Delta_MedAE_E_s": mE["Delta_MedAE_s"],
                    "I_MedAE_s": mE["Delta_MedAE_s"] - mR["Delta_MedAE_s"],
                    "Q95_A_R_s": mR["Q95_A_s"],
                    "Q95_B_R_s": mR["Q95_B_s"],
                    "Delta_Q95_R_s": mR["Delta_Q95_s"],
                    "Q95_A_E_s": mE["Q95_A_s"],
                    "Q95_B_E_s": mE["Q95_B_s"],
                    "Delta_Q95_E_s": mE["Delta_Q95_s"],
                    "I_Q95_s": mE["Delta_Q95_s"] - mR["Delta_Q95_s"],
                    "hit_500ms_A_R": mR["hit_500ms_A"],
                    "hit_500ms_B_R": mR["hit_500ms_B"],
                    "Delta_hit_500ms_R": mR["Delta_hit_500ms"],
                    "hit_500ms_A_E": mE["hit_500ms_A"],
                    "hit_500ms_B_E": mE["hit_500ms_B"],
                    "Delta_hit_500ms_E": mE["Delta_hit_500ms"],
                    "I_hit_500ms": mE["Delta_hit_500ms"] - mR["Delta_hit_500ms"],
                    "I_hit_500ms_ci_low": bh5["ci_low"],
                    "I_hit_500ms_ci_high": bh5["ci_high"],
                    "hit_1000ms_A_R": h1000_a_R,
                    "hit_1000ms_B_R": h1000_b_R,
                    "Delta_hit_1000ms_R": dh1000_R,
                    "hit_1000ms_A_E": h1000_a_E,
                    "hit_1000ms_B_E": h1000_b_E,
                    "Delta_hit_1000ms_E": dh1000_E,
                    "I_hit_1000ms": dh1000_E - dh1000_R,
                    "gross_gt1_A_R": mR["gross_gt1_A"],
                    "gross_gt1_B_R": mR["gross_gt1_B"],
                    "Delta_gross_gt1_R": mR["Delta_gross_gt1"],
                    "gross_gt1_A_E": mE["gross_gt1_A"],
                    "gross_gt1_B_E": mE["gross_gt1_B"],
                    "Delta_gross_gt1_E": mE["Delta_gross_gt1"],
                    "I_gross_gt1": mE["Delta_gross_gt1"] - mR["Delta_gross_gt1"],
                    "I_gross_gt1_ci_low": bg1["ci_low"],
                    "I_gross_gt1_ci_high": bg1["ci_high"],
                    "gross_gt2_A_R": mR["gross_gt2_A"],
                    "gross_gt2_B_R": mR["gross_gt2_B"],
                    "Delta_gross_gt2_R": mR["Delta_gross_gt2"],
                    "gross_gt2_A_E": mE["gross_gt2_A"],
                    "gross_gt2_B_E": mE["gross_gt2_B"],
                    "Delta_gross_gt2_E": mE["Delta_gross_gt2"],
                    "I_gross_gt2": mE["Delta_gross_gt2"] - mR["Delta_gross_gt2"],
                    "I_gross_gt2_ci_low": bg2["ci_low"],
                    "I_gross_gt2_ci_high": bg2["ci_high"],
                    "sign_reversed": sign_rev,
                    "valid_draws": int(bI["valid_draws"]),
                    "inestimable_draws": int(bI["inestimable_draws"]),
                    "ci_type": CI_TYPE_LABEL,
                }
                rows.append(row)
        return rows

    # Deliverable 2: E10_matched_interior_results.csv
    interior_rows = build_subset_rows("interior", "I_interior_s")
    df_interior = pd.DataFrame(interior_rows)
    df_interior.to_csv(out_dir / "E10_matched_interior_results.csv", index=False)

    # Deliverable 3: E10_matched_edge_results.csv
    edge_rows = []
    for sname in ["edge", "leading", "trailing"]:
        edge_rows.extend(build_subset_rows(sname, "I_rule_s"))
    df_edge = pd.DataFrame(edge_rows)
    df_edge.to_csv(out_dir / "E10_matched_edge_results.csv", index=False)

    # Also build "all" subset rows for summary
    all_rows = build_subset_rows("all", "I_rule_s")
    df_all_sub = pd.DataFrame(all_rows)

    # ------------------------------------------------------------------
    # Layer 3: Interior 12-bin Position Standardization
    # ------------------------------------------------------------------
    int_idx = subset_indices["interior"]
    w_int = subset_weights["interior"]
    edges_ns = np.arange(3, 29, 2, dtype=np.int64) * core.SECOND
    bins_R = np.searchsorted(edges_ns[1:-1], df_R["p_rel_ns"].to_numpy(np.int64)[int_idx], side="right")
    bins_E = np.searchsorted(edges_ns[1:-1], df_E["p_rel_ns"].to_numpy(np.int64)[int_idx], side="right")
    W_R_bin = np.array([w_int[bins_R == k].sum() for k in range(12)], dtype=np.float64)
    W_E_bin = np.array([w_int[bins_E == k].sum() for k in range(12)], dtype=np.float64)
    n_R_bin = np.array([int((bins_R == k).sum()) for k in range(12)], dtype=np.int64)
    n_E_bin = np.array([int((bins_E == k).sum()) for k in range(12)], dtype=np.int64)
    core.require(bool(np.all(W_R_bin > 0) and np.all(W_E_bin > 0)), "Not all 12 interior bins have positive support!")
    core.require(abs(float(W_R_bin.sum()) - 1.0) < 1e-12 and abs(float(W_E_bin.sum()) - 1.0) < 1e-12, "Bin weights != 1")

    q_uniform_vec = np.full(12, 1.0 / 12.0, dtype=np.float64)
    q_avg_vec = 0.5 * (W_R_bin + W_E_bin)
    q_avg_vec = q_avg_vec / q_avg_vec.sum()
    q_uniform_dict = {k: float(q_uniform_vec[k]) for k in range(12)}
    q_avg_dict = {k: float(q_avg_vec[k]) for k in range(12)}

    # Reweighted weights and diagnostics via core.reweight_by_target_position_distribution
    std_weights: dict[str, dict[str, np.ndarray]] = {}
    std_diags: dict[str, dict[str, dict[str, float]]] = {}
    for scheme, tq in [("uniform_12bin", q_uniform_dict), ("average_empirical_12bin", q_avg_dict)]:
        wR_std, diag_R = core.reweight_by_target_position_distribution(w_int, bins_R, tq)
        wE_std, diag_E = core.reweight_by_target_position_distribution(w_int, bins_E, tq)
        std_weights[scheme] = {"R": wR_std, "E": wE_std}
        std_diags[scheme] = {"R": diag_R, "E": diag_E}

    # Deliverable 4: E10_interior_bin_distributions.csv
    bin_rows: list[dict[str, Any]] = []
    for m in MODEL_ORDER:
        pA_R = err_R[m]["pooled_A_s"][int_idx]
        pB_R = err_R[m]["pooled_B_s"][int_idx]
        d_R = err_R[m]["pooled_diff_s"][int_idx]
        pA_E = err_E[m]["pooled_A_s"][int_idx]
        pB_E = err_E[m]["pooled_B_s"][int_idx]
        d_E = err_E[m]["pooled_diff_s"][int_idx]

        bin_dR = np.empty(12, dtype=np.float64)
        bin_dE = np.empty(12, dtype=np.float64)
        for k in range(12):
            mR_k = bins_R == k
            mE_k = bins_E == k
            wRk = w_int[mR_k] / W_R_bin[k]
            wEk = w_int[mE_k] / W_E_bin[k]
            mae_a_R = float(wRk @ pA_R[mR_k])
            mae_b_R = float(wRk @ pB_R[mR_k])
            del_R = float(wRk @ d_R[mR_k])
            mae_a_E = float(wEk @ pA_E[mE_k])
            mae_b_E = float(wEk @ pB_E[mE_k])
            del_E = float(wEk @ d_E[mE_k])
            bin_dR[k] = del_R
            bin_dE[k] = del_E

            low_s = 3 + 2 * k
            high_s = 5 + 2 * k
            bin_rows.append({
                "model": m,
                "tier": err_R[m]["tier"],
                "bin_idx": k,
                "bin_label": f"[{low_s},{high_s})",
                "bin_low_s": low_s,
                "bin_high_s": high_s,
                "n_R": int(n_R_bin[k]),
                "n_E": int(n_E_bin[k]),
                "W_R_k": float(W_R_bin[k]),
                "W_E_k": float(W_E_bin[k]),
                "W_E_minus_W_R": float(W_E_bin[k] - W_R_bin[k]),
                "q_uniform": float(q_uniform_vec[k]),
                "q_avg": float(q_avg_vec[k]),
                "mult_R_uniform": float(q_uniform_vec[k] / W_R_bin[k]),
                "mult_E_uniform": float(q_uniform_vec[k] / W_E_bin[k]),
                "mult_R_avg": float(q_avg_vec[k] / W_R_bin[k]),
                "mult_E_avg": float(q_avg_vec[k] / W_E_bin[k]),
                "MAE_A_R_k_s": mae_a_R,
                "MAE_B_R_k_s": mae_b_R,
                "Delta_R_k_s": del_R,
                "MAE_A_E_k_s": mae_a_E,
                "MAE_B_E_k_s": mae_b_E,
                "Delta_E_k_s": del_E,
                "Delta_E_minus_Delta_R_k_s": del_E - del_R,
            })

        # Verify sum_k q_k * Delta_k == Delta_std to machine precision
        for scheme, qv in [("uniform_12bin", q_uniform_vec), ("average_empirical_12bin", q_avg_vec)]:
            core.require(
                abs(float(qv @ bin_dR) - core_ref[m]["standardized"][scheme]["Delta_R_std_s"]) < 1e-12,
                f"Bin reconstruction Delta_R mismatch {m} {scheme}",
            )
            core.require(
                abs(float(qv @ bin_dE) - core_ref[m]["standardized"][scheme]["Delta_E_std_s"]) < 1e-12,
                f"Bin reconstruction Delta_E mismatch {m} {scheme}",
            )
    pd.DataFrame(bin_rows).to_csv(out_dir / "E10_interior_bin_distributions.csv", index=False)

    # Layer 3 Bootstrap with in-draw bin-weight renormalization
    std_col_names: list[str] = []
    std_vR_list: list[np.ndarray] = []
    std_vE_list: list[np.ndarray] = []
    for m in MODEL_ORDER:
        vR = vecs_R[m]
        vE = vecs_E[m]
        for tag in ["pooled"] + [f"s{s}" for s in core.SEEDS]:
            std_col_names.append(f"{m}|{tag}|MAE")
            std_vR_list.append(vR[f"d_{tag}"][int_idx])
            std_vE_list.append(vE[f"d_{tag}"][int_idx])
            for mk in ["hit500", "gross1", "gross2"]:
                std_col_names.append(f"{m}|{tag}|{mk}")
                std_vR_list.append(vR[f"d_{mk}_{tag}"][int_idx])
                std_vE_list.append(vE[f"d_{mk}_{tag}"][int_idx])

    std_boot = bootstrap_standardized_bins(
        ev_idx[int_idx],
        st_idx[int_idx],
        matrices,
        w_int,
        bins_R,
        bins_E,
        np.column_stack(std_vR_list),
        np.column_stack(std_vE_list),
        q_uniform_vec,
        q_avg_vec,
        workers=workers,
    )
    std_col_idx = {name: j for j, name in enumerate(std_col_names)}
    print(
        f"[E10] Finished Layer 3 in-draw renormalized bootstrap (valid={std_boot['valid_draws']}, "
        f"inestimable={std_boot['inestimable_draws']}) in {time.time()-t0:.2f}s",
        flush=True,
    )

    # Check sensitivity of average_empirical_12bin fixed q_avg vs draw-varying q_avg*(b)
    max_dq_ci_diff = 0.0
    for m in MODEL_ORDER:
        j = std_col_idx[f"{m}|pooled|MAE"]
        s_fix = core.summarize_bootstrap_draws(std_boot["average_empirical_12bin"]["I"][:, j])
        s_dq = core.summarize_bootstrap_draws(std_boot["average_empirical_12bin_drawq"]["I"][:, j])
        max_dq_ci_diff = max(
            max_dq_ci_diff,
            abs(s_fix["ci_low"] - s_dq["ci_low"]),
            abs(s_fix["ci_high"] - s_dq["ci_high"]),
        )
    print(f"[E10] Sensitivity check avg-empirical fixed-q vs draw-q max CI diff = {max_dq_ci_diff:.6f} s", flush=True)

    # Deliverable 5: E10_position_standardized_results.csv
    std_rows: list[dict[str, Any]] = []
    raw_int_lookup = {
        (r["model"], r["seed"]): r["I_interior_s"]
        for r in interior_rows
    }
    for scheme in ["uniform_12bin", "average_empirical_12bin"]:
        wR_std = std_weights[scheme]["R"]
        wE_std = std_weights[scheme]["E"]
        for m in MODEL_ORDER:
            met_R = core.compute_weighted_metrics(err_R[m]["err_A_ns"][int_idx], err_R[m]["err_B_ns"][int_idx], wR_std, include_quantiles=True)
            met_E = core.compute_weighted_metrics(err_E[m]["err_A_ns"][int_idx], err_E[m]["err_B_ns"][int_idx], wE_std, include_quantiles=True)
            # Verify against core.matched_record_rule_contrast
            ref_std = core_ref[m]["standardized"][scheme]
            core.require(abs(met_R["Delta_MAE_s"] - ref_std["Delta_R_std_s"]) < 1e-12, f"Std Delta_R mismatch {m} {scheme}")
            core.require(abs(met_E["Delta_MAE_s"] - ref_std["Delta_E_std_s"]) < 1e-12, f"Std Delta_E mismatch {m} {scheme}")

            entries = [("pooled", met_R, met_E)]
            for s_idx, seed in enumerate(core.SEEDS):
                entries.append((str(seed), met_R["per_seed"][s_idx], met_E["per_seed"][s_idx]))

            for seed_label, mR, mE in entries:
                tag = "pooled" if seed_label == "pooled" else f"s{seed_label}"
                j_mae = std_col_idx[f"{m}|{tag}|MAE"]
                j_h5 = std_col_idx[f"{m}|{tag}|hit500"]
                j_g1 = std_col_idx[f"{m}|{tag}|gross1"]
                j_g2 = std_col_idx[f"{m}|{tag}|gross2"]

                bR = core.summarize_bootstrap_draws(std_boot[scheme]["R"][:, j_mae])
                bE = core.summarize_bootstrap_draws(std_boot[scheme]["E"][:, j_mae])
                bI = core.summarize_bootstrap_draws(std_boot[scheme]["I"][:, j_mae])
                bh5 = core.summarize_bootstrap_draws(std_boot[scheme]["I"][:, j_h5])
                bg1 = core.summarize_bootstrap_draws(std_boot[scheme]["I"][:, j_g1])
                bg2 = core.summarize_bootstrap_draws(std_boot[scheme]["I"][:, j_g2])

                dR = mR["Delta_MAE_s"]
                dE = mE["Delta_MAE_s"]
                I_std = dE - dR
                I_raw = raw_int_lookup[(m, seed_label)]

                if "hit_1000ms_A" in mR:
                    dh1000_R = mR["Delta_hit_1000ms"]
                    dh1000_E = mE["Delta_hit_1000ms"]
                else:
                    s_idx = core.SEEDS.index(int(seed_label))
                    dh1000_R = float(wR_std @ ((err_R[m]["err_B_ns"][int_idx, s_idx] <= core.SECOND).astype(np.float64) - (err_R[m]["err_A_ns"][int_idx, s_idx] <= core.SECOND).astype(np.float64)))
                    dh1000_E = float(wE_std @ ((err_E[m]["err_B_ns"][int_idx, s_idx] <= core.SECOND).astype(np.float64) - (err_E[m]["err_A_ns"][int_idx, s_idx] <= core.SECOND).astype(np.float64)))

                std_rows.append({
                    "scheme": scheme,
                    "model": m,
                    "tier": err_R[m]["tier"],
                    "variant": err_R[m]["variant"],
                    "budget": err_R[m]["budget"],
                    "seed": seed_label,
                    "records": int(len(int_idx)),
                    "events": int(df_R.iloc[int_idx]["event_id"].nunique()),
                    "stations": int(df_R.iloc[int_idx]["station_id"].nunique()),
                    "MAE_A_R_std_s": mR["MAE_A_s"],
                    "MAE_B_R_std_s": mR["MAE_B_s"],
                    "Delta_R_std_s": dR,
                    "Delta_R_std_ci_low_s": bR["ci_low"],
                    "Delta_R_std_ci_high_s": bR["ci_high"],
                    "MAE_A_E_std_s": mE["MAE_A_s"],
                    "MAE_B_E_std_s": mE["MAE_B_s"],
                    "Delta_E_std_s": dE,
                    "Delta_E_std_ci_low_s": bE["ci_low"],
                    "Delta_E_std_ci_high_s": bE["ci_high"],
                    "I_standardized_s": I_std,
                    "I_standardized_ci_low_s": bI["ci_low"],
                    "I_standardized_ci_high_s": bI["ci_high"],
                    "I_standardized_boot_sd_s": bI["boot_sd"],
                    "I_standardized_prop_lt_0": bI["prop_lt_0"],
                    "I_standardized_prop_gt_0": bI["prop_gt_0"],
                    "I_interior_raw_s": I_raw,
                    "I_std_minus_I_raw_s": I_std - I_raw,
                    "MedAE_A_R_std_s": mR["MedAE_A_s"],
                    "MedAE_B_R_std_s": mR["MedAE_B_s"],
                    "Delta_MedAE_R_std_s": mR["Delta_MedAE_s"],
                    "MedAE_A_E_std_s": mE["MedAE_A_s"],
                    "MedAE_B_E_std_s": mE["MedAE_B_s"],
                    "Delta_MedAE_E_std_s": mE["Delta_MedAE_s"],
                    "I_MedAE_std_s": mE["Delta_MedAE_s"] - mR["Delta_MedAE_s"],
                    "Q95_A_R_std_s": mR["Q95_A_s"],
                    "Q95_B_R_std_s": mR["Q95_B_s"],
                    "Delta_Q95_R_std_s": mR["Delta_Q95_s"],
                    "Q95_A_E_std_s": mE["Q95_A_s"],
                    "Q95_B_E_std_s": mE["Q95_B_s"],
                    "Delta_Q95_E_std_s": mE["Delta_Q95_s"],
                    "I_Q95_std_s": mE["Delta_Q95_s"] - mR["Delta_Q95_s"],
                    "hit_500ms_A_R_std": mR["hit_500ms_A"],
                    "hit_500ms_B_R_std": mR["hit_500ms_B"],
                    "Delta_hit_500ms_R_std": mR["Delta_hit_500ms"],
                    "hit_500ms_A_E_std": mE["hit_500ms_A"],
                    "hit_500ms_B_E_std": mE["hit_500ms_B"],
                    "Delta_hit_500ms_E_std": mE["Delta_hit_500ms"],
                    "I_hit_500ms_std": mE["Delta_hit_500ms"] - mR["Delta_hit_500ms"],
                    "I_hit_500ms_std_ci_low": bh5["ci_low"],
                    "I_hit_500ms_std_ci_high": bh5["ci_high"],
                    "Delta_hit_1000ms_R_std": dh1000_R,
                    "Delta_hit_1000ms_E_std": dh1000_E,
                    "I_hit_1000ms_std": dh1000_E - dh1000_R,
                    "gross_gt1_A_R_std": mR["gross_gt1_A"],
                    "gross_gt1_B_R_std": mR["gross_gt1_B"],
                    "Delta_gross_gt1_R_std": mR["Delta_gross_gt1"],
                    "gross_gt1_A_E_std": mE["gross_gt1_A"],
                    "gross_gt1_B_E_std": mE["gross_gt1_B"],
                    "Delta_gross_gt1_E_std": mE["Delta_gross_gt1"],
                    "I_gross_gt1_std": mE["Delta_gross_gt1"] - mR["Delta_gross_gt1"],
                    "I_gross_gt1_std_ci_low": bg1["ci_low"],
                    "I_gross_gt1_std_ci_high": bg1["ci_high"],
                    "gross_gt2_A_R_std": mR["gross_gt2_A"],
                    "gross_gt2_B_R_std": mR["gross_gt2_B"],
                    "Delta_gross_gt2_R_std": mR["Delta_gross_gt2"],
                    "gross_gt2_A_E_std": mE["gross_gt2_A"],
                    "gross_gt2_B_E_std": mE["gross_gt2_B"],
                    "Delta_gross_gt2_E_std": mE["Delta_gross_gt2"],
                    "I_gross_gt2_std": mE["Delta_gross_gt2"] - mR["Delta_gross_gt2"],
                    "I_gross_gt2_std_ci_low": bg2["ci_low"],
                    "I_gross_gt2_std_ci_high": bg2["ci_high"],
                    "sign_reversed_std": bool((dR > 0 and dE <= 0) or (dR < 0 and dE >= 0)),
                    "valid_draws": int(bI["valid_draws"]),
                    "inestimable_draws": int(bI["inestimable_draws"]),
                    "ci_type": CI_TYPE_LABEL,
                })
    df_std = pd.DataFrame(std_rows)
    df_std.to_csv(out_dir / "E10_position_standardized_results.csv", index=False)

    # Deliverable 6: E10_reweighting_diagnostics.csv
    def raw_weight_diag(w: np.ndarray) -> dict[str, float]:
        pos = w > 0
        wp = w[pos]
        hhi = float(np.sum(wp ** 2))
        ess = 1.0 / hhi
        ws = np.sort(wp)[::-1]
        n = len(wp)
        return {
            "n_supported": int(n),
            "weight_sum": float(w.sum()),
            "max_multiplier": 1.0,
            "min_positive_multiplier": 1.0,
            "ess": ess,
            "ess_ratio": ess / n,
            "herfindahl": hhi,
            "max_weight": float(ws[0]),
            "top1pct_mass": float(ws[: max(1, int(np.ceil(0.01 * n)))].sum()),
            "top5pct_mass": float(ws[: max(1, int(np.ceil(0.05 * n)))].sum()),
        }

    diag_rows: list[dict[str, Any]] = []
    # Baseline raw interior (shared weights w_int)
    raw_d = raw_weight_diag(w_int)
    for rule_lbl, W_b, n_b in [("R_matched", W_R_bin, n_R_bin), ("E_interior", W_E_bin, n_E_bin)]:
        diag_rows.append({
            "scheme": "raw_interior_unstandardized",
            "rule": rule_lbl,
            **raw_d,
            "min_bin_weight": float(W_b.min()),
            "max_bin_weight": float(W_b.max()),
            "min_bin_count": int(n_b.min()),
            "max_bin_count": int(n_b.max()),
            "supported_bins": 12,
            "boot_valid_draws": core.DRAWS,
            "boot_inestimable_draws": 0,
            "drawq_sensitivity_max_ci_diff_s": 0.0,
        })
    for scheme in ["uniform_12bin", "average_empirical_12bin"]:
        for rule_key, rule_lbl, W_b, n_b in [("R", "R_matched", W_R_bin, n_R_bin), ("E", "E_interior", W_E_bin, n_E_bin)]:
            diag_rows.append({
                "scheme": scheme,
                "rule": rule_lbl,
                **std_diags[scheme][rule_key],
                "min_bin_weight": float(W_b.min()),
                "max_bin_weight": float(W_b.max()),
                "min_bin_count": int(n_b.min()),
                "max_bin_count": int(n_b.max()),
                "supported_bins": 12,
                "boot_valid_draws": std_boot["valid_draws"],
                "boot_inestimable_draws": std_boot["inestimable_draws"],
                "drawq_sensitivity_max_ci_diff_s": max_dq_ci_diff if scheme == "average_empirical_12bin" else 0.0,
            })
    pd.DataFrame(diag_rows).to_csv(out_dir / "E10_reweighting_diagnostics.csv", index=False)

    # ------------------------------------------------------------------
    # Layer 4: Exact Additive Decomposition on ALL 7,979 Records
    # ------------------------------------------------------------------
    ind_L = (seg_E == 0).astype(np.float64)
    ind_I = (seg_E == 1).astype(np.float64)
    ind_T = (seg_E == 2).astype(np.float64)
    ind_edge = (seg_E != 1).astype(np.float64)
    W_L = float(w_all[seg_E == 0].sum())
    W_I = float(w_all[seg_E == 1].sum())
    W_T = float(w_all[seg_E == 2].sum())
    W_edge = float(w_all[seg_E != 1].sum())
    core.require(abs((W_L + W_I + W_T) - 1.0) < 1e-12, "Full-sample W_L+W_I+W_T != 1")

    l4_col_names: list[str] = []
    l4_col_list: list[np.ndarray] = []
    for m in MODEL_ORDER:
        vR = vecs_R[m]
        vE = vecs_E[m]
        for tag in ["pooled"] + [f"s{s}" for s in core.SEEDS]:
            h = vE[f"d_{tag}"] - vR[f"d_{tag}"]
            l4_col_names.extend([
                f"{m}|{tag}|I_all",
                f"{m}|{tag}|H_L",
                f"{m}|{tag}|H_I",
                f"{m}|{tag}|H_T",
                f"{m}|{tag}|H_edge",
            ])
            l4_col_list.extend([h, h * ind_L, h * ind_I, h * ind_T, h * ind_edge])

    B_l4 = core.crossed_event_station_bootstrap(ev_idx, st_idx, matrices, w_all, np.column_stack(l4_col_list), workers=workers)
    l4_boot = {name: B_l4[:, j] for j, name in enumerate(l4_col_names)}

    # Verify exact additivity inside EVERY SINGLE BOOTSTRAP DRAW!
    max_boot_add_resid = 0.0
    for m in MODEL_ORDER:
        for tag in ["pooled"] + [f"s{s}" for s in core.SEEDS]:
            resid_b = (
                l4_boot[f"{m}|{tag}|H_L"]
                + l4_boot[f"{m}|{tag}|H_I"]
                + l4_boot[f"{m}|{tag}|H_T"]
                - l4_boot[f"{m}|{tag}|I_all"]
            )
            max_boot_add_resid = max(max_boot_add_resid, float(np.nanmax(np.abs(resid_b))))
    core.require(max_boot_add_resid < 1e-12, f"Bootstrap additivity residual too large: {max_boot_add_resid}")
    print(f"[E10] Finished Layer 4 exact additive decomposition + 10k bootstrap (max_boot_resid={max_boot_add_resid:.3e}) in {time.time()-t0:.2f}s", flush=True)

    # Deliverable 7: E10_full_record_additive_decomposition.csv
    decomp_rows: list[dict[str, Any]] = []
    for m in MODEL_ORDER:
        vR = vecs_R[m]
        vE = vecs_E[m]
        for seed_label in ["pooled"] + [str(s) for s in core.SEEDS]:
            tag = "pooled" if seed_label == "pooled" else f"s{seed_label}"
            dR = vR[f"d_{tag}"]
            dE = vE[f"d_{tag}"]
            h = dE - dR
            Delta_R_all = float(w_all @ dR)
            Delta_E_all = float(w_all @ dE)
            I_all = float(w_all @ h)
            H_L = float(w_all[seg_E == 0] @ h[seg_E == 0])
            H_I = float(w_all[seg_E == 1] @ h[seg_E == 1])
            H_T = float(w_all[seg_E == 2] @ h[seg_E == 2])
            H_edge = H_L + H_T
            resid = (H_L + H_I + H_T) - I_all
            core.require(abs(resid) < 1e-12, f"Layer 4 residual >= 1e-12 for {m} {seed_label}: {resid}")
            core.require(abs((Delta_E_all - Delta_R_all) - I_all) < 1e-12, f"Delta_E - Delta_R != I_all for {m} {seed_label}")
            if seed_label == "pooled":
                core.require(abs(I_all - core_ref[m]["I_all_s"]) < 1e-12, f"I_all mismatch core_ref {m}")
                core.require(abs(H_L - core_ref[m]["H_L_s"]) < 1e-12, f"H_L mismatch core_ref {m}")
                core.require(abs(H_I - core_ref[m]["H_I_s"]) < 1e-12, f"H_I mismatch core_ref {m}")
                core.require(abs(H_T - core_ref[m]["H_T_s"]) < 1e-12, f"H_T mismatch core_ref {m}")

            share_L = H_L / I_all if abs(I_all) > 1e-15 else float("nan")
            share_I = H_I / I_all if abs(I_all) > 1e-15 else float("nan")
            share_T = H_T / I_all if abs(I_all) > 1e-15 else float("nan")
            share_edge = H_edge / I_all if abs(I_all) > 1e-15 else float("nan")
            core.require(abs((share_L + share_I + share_T) - 1.0) < 1e-12, f"Shares do not sum to 1: {m} {seed_label}")

            bI = core.summarize_bootstrap_draws(l4_boot[f"{m}|{tag}|I_all"])
            bHL = core.summarize_bootstrap_draws(l4_boot[f"{m}|{tag}|H_L"])
            bHI = core.summarize_bootstrap_draws(l4_boot[f"{m}|{tag}|H_I"])
            bHT = core.summarize_bootstrap_draws(l4_boot[f"{m}|{tag}|H_T"])
            bHe = core.summarize_bootstrap_draws(l4_boot[f"{m}|{tag}|H_edge"])

            # Share bootstrap CIs (guard against any draw where I_all == 0)
            i_draws = l4_boot[f"{m}|{tag}|I_all"]
            nz = np.isfinite(i_draws) & (np.abs(i_draws) > 1e-12)
            sh_L_draws = np.where(nz, l4_boot[f"{m}|{tag}|H_L"] / i_draws, np.nan)
            sh_I_draws = np.where(nz, l4_boot[f"{m}|{tag}|H_I"] / i_draws, np.nan)
            sh_T_draws = np.where(nz, l4_boot[f"{m}|{tag}|H_T"] / i_draws, np.nan)
            sh_e_draws = np.where(nz, l4_boot[f"{m}|{tag}|H_edge"] / i_draws, np.nan)
            b_shL = core.summarize_bootstrap_draws(sh_L_draws)
            b_shI = core.summarize_bootstrap_draws(sh_I_draws)
            b_shT = core.summarize_bootstrap_draws(sh_T_draws)
            b_she = core.summarize_bootstrap_draws(sh_e_draws)

            decomp_rows.append({
                "model": m,
                "tier": err_R[m]["tier"],
                "variant": err_R[m]["variant"],
                "budget": err_R[m]["budget"],
                "seed": seed_label,
                "records": len(df_R),
                "events": int(df_R["event_id"].nunique()),
                "stations": int(df_R["station_id"].nunique()),
                "W_L": W_L,
                "W_I": W_I,
                "W_T": W_T,
                "W_edge": W_edge,
                "Delta_R_all_s": Delta_R_all,
                "Delta_E_all_s": Delta_E_all,
                "I_all_s": I_all,
                "I_all_ci_low_s": bI["ci_low"],
                "I_all_ci_high_s": bI["ci_high"],
                "I_all_prop_lt_0": bI["prop_lt_0"],
                "H_L_s": H_L,
                "H_L_ci_low_s": bHL["ci_low"],
                "H_L_ci_high_s": bHL["ci_high"],
                "H_L_prop_lt_0": bHL["prop_lt_0"],
                "H_I_s": H_I,
                "H_I_ci_low_s": bHI["ci_low"],
                "H_I_ci_high_s": bHI["ci_high"],
                "H_I_prop_lt_0": bHI["prop_lt_0"],
                "H_T_s": H_T,
                "H_T_ci_low_s": bHT["ci_low"],
                "H_T_ci_high_s": bHT["ci_high"],
                "H_T_prop_lt_0": bHT["prop_lt_0"],
                "H_edge_s": H_edge,
                "H_edge_ci_low_s": bHe["ci_low"],
                "H_edge_ci_high_s": bHe["ci_high"],
                "H_edge_prop_lt_0": bHe["prop_lt_0"],
                "residual_check_s": resid,
                "share_L": share_L,
                "share_L_ci_low": b_shL["ci_low"],
                "share_L_ci_high": b_shL["ci_high"],
                "share_I": share_I,
                "share_I_ci_low": b_shI["ci_low"],
                "share_I_ci_high": b_shI["ci_high"],
                "share_T": share_T,
                "share_T_ci_low": b_shT["ci_low"],
                "share_T_ci_high": b_shT["ci_high"],
                "share_edge": share_edge,
                "share_edge_ci_low": b_she["ci_low"],
                "share_edge_ci_high": b_she["ci_high"],
                "nu_L_s": H_L / W_L,
                "nu_I_s": H_I / W_I,
                "nu_T_s": H_T / W_T,
                "valid_draws": int(bI["valid_draws"]),
                "ci_type": CI_TYPE_LABEL,
            })
    df_decomp = pd.DataFrame(decomp_rows)
    df_decomp.to_csv(out_dir / "E10_full_record_additive_decomposition.csv", index=False)

    # ------------------------------------------------------------------
    # Deliverable 8: E10_all_subsets_summary.csv
    # ------------------------------------------------------------------
    summary_rows: list[dict[str, Any]] = []
    # Gather pooled rows from all, interior, standardized_uniform_12bin, standardized_avg_12bin, edge, leading, trailing
    def _pick_row(df_src: pd.DataFrame, model: str, subset_val: str | None = None, scheme_val: str | None = None) -> pd.Series:
        q = df_src[(df_src["model"] == model) & (df_src["seed"] == "pooled")]
        if subset_val is not None:
            q = q[q["subset"] == subset_val]
        if scheme_val is not None:
            q = q[q["scheme"] == scheme_val]
        core.require(len(q) == 1, f"Expected 1 row for {model} {subset_val} {scheme_val}, got {len(q)}")
        return q.iloc[0]

    for m in MODEL_ORDER:
        for layer_label, kind, key in [
            ("all", "sub", "all"),
            ("interior", "int", "interior"),
            ("standardized_uniform_12bin", "std", "uniform_12bin"),
            ("standardized_avg_12bin", "std", "average_empirical_12bin"),
            ("edge", "edge", "edge"),
            ("leading", "edge", "leading"),
            ("trailing", "edge", "trailing"),
        ]:
            if kind == "sub":
                r = _pick_row(df_all_sub, m, subset_val="all")
                summary_rows.append({
                    "model": m, "tier": r["tier"], "layer_subset": layer_label,
                    "records": int(r["records"]), "events": int(r["events"]), "stations": int(r["stations"]),
                    "MAE_A_R_s": r["MAE_A_R_s"], "MAE_B_R_s": r["MAE_B_R_s"],
                    "Delta_R_s": r["Delta_R_s"], "Delta_R_ci_low_s": r["Delta_R_ci_low_s"], "Delta_R_ci_high_s": r["Delta_R_ci_high_s"],
                    "MAE_A_E_s": r["MAE_A_E_s"], "MAE_B_E_s": r["MAE_B_E_s"],
                    "Delta_E_s": r["Delta_E_s"], "Delta_E_ci_low_s": r["Delta_E_ci_low_s"], "Delta_E_ci_high_s": r["Delta_E_ci_high_s"],
                    "I_rule_s": r["I_rule_s"], "I_rule_ci_low_s": r["I_rule_s_ci_low_s"], "I_rule_ci_high_s": r["I_rule_s_ci_high_s"],
                    "Delta_MedAE_R_s": r["Delta_MedAE_R_s"], "Delta_MedAE_E_s": r["Delta_MedAE_E_s"],
                    "Delta_Q95_R_s": r["Delta_Q95_R_s"], "Delta_Q95_E_s": r["Delta_Q95_E_s"],
                    "Delta_hit_500ms_R": r["Delta_hit_500ms_R"], "Delta_hit_500ms_E": r["Delta_hit_500ms_E"],
                    "Delta_gross_gt1_R": r["Delta_gross_gt1_R"], "Delta_gross_gt1_E": r["Delta_gross_gt1_E"],
                    "Delta_gross_gt2_R": r["Delta_gross_gt2_R"], "Delta_gross_gt2_E": r["Delta_gross_gt2_E"],
                    "sign_reversed": bool(r["sign_reversed"]),
                    "ci_type": CI_TYPE_LABEL,
                })
            elif kind == "int":
                r = _pick_row(df_interior, m, subset_val="interior")
                summary_rows.append({
                    "model": m, "tier": r["tier"], "layer_subset": layer_label,
                    "records": int(r["records"]), "events": int(r["events"]), "stations": int(r["stations"]),
                    "MAE_A_R_s": r["MAE_A_R_s"], "MAE_B_R_s": r["MAE_B_R_s"],
                    "Delta_R_s": r["Delta_R_s"], "Delta_R_ci_low_s": r["Delta_R_ci_low_s"], "Delta_R_ci_high_s": r["Delta_R_ci_high_s"],
                    "MAE_A_E_s": r["MAE_A_E_s"], "MAE_B_E_s": r["MAE_B_E_s"],
                    "Delta_E_s": r["Delta_E_s"], "Delta_E_ci_low_s": r["Delta_E_ci_low_s"], "Delta_E_ci_high_s": r["Delta_E_ci_high_s"],
                    "I_rule_s": r["I_interior_s"], "I_rule_ci_low_s": r["I_interior_s_ci_low_s"], "I_rule_ci_high_s": r["I_interior_s_ci_high_s"],
                    "Delta_MedAE_R_s": r["Delta_MedAE_R_s"], "Delta_MedAE_E_s": r["Delta_MedAE_E_s"],
                    "Delta_Q95_R_s": r["Delta_Q95_R_s"], "Delta_Q95_E_s": r["Delta_Q95_E_s"],
                    "Delta_hit_500ms_R": r["Delta_hit_500ms_R"], "Delta_hit_500ms_E": r["Delta_hit_500ms_E"],
                    "Delta_gross_gt1_R": r["Delta_gross_gt1_R"], "Delta_gross_gt1_E": r["Delta_gross_gt1_E"],
                    "Delta_gross_gt2_R": r["Delta_gross_gt2_R"], "Delta_gross_gt2_E": r["Delta_gross_gt2_E"],
                    "sign_reversed": bool(r["sign_reversed"]),
                    "ci_type": CI_TYPE_LABEL,
                })
            elif kind == "std":
                r = _pick_row(df_std, m, scheme_val=key)
                summary_rows.append({
                    "model": m, "tier": r["tier"], "layer_subset": layer_label,
                    "records": int(r["records"]), "events": int(r["events"]), "stations": int(r["stations"]),
                    "MAE_A_R_s": r["MAE_A_R_std_s"], "MAE_B_R_s": r["MAE_B_R_std_s"],
                    "Delta_R_s": r["Delta_R_std_s"], "Delta_R_ci_low_s": r["Delta_R_std_ci_low_s"], "Delta_R_ci_high_s": r["Delta_R_std_ci_high_s"],
                    "MAE_A_E_s": r["MAE_A_E_std_s"], "MAE_B_E_s": r["MAE_B_E_std_s"],
                    "Delta_E_s": r["Delta_E_std_s"], "Delta_E_ci_low_s": r["Delta_E_std_ci_low_s"], "Delta_E_ci_high_s": r["Delta_E_std_ci_high_s"],
                    "I_rule_s": r["I_standardized_s"], "I_rule_ci_low_s": r["I_standardized_ci_low_s"], "I_rule_ci_high_s": r["I_standardized_ci_high_s"],
                    "Delta_MedAE_R_s": r["Delta_MedAE_R_std_s"], "Delta_MedAE_E_s": r["Delta_MedAE_E_std_s"],
                    "Delta_Q95_R_s": r["Delta_Q95_R_std_s"], "Delta_Q95_E_s": r["Delta_Q95_E_std_s"],
                    "Delta_hit_500ms_R": r["Delta_hit_500ms_R_std"], "Delta_hit_500ms_E": r["Delta_hit_500ms_E_std"],
                    "Delta_gross_gt1_R": r["Delta_gross_gt1_R_std"], "Delta_gross_gt1_E": r["Delta_gross_gt1_E_std"],
                    "Delta_gross_gt2_R": r["Delta_gross_gt2_R_std"], "Delta_gross_gt2_E": r["Delta_gross_gt2_E_std"],
                    "sign_reversed": bool(r["sign_reversed_std"]),
                    "ci_type": CI_TYPE_LABEL,
                })
            else:
                r = _pick_row(df_edge, m, subset_val=key)
                summary_rows.append({
                    "model": m, "tier": r["tier"], "layer_subset": layer_label,
                    "records": int(r["records"]), "events": int(r["events"]), "stations": int(r["stations"]),
                    "MAE_A_R_s": r["MAE_A_R_s"], "MAE_B_R_s": r["MAE_B_R_s"],
                    "Delta_R_s": r["Delta_R_s"], "Delta_R_ci_low_s": r["Delta_R_ci_low_s"], "Delta_R_ci_high_s": r["Delta_R_ci_high_s"],
                    "MAE_A_E_s": r["MAE_A_E_s"], "MAE_B_E_s": r["MAE_B_E_s"],
                    "Delta_E_s": r["Delta_E_s"], "Delta_E_ci_low_s": r["Delta_E_ci_low_s"], "Delta_E_ci_high_s": r["Delta_E_ci_high_s"],
                    "I_rule_s": r["I_rule_s"], "I_rule_ci_low_s": r["I_rule_s_ci_low_s"], "I_rule_ci_high_s": r["I_rule_s_ci_high_s"],
                    "Delta_MedAE_R_s": r["Delta_MedAE_R_s"], "Delta_MedAE_E_s": r["Delta_MedAE_E_s"],
                    "Delta_Q95_R_s": r["Delta_Q95_R_s"], "Delta_Q95_E_s": r["Delta_Q95_E_s"],
                    "Delta_hit_500ms_R": r["Delta_hit_500ms_R"], "Delta_hit_500ms_E": r["Delta_hit_500ms_E"],
                    "Delta_gross_gt1_R": r["Delta_gross_gt1_R"], "Delta_gross_gt1_E": r["Delta_gross_gt1_E"],
                    "Delta_gross_gt2_R": r["Delta_gross_gt2_R"], "Delta_gross_gt2_E": r["Delta_gross_gt2_E"],
                    "sign_reversed": bool(r["sign_reversed"]),
                    "ci_type": CI_TYPE_LABEL,
                })
    pd.DataFrame(summary_rows).to_csv(out_dir / "E10_all_subsets_summary.csv", index=False)

    # ------------------------------------------------------------------
    # Deliverable 9: E10_bootstrap_distributions.csv
    # ------------------------------------------------------------------
    boot_rows: list[dict[str, Any]] = []
    for m in MODEL_ORDER:
        r_all = _pick_row(df_all_sub, m, subset_val="all")
        r_int = _pick_row(df_interior, m, subset_val="interior")
        r_edg = _pick_row(df_edge, m, subset_val="edge")
        r_led = _pick_row(df_edge, m, subset_val="leading")
        r_trl = _pick_row(df_edge, m, subset_val="trailing")
        r_su = _pick_row(df_std, m, scheme_val="uniform_12bin")
        r_sa = _pick_row(df_std, m, scheme_val="average_empirical_12bin")
        r_dc = _pick_row(df_decomp, m)

        j_mae = std_col_idx[f"{m}|pooled|MAE"]
        items = [
            ("Layer0_all", "Delta_R_all_s", float(r_all["Delta_R_s"]), subset_boot_draws["all"][f"{m}|pooled|Delta_R"]),
            ("Layer0_all", "Delta_E_all_s", float(r_all["Delta_E_s"]), subset_boot_draws["all"][f"{m}|pooled|Delta_E"]),
            ("Layer0_all", "I_all_s", float(r_all["I_rule_s"]), subset_boot_draws["all"][f"{m}|pooled|I_rule"]),
            ("Layer1_interior", "Delta_R_interior_s", float(r_int["Delta_R_s"]), subset_boot_draws["interior"][f"{m}|pooled|Delta_R"]),
            ("Layer1_interior", "Delta_E_interior_s", float(r_int["Delta_E_s"]), subset_boot_draws["interior"][f"{m}|pooled|Delta_E"]),
            ("Layer1_interior", "I_interior_s", float(r_int["I_interior_s"]), subset_boot_draws["interior"][f"{m}|pooled|I_rule"]),
            ("Layer2_edge", "Delta_R_edge_s", float(r_edg["Delta_R_s"]), subset_boot_draws["edge"][f"{m}|pooled|Delta_R"]),
            ("Layer2_edge", "Delta_E_edge_s", float(r_edg["Delta_E_s"]), subset_boot_draws["edge"][f"{m}|pooled|Delta_E"]),
            ("Layer2_edge", "I_edge_s", float(r_edg["I_rule_s"]), subset_boot_draws["edge"][f"{m}|pooled|I_rule"]),
            ("Layer2_leading", "Delta_R_leading_s", float(r_led["Delta_R_s"]), subset_boot_draws["leading"][f"{m}|pooled|Delta_R"]),
            ("Layer2_leading", "Delta_E_leading_s", float(r_led["Delta_E_s"]), subset_boot_draws["leading"][f"{m}|pooled|Delta_E"]),
            ("Layer2_leading", "I_leading_s", float(r_led["I_rule_s"]), subset_boot_draws["leading"][f"{m}|pooled|I_rule"]),
            ("Layer2_trailing", "Delta_R_trailing_s", float(r_trl["Delta_R_s"]), subset_boot_draws["trailing"][f"{m}|pooled|Delta_R"]),
            ("Layer2_trailing", "Delta_E_trailing_s", float(r_trl["Delta_E_s"]), subset_boot_draws["trailing"][f"{m}|pooled|Delta_E"]),
            ("Layer2_trailing", "I_trailing_s", float(r_trl["I_rule_s"]), subset_boot_draws["trailing"][f"{m}|pooled|I_rule"]),
            ("Layer3_std_uniform", "Delta_R_std_uniform_s", float(r_su["Delta_R_std_s"]), std_boot["uniform_12bin"]["R"][:, j_mae]),
            ("Layer3_std_uniform", "Delta_E_std_uniform_s", float(r_su["Delta_E_std_s"]), std_boot["uniform_12bin"]["E"][:, j_mae]),
            ("Layer3_std_uniform", "I_std_uniform_s", float(r_su["I_standardized_s"]), std_boot["uniform_12bin"]["I"][:, j_mae]),
            ("Layer3_std_avg", "Delta_R_std_avg_s", float(r_sa["Delta_R_std_s"]), std_boot["average_empirical_12bin"]["R"][:, j_mae]),
            ("Layer3_std_avg", "Delta_E_std_avg_s", float(r_sa["Delta_E_std_s"]), std_boot["average_empirical_12bin"]["E"][:, j_mae]),
            ("Layer3_std_avg", "I_std_avg_s", float(r_sa["I_standardized_s"]), std_boot["average_empirical_12bin"]["I"][:, j_mae]),
            ("Layer4_decomp", "H_L_s", float(r_dc["H_L_s"]), l4_boot[f"{m}|pooled|H_L"]),
            ("Layer4_decomp", "H_I_s", float(r_dc["H_I_s"]), l4_boot[f"{m}|pooled|H_I"]),
            ("Layer4_decomp", "H_T_s", float(r_dc["H_T_s"]), l4_boot[f"{m}|pooled|H_T"]),
            ("Layer4_decomp", "H_edge_s", float(r_dc["H_edge_s"]), l4_boot[f"{m}|pooled|H_edge"]),
        ]
        for layer, estimand, pt, arr in items:
            s = detailed_boot_summary(arr, pt)
            boot_rows.append({
                "model": m,
                "tier": err_R[m]["tier"],
                "layer": layer,
                "estimand": estimand,
                **s,
                "ci_type": CI_TYPE_LABEL,
            })
    pd.DataFrame(boot_rows).to_csv(out_dir / "E10_bootstrap_distributions.csv", index=False)

    # ------------------------------------------------------------------
    # Deliverable 10: E10_model_sensitivity_comparison.csv
    # ------------------------------------------------------------------
    sens_rows: list[dict[str, Any]] = []
    for m in MODEL_ORDER:
        r_all = _pick_row(df_all_sub, m, subset_val="all")
        r_int = _pick_row(df_interior, m, subset_val="interior")
        r_edg = _pick_row(df_edge, m, subset_val="edge")
        r_led = _pick_row(df_edge, m, subset_val="leading")
        r_trl = _pick_row(df_edge, m, subset_val="trailing")
        r_su = _pick_row(df_std, m, scheme_val="uniform_12bin")
        r_sa = _pick_row(df_std, m, scheme_val="average_empirical_12bin")
        r_dc = _pick_row(df_decomp, m)

        # Per-seed checks
        int_seeds = df_interior[(df_interior["model"] == m) & (df_interior["seed"] != "pooled")]
        dc_seeds = df_decomp[(df_decomp["model"] == m) & (df_decomp["seed"] != "pooled")]
        n_seeds_R_pos = int((int_seeds["Delta_R_s"] > 0).sum())
        n_seeds_E_pos = int((int_seeds["Delta_E_s"] > 0).sum())
        n_seeds_int_sign_rev = int(int_seeds["sign_reversed"].sum())
        n_seeds_HT_neg = int((dc_seeds["H_T_s"] < 0).sum())
        n_seeds_Iall_neg = int((dc_seeds["I_all_s"] < 0).sum())

        sens_rows.append({
            "model": m,
            "tier": err_R[m]["tier"],
            "variant": err_R[m]["variant"],
            "budget": err_R[m]["budget"],
            "Delta_R_all_s": r_all["Delta_R_s"],
            "Delta_E_all_s": r_all["Delta_E_s"],
            "I_all_s": r_all["I_rule_s"],
            "I_all_ci_low_s": r_all["I_rule_s_ci_low_s"],
            "I_all_ci_high_s": r_all["I_rule_s_ci_high_s"],
            "Delta_R_interior_s": r_int["Delta_R_s"],
            "Delta_E_interior_s": r_int["Delta_E_s"],
            "I_interior_s": r_int["I_interior_s"],
            "I_interior_ci_low_s": r_int["I_interior_s_ci_low_s"],
            "I_interior_ci_high_s": r_int["I_interior_s_ci_high_s"],
            "Delta_R_std_uniform_s": r_su["Delta_R_std_s"],
            "Delta_E_std_uniform_s": r_su["Delta_E_std_s"],
            "I_std_uniform_s": r_su["I_standardized_s"],
            "I_std_uniform_ci_low_s": r_su["I_standardized_ci_low_s"],
            "I_std_uniform_ci_high_s": r_su["I_standardized_ci_high_s"],
            "I_std_avg_s": r_sa["I_standardized_s"],
            "I_std_avg_ci_low_s": r_sa["I_standardized_ci_low_s"],
            "I_std_avg_ci_high_s": r_sa["I_standardized_ci_high_s"],
            "I_edge_s": r_edg["I_rule_s"],
            "I_edge_ci_low_s": r_edg["I_rule_s_ci_low_s"],
            "I_edge_ci_high_s": r_edg["I_rule_s_ci_high_s"],
            "I_leading_s": r_led["I_rule_s"],
            "I_leading_ci_low_s": r_led["I_rule_s_ci_low_s"],
            "I_leading_ci_high_s": r_led["I_rule_s_ci_high_s"],
            "I_trailing_s": r_trl["I_rule_s"],
            "I_trailing_ci_low_s": r_trl["I_rule_s_ci_low_s"],
            "I_trailing_ci_high_s": r_trl["I_rule_s_ci_high_s"],
            "H_L_s": r_dc["H_L_s"],
            "H_I_s": r_dc["H_I_s"],
            "H_T_s": r_dc["H_T_s"],
            "H_edge_s": r_dc["H_edge_s"],
            "share_L": r_dc["share_L"],
            "share_I": r_dc["share_I"],
            "share_T": r_dc["share_T"],
            "share_edge": r_dc["share_edge"],
            "interior_sign_reversed_pooled": bool(r_int["sign_reversed"]),
            "std_uniform_sign_reversed_pooled": bool(r_su["sign_reversed_std"]),
            "seeds_Delta_R_interior_gt0": n_seeds_R_pos,
            "seeds_Delta_E_interior_gt0": n_seeds_E_pos,
            "seeds_interior_sign_reversed": n_seeds_int_sign_rev,
            "seeds_H_T_lt0": n_seeds_HT_neg,
            "seeds_I_all_lt0": n_seeds_Iall_neg,
            "ci_type": CI_TYPE_LABEL,
        })
    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(out_dir / "E10_model_sensitivity_comparison.csv", index=False)

    # Print summary table to stdout for SLURM log
    print("\n=== E10 SUMMARY (POOLED 3-SEED) ===", flush=True)
    for r in sens_rows:
        print(
            f"{r['model']:16s} | dR_all={r['Delta_R_all_s']:+.4f} dE_all={r['Delta_E_all_s']:+.4f} "
            f"I_all={r['I_all_s']:+.4f} [{r['I_all_ci_low_s']:+.4f},{r['I_all_ci_high_s']:+.4f}] | "
            f"dR_int={r['Delta_R_interior_s']:+.4f} dE_int={r['Delta_E_interior_s']:+.4f} "
            f"I_int={r['I_interior_s']:+.4f} [{r['I_interior_ci_low_s']:+.4f},{r['I_interior_ci_high_s']:+.4f}] | "
            f"I_unif={r['I_std_uniform_s']:+.4f} | "
            f"H_L={r['H_L_s']:+.4f}({100*r['share_L']:+.1f}%) H_I={r['H_I_s']:+.4f}({100*r['share_I']:+.1f}%) "
            f"H_T={r['H_T_s']:+.4f}({100*r['share_T']:+.1f}%)",
            flush=True,
        )
    print(f"\n[E10] All 10 CSV files written to {out_dir} in {time.time()-t0:.2f}s. DONE.", flush=True)


if __name__ == "__main__":
    main()
