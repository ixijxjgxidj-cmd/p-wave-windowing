"""Experiment E9: Evaluation-Weight Sensitivity & Ranking Transition Boundaries.

Computes all 8 required E9 CSV deliverables using the unified core library
(esin_e9_e11_core.py) with exact integer-nanosecond arithmetic, exact hierarchical
event-equal weighting, exact EXP-115 PCG64 crossed event-by-station multiplier
bootstrap (10,000 draws), and exact nonlinear weighted quantiles.

All bootstrap 95% intervals in E9 are exploratory descriptive uncertainty intervals
and do NOT modify or re-run the original 126-test Holm confirmatory family.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
import pandas as pd

# Import unified core library (read-only; never edited)
_REMOTE_LIB = Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_E9_E11_20261220/lib")
_LOCAL_LIB = Path("<ESIN_ROOT>/work/esin_e9_e11_20261220/lib")
_LIB_DIR = _REMOTE_LIB if _REMOTE_LIB.exists() else _LOCAL_LIB
sys.path.insert(0, str(_LIB_DIR))

import esin_e9_e11_core as core  # noqa: E402


FULL_PANELS = ("CRLBD_B", "CEED", "PNSN", "BR", "BR_dense")
ALL_PANELS = ("CRLBD_A",) + FULL_PANELS

PANEL_TO_DOMAIN = {
    "CRLBD_A": ("CRLBD", "CRLBD_B"),
    "CRLBD_B": ("CRLBD", "CRLBD_B"),
    "CEED": ("CEED", "CEED"),
    "PNSN": ("PNSN", "PNSN"),
    "BR": ("BR", "BR"),
    "BR_dense": ("BR", "BR"),
}

SCENARIO_ORDER = (
    "S1_Original_protocol",
    "S2_Interior_only",
    "S3_Equal_segment",
    "S4_Uniform_in_time_real_support",
    "S4b_Uniform_in_time_fine_bins_sensitivity",
    "S5a_Trailing_25pct",
    "S5b_Trailing_50pct",
    "S5c_Trailing_75pct",
    "S6_Trailing_only",
)


def build_fine_bins(df: pd.DataFrame, panel: str) -> tuple[np.ndarray, dict[int, float], int, str]:
    """Build support-matched fine temporal bins over [0.07, 29.93] s with zero extrapolation.

    - Continuous-support full panels (CRLBD_B, CEED, PNSN, BR): 15 ~2s bins
      [0.07,2), [2,4), ..., [26,28), [28,29.93] weighted by bin_width / 29.86.
    - Discrete 19-offset panel (BR_dense): 19 segment-aligned midpoint bins covering
      each discrete target_offset_s with exact span 29.86s (2.93 + 24.00 + 2.93),
      guaranteeing positive support in every bin with zero extrapolation.
    """
    if panel == "BR_dense":
        axis_s = df["target_offset_s"].to_numpy(dtype=np.float64)
        uniq = np.sort(np.unique(axis_s))
        # Partition within each segment [0.07, 3.0), [3.0, 27.0), [27.0, 29.93] using midpoints
        seg_bounds = [(0.07, 3.0), (3.0, 27.0), (27.0, 29.93)]
        widths: list[float] = []
        val_to_bin: dict[float, int] = {}
        b_idx = 0
        for lo, hi in seg_bounds:
            if hi < 29.93:
                pts = uniq[(uniq >= lo - 1e-9) & (uniq < hi - 1e-9)]
            else:
                pts = uniq[(uniq >= lo - 1e-9) & (uniq <= hi + 1e-9)]
            core.require(len(pts) > 0, f"BR_dense empty segment [{lo}, {hi}]")
            mids = [lo] + [0.5 * (float(pts[k]) + float(pts[k + 1])) for k in range(len(pts) - 1)] + [hi]
            for k, pt in enumerate(pts):
                w_bin = mids[k + 1] - mids[k]
                core.require(w_bin > 0, f"Non-positive bin width at {pt}")
                widths.append(w_bin)
                val_to_bin[float(pt)] = b_idx
                b_idx += 1
        core.require(abs(sum(widths) - core.TOTAL_SPAN_S) < 1e-12, "BR_dense fine bin widths != 29.86")
        labels = np.array([val_to_bin[float(v)] for v in axis_s], dtype=np.int32)
        target_q = {k: float(widths[k] / core.TOTAL_SPAN_S) for k in range(len(widths))}
        scheme = "19_discrete_offset_segment_aligned_midpoint_bins_over_0.07_29.93s"
        return labels, target_q, len(widths), scheme

    # Standard 15 bins over [0.07, 29.93] s
    edges_ns = np.array(
        [70_000_000] + [i * 2 * core.SECOND for i in range(1, 15)] + [29_930_000_000],
        dtype=np.int64,
    )
    widths_s = np.diff(edges_ns).astype(np.float64) / core.SECOND
    core.require(abs(float(widths_s.sum()) - core.TOTAL_SPAN_S) < 1e-12, "15-bin widths != 29.86")
    axis_ns = df["p_rel_ns"].to_numpy(dtype=np.int64)
    labels = np.searchsorted(edges_ns[1:-1], axis_ns, side="right").astype(np.int32)
    target_q = {k: float(widths_s[k] / core.TOTAL_SPAN_S) for k in range(len(widths_s))}
    scheme = "15_bins_2s_over_0.07_29.93s"
    return labels, target_q, len(widths_s), scheme


def grouped_crossed_bootstrap(
    events: np.ndarray,
    stations: np.ndarray,
    matrices: tuple[np.ndarray, np.ndarray],
    weights: np.ndarray,
    group_labels: np.ndarray,
    n_groups: int,
    values: np.ndarray,
    workers: int = 20,
    block_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute crossed bootstrap group weights W_g*(b) and group weighted sums K_g*(b).

    Args:
        events: (N,) int64 event draw indices
        stations: (N,) int64 station draw indices
        matrices: (ev_mat, st_mat) each (DRAWS, width) uint8
        weights: (N,) float64 base window weights w_i
        group_labels: (N,) int in 0..n_groups-1
        n_groups: number of groups G
        values: (N, M) float64 values (e.g. diff_s for multiple models/seeds)

    Returns:
        W_star: (DRAWS, G) float64
        K_star: (DRAWS, G, M) float64
    """
    ev_mat, st_mat = matrices
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    n, m = v.shape
    w = np.asarray(weights, dtype=np.float64)

    # Pre-build sparse-by-group coefficient matrix: (N, G + G*M)
    coeffs = np.zeros((n, n_groups * (1 + m)), dtype=np.float64)
    for g in range(n_groups):
        mask = group_labels == g
        if np.any(mask):
            wg = w[mask]
            coeffs[mask, g] = wg
            col0 = n_groups + g * m
            coeffs[mask, col0 : col0 + m] = wg[:, None] * v[mask]

    def _run_block(start: int) -> np.ndarray:
        stop = min(start + block_size, core.DRAWS)
        freq = ev_mat[start:stop, events].astype(np.float64) * st_mat[start:stop, stations]
        return freq @ coeffs

    starts = list(range(0, core.DRAWS, block_size))
    if workers <= 1:
        chunks = [_run_block(s) for s in starts]
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            chunks = list(ex.map(_run_block, starts))
    totals = np.concatenate(chunks, axis=0)
    W_star = totals[:, :n_groups]
    K_star = totals[:, n_groups:].reshape(core.DRAWS, n_groups, m)
    return W_star, K_star


def compute_p_star_draws(
    mu_non_tail_draws: np.ndarray,
    mu_T_draws: np.ndarray,
    tol: float = 1e-12,
) -> np.ndarray:
    """Vectorized 1D ranking-transition solver over bootstrap draws.

    Returns (DRAWS,) float64 with p* in [0, 1] when a valid sign-crossing or exact
    endpoint transition exists, and NaN otherwise.
    """
    out = np.full(mu_non_tail_draws.shape, np.nan, dtype=np.float64)
    finite = np.isfinite(mu_non_tail_draws) & np.isfinite(mu_T_draws)
    denom = mu_non_tail_draws - mu_T_draws
    both_zero = (np.abs(mu_non_tail_draws) <= tol) & (np.abs(mu_T_draws) <= tol)
    valid_denom = finite & (~both_zero) & (np.abs(denom) > tol)
    raw_p = np.full_like(out, np.nan)
    np.divide(mu_non_tail_draws, denom, out=raw_p, where=valid_denom)
    crosses = valid_denom & (raw_p >= -tol) & (raw_p <= 1.0 + tol) & ((mu_non_tail_draws * mu_T_draws) <= tol)
    out[crosses] = np.clip(raw_p[crosses], 0.0, 1.0)
    return out


def sign_label(delta: float, tol: float = 1e-12) -> str:
    if not np.isfinite(delta):
        return "not_applicable"
    if delta > tol:
        return "A_favored"
    if delta < -tol:
        return "B_favored"
    return "zero"


def sign_vs_orig_label(orig_delta: float, scen_delta: float, tol: float = 1e-12) -> str:
    if not np.isfinite(scen_delta) or not np.isfinite(orig_delta):
        return "not_applicable"
    s0 = sign_label(orig_delta, tol)
    s1 = sign_label(scen_delta, tol)
    if s0 == s1:
        return f"same_{s1}"
    if s0 == "A_favored" and s1 == "B_favored":
        return "flipped_A_to_B"
    if s0 == "B_favored" and s1 == "A_favored":
        return "flipped_B_to_A"
    return f"{s0}_to_{s1}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiment E9 full analysis")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_E9_E11_20261220/out_e9"),
    )
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()

    t0 = time.time()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = core.resolve_paths("auto")
    print(f"[E9] Mode={paths['mode']}, out_dir={out_dir}, workers={args.workers}", flush=True)

    # Load reference paired.csv for cross-verification audit
    paired_ref = pd.read_csv(paths["paired_ref"])
    ref_lookup: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for _, row in paired_ref.iterrows():
        if row["seed"] == "pooled":
            key = (str(row["panel"]), str(row["variant"]), int(row["epoch_budget"]), str(row["position_s"]))
            ref_lookup[key] = row.to_dict()

    # Cache resampling matrices by domain (4 domains total)
    domain_cache: dict[str, tuple[tuple[np.ndarray, np.ndarray], tuple[pd.Series, pd.Series]]] = {}

    def get_domain_matrices(panel: str) -> tuple[tuple[np.ndarray, np.ndarray], tuple[pd.Series, pd.Series]]:
        dom, base_panel = PANEL_TO_DOMAIN[panel]
        if dom not in domain_cache:
            print(f"[E9] Loading resampling matrices for domain {dom} (base={base_panel})...", flush=True)
            base_df = core.load_panel_dataframe(base_panel, paths)
            domain_cache[dom] = core.load_resampling_matrices(dom, base_df, paths)
        return domain_cache[dom]

    # Collectors for all 8 deliverables
    seg_rows: list[dict[str, Any]] = []
    tern_rows: list[dict[str, Any]] = []
    curve_rows: list[dict[str, Any]] = []
    trans_rows: list[dict[str, Any]] = []
    scen_rows: list[dict[str, Any]] = []
    ext_rows: list[dict[str, Any]] = []
    boot_int_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    audit_stats: dict[str, Any] = {
        "br_cz40_fig4b_check": {},
        "paired_ref_max_abs_diffs": {
            "Delta_MAE_s": 0.0,
            "MAE_A_s": 0.0,
            "MAE_B_s": 0.0,
            "W_g": 0.0,
            "K_g_s": 0.0,
            "cond_Delta_s": 0.0,
            "ci_low_s": 0.0,
            "ci_high_s": 0.0,
            "MedAE_A_s": 0.0,
            "MedAE_B_s": 0.0,
            "Q95_A_s": 0.0,
            "Q95_B_s": 0.0,
        },
        "paired_ref_checked_rows": 0,
        "internal_consistency_checks": {},
        "s4b_bin_diagnostics": {},
    }

    # Precompute 0.01 ternary grid (5,151 points)
    grid_triples: list[tuple[float, float, float]] = []
    for i_l in range(101):
        for i_i in range(101 - i_l):
            i_t = 100 - i_l - i_i
            grid_triples.append((i_l / 100.0, i_i / 100.0, i_t / 100.0))
    core.require(len(grid_triples) == 5151, f"Expected 5151 ternary points, got {len(grid_triples)}")
    q_grid = np.array(grid_triples, dtype=np.float64)  # (5151, 3)

    p_grid = np.arange(101, dtype=np.float64) / 100.0  # 0.00 .. 1.00

    # Uniform-in-time real support weights over [0.07, 29.93]
    q_uniform_time = (
        core.SEGMENT_SPANS_S["leading"] / core.TOTAL_SPAN_S,
        core.SEGMENT_SPANS_S["interior"] / core.TOTAL_SPAN_S,
        core.SEGMENT_SPANS_S["trailing"] / core.TOTAL_SPAN_S,
    )

    for panel in ALL_PANELS:
        tp = time.time()
        print(f"\n[E9] ===== Processing panel: {panel} =====", flush=True)
        df = core.load_panel_dataframe(panel, paths)
        w_base = df["weight"].to_numpy(dtype=np.float64)
        seg_labels = core.assign_segments(df, panel)
        errs = core.compute_paired_window_errors(df, panel, paths, include_supplementary=True, include_phasenet=True)
        core.require("PhaseNet_dynamic" in errs, f"{panel}: PhaseNet_dynamic missing from loaded models")
        model_names = list(errs.keys())
        print(f"[E9] {panel}: N={len(df)}, models={model_names}", flush=True)

        # Verify CRLBD_A is strictly interior-only
        is_interior_only = panel == "CRLBD_A"
        if is_interior_only:
            core.require(bool(np.all(seg_labels == 1)), "CRLBD_A must have 100% interior windows")

        # Map event_id & station_id into domain resampling matrix indices
        mats, (ev_lookup, st_lookup) = get_domain_matrices(panel)
        ev_idx = ev_lookup.loc[df["event_id"]].to_numpy(dtype=np.int64)
        st_idx = st_lookup.loc[df["station_id"]].to_numpy(dtype=np.int64)

        # Build matrix of per-window diffs for ALL models x (pooled + 3 seeds) = 4 columns per model
        n_models = len(model_names)
        diff_cols = np.empty((len(df), n_models * 4), dtype=np.float64)
        for m_i, mname in enumerate(model_names):
            e = errs[mname]
            diff_cols[:, m_i * 4 + 0] = e["pooled_diff_s"]
            for s_i in range(3):
                diff_cols[:, m_i * 4 + 1 + s_i] = e["diff_ns"][:, s_i].astype(np.float64) / core.SECOND

        # 1) Segment-level crossed bootstrap (single vectorized pass for ALL models + seeds!)
        tb = time.time()
        W_seg_star, K_seg_star = grouped_crossed_bootstrap(
            ev_idx, st_idx, mats, w_base, seg_labels, 3, diff_cols, workers=args.workers, block_size=64
        )
        print(f"[E9] {panel}: 3-segment bootstrap done in {time.time() - tb:.2f}s", flush=True)

        # Total resample weight per draw W_tot*(b) and normalized segment weights W_g_norm*(b)
        W_tot_star = W_seg_star.sum(axis=1)  # (DRAWS,)
        W_seg_norm_star = np.divide(
            W_seg_star,
            W_tot_star[:, None],
            out=np.full_like(W_seg_star, np.nan),
            where=W_tot_star[:, None] > 0.0,
        )

        # Segment means mu_g*(b) = K_g*(b) / W_g*(b): shape (DRAWS, 3, n_models*4)
        mu_seg_star = np.divide(
            K_seg_star,
            W_seg_star[:, :, None],
            out=np.full_like(K_seg_star, np.nan),
            where=W_seg_star[:, :, None] > 0.0,
        )

        # Original protocol Delta*(b) = sum_g K_g*(b) / sum_g W_g*(b)
        K_tot_star = K_seg_star.sum(axis=1)  # (DRAWS, n_models*4)
        delta_orig_star = np.divide(
            K_tot_star,
            W_tot_star[:, None],
            out=np.full_like(K_tot_star, np.nan),
            where=W_tot_star[:, None] > 0.0,
        )

        # 2) Fine-bin bootstrap for S4b (only for the 5 full-segment panels)
        fine_labels = None
        fine_target_q: dict[int, float] = {}
        fine_bin_count = 0
        fine_bin_scheme = "not_applicable_no_edge_support"
        delta_s4b_star = None
        w_s4b = None
        diag_s4b = None
        if not is_interior_only:
            fine_labels, fine_target_q, fine_bin_count, fine_bin_scheme = build_fine_bins(df, panel)
            w_s4b, diag_s4b = core.reweight_by_target_position_distribution(w_base, fine_labels, fine_target_q)
            # Check support counts per bin
            bin_counts = [int((fine_labels == k).sum()) for k in range(fine_bin_count)]
            audit_stats["s4b_bin_diagnostics"][panel] = {
                "bin_count": fine_bin_count,
                "bin_scheme": fine_bin_scheme,
                "min_bin_windows": min(bin_counts),
                "max_bin_windows": max(bin_counts),
                "max_multiplier": diag_s4b["max_multiplier"],
                "ess": diag_s4b["ess"],
                "ess_ratio": diag_s4b["ess_ratio"],
            }
            tb2 = time.time()
            pooled_diffs_only = diff_cols[:, 0::4]  # (N, n_models)
            W_fb_star, K_fb_star = grouped_crossed_bootstrap(
                ev_idx, st_idx, mats, w_base, fine_labels, fine_bin_count, pooled_diffs_only, workers=args.workers, block_size=64
            )
            mu_fb_star = np.divide(
                K_fb_star,
                W_fb_star[:, :, None],
                out=np.full_like(K_fb_star, np.nan),
                where=W_fb_star[:, :, None] > 0.0,
            )
            q_fb_vec = np.array([fine_target_q[k] for k in range(fine_bin_count)], dtype=np.float64)
            # Any draw with any supported bin having W_k*(b)==0 becomes NaN (no extrapolation!)
            delta_s4b_star = np.tensordot(mu_fb_star, q_fb_vec, axes=([1], [0]))  # (DRAWS, n_models)
            print(f"[E9] {panel}: S4b {fine_bin_count}-bin bootstrap done in {time.time() - tb2:.2f}s", flush=True)

        # Process each model on this panel
        for m_i, mname in enumerate(model_names):
            e = errs[mname]
            tier = e["tier"]
            col_pool = m_i * 4

            # ---- Deliverable 1: Segment weights and contributions ----
            contrib = core.compute_segment_contributions(df, e["err_A_ns"], e["err_B_ns"], w_base, seg_labels)
            tot = contrib["_total"]
            sum_w = tot["W_sum"]
            sum_k = tot["K_sum_s"]
            tot_delta = tot["Delta_s"]
            add_res = sum_k - tot_delta
            core.require(abs(add_res) < 1e-12, f"{panel} {mname}: additive residual {add_res}")

            for seg_name in core.SEGMENT_NAMES:
                sc = contrib[seg_name]
                seg_rows.append({
                    "dataset": panel,
                    "model": mname,
                    "tier": tier,
                    "segment": seg_name,
                    "windows": sc["windows"],
                    "events": sc["events"],
                    "stations": sc["stations"],
                    "records": sc["records"],
                    "W_g": sc["W_g"],
                    "K_A_s": sc["K_A_s"],
                    "K_B_s": sc["K_B_s"],
                    "K_g_s": sc["K_g_s"],
                    "mae_A_g_s": sc["mae_A_g_s"],
                    "mae_B_g_s": sc["mae_B_g_s"],
                    "mu_g_s": sc["mu_g_s"],
                    "cond_MAE_A_s": sc["cond_MAE_A_s"],
                    "cond_MAE_B_s": sc["cond_MAE_B_s"],
                    "cond_Delta_s": sc["cond_Delta_s"],
                    "mu_minus_cond_Delta_s": sc["mu_minus_cond_Delta_s"],
                    "total_Delta_s": tot_delta,
                    "sum_W_g": sum_w,
                    "sum_K_g": sum_k,
                    "additive_residual_s": add_res,
                })

            # Audit BR CZ40 against Fig. 4b
            if panel == "BR" and mname == "CZ40":
                br_check = {
                    "W_L_pct": round(contrib["leading"]["W_g"] * 100, 2),
                    "K_L_s": round(contrib["leading"]["K_g_s"], 4),
                    "W_I_pct": round(contrib["interior"]["W_g"] * 100, 2),
                    "K_I_s": round(contrib["interior"]["K_g_s"], 4),
                    "W_T_pct": round(contrib["trailing"]["W_g"] * 100, 2),
                    "K_T_s": round(contrib["trailing"]["K_g_s"], 4),
                    "Delta_s": round(tot_delta, 4),
                }
                audit_stats["br_cz40_fig4b_check"] = br_check
                core.require(br_check["W_L_pct"] == 10.06, f"BR CZ40 W_L mismatch: {br_check}")
                core.require(br_check["K_L_s"] == 0.4304, f"BR CZ40 K_L mismatch: {br_check}")
                core.require(br_check["W_I_pct"] == 80.16, f"BR CZ40 W_I mismatch: {br_check}")
                core.require(br_check["K_I_s"] == 1.6937, f"BR CZ40 K_I mismatch: {br_check}")
                core.require(br_check["W_T_pct"] == 9.78, f"BR CZ40 W_T mismatch: {br_check}")
                core.require(br_check["K_T_s"] == -0.3558, f"BR CZ40 K_T mismatch: {br_check}")
                core.require(br_check["Delta_s"] == 1.7683, f"BR CZ40 Delta mismatch: {br_check}")
                print(f"[E9] AUDIT PASS: BR CZ40 matches Fig. 4b exactly: {br_check}", flush=True)

            # Audit against paired_ref for TCN models
            if mname not in ("PhaseNet_static", "PhaseNet_dynamic"):
                rkey_all = (panel, e["variant"], int(e["budget"]), "all")
                if rkey_all in ref_lookup:
                    rr = ref_lookup[rkey_all]
                    s1_boot = core.summarize_bootstrap_draws(delta_orig_star[:, col_pool])
                    m_orig = core.compute_weighted_metrics(e["err_A_ns"], e["err_B_ns"], w_base, include_quantiles=True)
                    diffs = {
                        "Delta_MAE_s": abs(tot_delta - float(rr["B_minus_A_MAE_s"])),
                        "MAE_A_s": abs(tot["MAE_A_s"] - float(rr["A_MAE_s"])),
                        "MAE_B_s": abs(tot["MAE_B_s"] - float(rr["B_MAE_s"])),
                        "ci_low_s": abs(s1_boot["ci_low"] - float(rr["ci_low_s"])),
                        "ci_high_s": abs(s1_boot["ci_high"] - float(rr["ci_high_s"])),
                        "MedAE_A_s": abs(m_orig["MedAE_A_s"] - float(rr["A_MedAE_s"])),
                        "MedAE_B_s": abs(m_orig["MedAE_B_s"] - float(rr["B_MedAE_s"])),
                        "Q95_A_s": abs(m_orig["Q95_A_s"] - float(rr["A_Q95_s"])),
                        "Q95_B_s": abs(m_orig["Q95_B_s"] - float(rr["B_Q95_s"])),
                    }
                    for dk, dv in diffs.items():
                        audit_stats["paired_ref_max_abs_diffs"][dk] = max(audit_stats["paired_ref_max_abs_diffs"][dk], dv)
                    audit_stats["paired_ref_checked_rows"] += 1
                    for seg_name in core.SEGMENT_NAMES:
                        rkey_s = (panel, e["variant"], int(e["budget"]), seg_name)
                        if rkey_s in ref_lookup:
                            rs = ref_lookup[rkey_s]
                            sc = contrib[seg_name]
                            audit_stats["paired_ref_max_abs_diffs"]["W_g"] = max(
                                audit_stats["paired_ref_max_abs_diffs"]["W_g"],
                                abs(sc["W_g"] - float(rs["weight_share"])),
                            )
                            audit_stats["paired_ref_max_abs_diffs"]["K_g_s"] = max(
                                audit_stats["paired_ref_max_abs_diffs"]["K_g_s"],
                                abs(sc["K_g_s"] - float(rs["K_s"])),
                            )
                            if np.isfinite(sc["cond_Delta_s"]) and pd.notna(rs["B_minus_A_MAE_s"]):
                                audit_stats["paired_ref_max_abs_diffs"]["cond_Delta_s"] = max(
                                    audit_stats["paired_ref_max_abs_diffs"]["cond_Delta_s"],
                                    abs(sc["cond_Delta_s"] - float(rs["B_minus_A_MAE_s"])),
                                )

            W_L = contrib["leading"]["W_g"]
            W_I = contrib["interior"]["W_g"]
            W_T = contrib["trailing"]["W_g"]
            mu_L = contrib["leading"]["mu_g_s"]
            mu_I = contrib["interior"]["mu_g_s"]
            mu_T = contrib["trailing"]["mu_g_s"]
            maeA_L = contrib["leading"]["mae_A_g_s"]
            maeA_I = contrib["interior"]["mae_A_g_s"]
            maeA_T = contrib["trailing"]["mae_A_g_s"]
            maeB_L = contrib["leading"]["mae_B_g_s"]
            maeB_I = contrib["interior"]["mae_B_g_s"]
            maeB_T = contrib["trailing"]["mae_B_g_s"]

            # ---- Deliverable 2: Ternary grid (5 full-segment panels x priority models ONLY) ----
            if (not is_interior_only) and tier == "priority":
                mae_a_vec = np.array([maeA_L, maeA_I, maeA_T], dtype=np.float64)
                mae_b_vec = np.array([maeB_L, maeB_I, maeB_T], dtype=np.float64)
                mu_vec = np.array([mu_L, mu_I, mu_T], dtype=np.float64)
                g_mae_a = q_grid @ mae_a_vec
                g_mae_b = q_grid @ mae_b_vec
                g_delta = q_grid @ mu_vec
                core.require(np.max(np.abs((g_mae_b - g_mae_a) - g_delta)) < 1e-12, f"{panel} {mname}: ternary mismatch")
                for idx_g in range(len(q_grid)):
                    d_val = float(g_delta[idx_g])
                    tern_rows.append({
                        "dataset": panel,
                        "model": mname,
                        "tier": tier,
                        "q_L": float(q_grid[idx_g, 0]),
                        "q_I": float(q_grid[idx_g, 1]),
                        "q_T": float(q_grid[idx_g, 2]),
                        "MAE_A_s": float(g_mae_a[idx_g]),
                        "MAE_B_s": float(g_mae_b[idx_g]),
                        "Delta_s": d_val,
                        "sign": sign_label(d_val),
                    })

            # ---- Deliverables 3, 4, 7: 1D curve, Ranking transitions, Bootstrap intervals (5 full panels) ----
            trans_pooled = None
            p_star_fix_summary = None
            p_star_reest_summary = None
            curve_s5_check: dict[float, dict[str, float]] = {}

            if not is_interior_only:
                r_L = W_L / (W_L + W_I)
                r_I = W_I / (W_L + W_I)

                # Pooled bootstrap segment draws for this model
                muL_d = mu_seg_star[:, 0, col_pool]
                muI_d = mu_seg_star[:, 1, col_pool]
                muT_d = mu_seg_star[:, 2, col_pool]
                # Non-tail draws: fixed empirical r vs re-estimated per draw
                mu_nt_fix_d = r_L * muL_d + r_I * muI_d
                W_nt_star = W_seg_star[:, 0] + W_seg_star[:, 1]
                K_nt_star = K_seg_star[:, 0, col_pool] + K_seg_star[:, 1, col_pool]
                mu_nt_reest_d = np.divide(
                    K_nt_star,
                    W_nt_star,
                    out=np.full_like(K_nt_star, np.nan),
                    where=W_nt_star > 0.0,
                )

                # Deliverable 3: 1D trailing-weight curve for BOTH r_modes
                for r_mode, mu_nt_d in (
                    ("fixed_empirical", mu_nt_fix_d),
                    ("reestimated_per_draw", mu_nt_reest_d),
                ):
                    for p_val in p_grid:
                        qL = float((1.0 - p_val) * r_L)
                        qI = float((1.0 - p_val) * r_I)
                        qT = float(p_val)
                        pt_a = qL * maeA_L + qI * maeA_I + qT * maeA_T
                        pt_b = qL * maeB_L + qI * maeB_I + qT * maeB_T
                        pt_d = qL * mu_L + qI * mu_I + qT * mu_T
                        core.require(abs((pt_b - pt_a) - pt_d) < 1e-12, "1D curve point mismatch")
                        if p_val == 0.0:
                            d_draws = mu_nt_d
                        elif p_val == 1.0:
                            d_draws = muT_d
                        else:
                            d_draws = (1.0 - p_val) * mu_nt_d + p_val * muT_d
                        bs = core.summarize_bootstrap_draws(d_draws)
                        curve_rows.append({
                            "dataset": panel,
                            "model": mname,
                            "tier": tier,
                            "r_mode": r_mode,
                            "p": float(p_val),
                            "q_L": qL,
                            "q_I": qI,
                            "q_T": qT,
                            "MAE_A_s": pt_a,
                            "MAE_B_s": pt_b,
                            "Delta_s": pt_d,
                            "boot_mean": bs["boot_mean"],
                            "boot_sd": bs["boot_sd"],
                            "ci_low": bs["ci_low"],
                            "ci_high": bs["ci_high"],
                            "prop_lt_0": bs["prop_lt_0"],
                            "prop_gt_0": bs["prop_gt_0"],
                            "valid_draws": bs["valid_draws"],
                            "inestimable_draws": bs["inestimable_draws"],
                        })
                        if r_mode == "fixed_empirical" and p_val in (0.25, 0.50, 0.75):
                            curve_s5_check[float(p_val)] = {
                                "Delta_s": pt_d,
                                "ci_low": bs["ci_low"],
                                "ci_high": bs["ci_high"],
                            }

                # Deliverable 4: Ranking transition boundaries (pooled_3seed + 3 individual seeds)
                scopes = [("pooled_3seed", None, col_pool)] + [
                    (f"seed_{sd}", s_i, col_pool + 1 + s_i) for s_i, sd in enumerate(core.SEEDS)
                ]
                for scope_name, s_idx, col_idx in scopes:
                    if s_idx is None:
                        s_mu_L, s_mu_I, s_mu_T = mu_L, mu_I, mu_T
                    else:
                        ea_s = e["err_A_ns"][:, s_idx].astype(np.float64) / core.SECOND
                        eb_s = e["err_B_ns"][:, s_idx].astype(np.float64) / core.SECOND
                        seg_m = core.compute_segment_weighted_means(ea_s, eb_s, w_base, seg_labels)
                        s_mu_L = seg_m["leading"]["mu_g_s"]
                        s_mu_I = seg_m["interior"]["mu_g_s"]
                        s_mu_T = seg_m["trailing"]["mu_g_s"]

                    tr = core.compute_ranking_transition(s_mu_L, s_mu_I, s_mu_T, W_L, W_I, W_T, r_L=r_L, r_I=r_I)
                    # Bootstrap p* draws for this scope (both fixed_r and reestimated_r)
                    s_muL_d = mu_seg_star[:, 0, col_idx]
                    s_muI_d = mu_seg_star[:, 1, col_idx]
                    s_muT_d = mu_seg_star[:, 2, col_idx]
                    s_mu_nt_fix_d = r_L * s_muL_d + r_I * s_muI_d
                    s_K_nt_d = K_seg_star[:, 0, col_idx] + K_seg_star[:, 1, col_idx]
                    s_mu_nt_reest_d = np.divide(
                        s_K_nt_d, W_nt_star, out=np.full_like(s_K_nt_d, np.nan), where=W_nt_star > 0.0
                    )
                    p_fix_d = compute_p_star_draws(s_mu_nt_fix_d, s_muT_d)
                    p_reest_d = compute_p_star_draws(s_mu_nt_reest_d, s_muT_d)
                    ps_fix_sum = core.summarize_bootstrap_draws(p_fix_d)
                    ps_reest_sum = core.summarize_bootstrap_draws(p_reest_d)
                    fin_fix = int(np.sum(np.isfinite(s_mu_nt_fix_d) & np.isfinite(s_muT_d)))
                    fin_reest = int(np.sum(np.isfinite(s_mu_nt_reest_d) & np.isfinite(s_muT_d)))
                    vfrac_fix = float(ps_fix_sum["valid_draws"] / fin_fix) if fin_fix > 0 else float("nan")
                    vfrac_reest = float(ps_reest_sum["valid_draws"] / fin_reest) if fin_reest > 0 else float("nan")

                    trans_rows.append({
                        "dataset": panel,
                        "model": mname,
                        "tier": tier,
                        "scope": scope_name,
                        "status_1d": tr["status_1d"],
                        "has_valid_transition_1d": tr["has_valid_transition_1d"],
                        "p_star": tr["p_star"],
                        "delta_at_p_star_s": tr["delta_at_p_star_s"],
                        "direction_1d": tr["direction_1d"],
                        "mu_L_s": s_mu_L,
                        "mu_I_s": s_mu_I,
                        "mu_T_s": s_mu_T,
                        "mu_non_tail_s": tr["mu_non_tail_s"],
                        "W_L": W_L,
                        "W_I": W_I,
                        "W_T": W_T,
                        "r_L": tr["r_L"],
                        "r_I": tr["r_I"],
                        "margin_p_star_minus_WT": tr["margin_p_star_minus_WT"],
                        "p_star_boot_ci_low": ps_fix_sum["ci_low"],
                        "p_star_boot_ci_high": ps_fix_sum["ci_high"],
                        "p_star_boot_valid_frac": vfrac_fix,
                        "p_star_reest_ci_low": ps_reest_sum["ci_low"],
                        "p_star_reest_ci_high": ps_reest_sum["ci_high"],
                        "p_star_reest_valid_frac": vfrac_reest,
                        "has_ternary_boundary": tr["has_ternary_boundary"],
                        "ternary_status": tr["ternary_status"],
                        "ternary_boundary_endpoints": tr["ternary_boundary_endpoints"],
                        "min_L1_dist_to_boundary": tr["min_L1_dist_to_boundary"],
                        "min_L2_dist_to_boundary": tr["min_L2_dist_to_boundary"],
                    })

                    if scope_name == "pooled_3seed":
                        trans_pooled = tr
                        p_star_fix_summary = (ps_fix_sum, vfrac_fix, p_fix_d)
                        p_star_reest_summary = (ps_reest_sum, vfrac_reest, p_reest_d)

                # Deliverable 7: Bootstrap transition intervals (detailed 10,000-draw summary)
                assert trans_pooled is not None and p_star_fix_summary is not None and p_star_reest_summary is not None
                boot_quantities = [
                    ("mu_L", mu_L, muL_d),
                    ("mu_I", mu_I, muI_d),
                    ("mu_T", mu_T, muT_d),
                    ("mu_non_tail_fixed_r", trans_pooled["mu_non_tail_s"], mu_nt_fix_d),
                    ("mu_non_tail_reest_r", trans_pooled["mu_non_tail_s"], mu_nt_reest_d),
                    ("W_L", W_L, W_seg_norm_star[:, 0]),
                    ("W_I", W_I, W_seg_norm_star[:, 1]),
                    ("W_T", W_T, W_seg_norm_star[:, 2]),
                    ("p_star_fixed_r", trans_pooled["p_star"], p_star_fix_summary[2]),
                    ("p_star_reest_r", trans_pooled["p_star"], p_star_reest_summary[2]),
                    ("Delta_original", tot_delta, delta_orig_star[:, col_pool]),
                ]
                for qname, pt_val, d_arr in boot_quantities:
                    bs = core.summarize_bootstrap_draws(d_arr)
                    boot_int_rows.append({
                        "dataset": panel,
                        "model": mname,
                        "tier": tier,
                        "quantity": qname,
                        "point_estimate": float(pt_val),
                        "boot_mean": bs["boot_mean"],
                        "boot_sd": bs["boot_sd"],
                        "ci_low": bs["ci_low"],
                        "ci_high": bs["ci_high"],
                        "prop_lt_0": bs["prop_lt_0"],
                        "prop_gt_0": bs["prop_gt_0"],
                        "valid_draws": bs["valid_draws"],
                        "inestimable_draws": bs["inestimable_draws"],
                        "valid_frac": float(bs["valid_draws"] / core.DRAWS),
                    })

            # ---- Deliverables 5 & 6: Predefined scenarios & Extended metrics ----
            scen_delta_map: dict[str, float] = {}
            scen_ci_map: dict[str, tuple[float, float]] = {}

            for scen_name in SCENARIO_ORDER:
                if is_interior_only and scen_name not in ("S1_Original_protocol", "S2_Interior_only"):
                    scen_rows.append({
                        "dataset": panel,
                        "model": mname,
                        "tier": tier,
                        "scenario": scen_name,
                        "status": "not_applicable_no_edge_support",
                        "q_L": float("nan"),
                        "q_I": float("nan"),
                        "q_T": float("nan"),
                        "bin_count": 0,
                        "bin_scheme": "not_applicable_no_edge_support",
                        "MAE_A_s": float("nan"),
                        "MAE_B_s": float("nan"),
                        "Delta_MAE_s": float("nan"),
                        "boot_mean": float("nan"),
                        "boot_sd": float("nan"),
                        "ci_low": float("nan"),
                        "ci_high": float("nan"),
                        "prop_lt_0": float("nan"),
                        "prop_gt_0": float("nan"),
                        "valid_draws": 0,
                        "sign_vs_original": "not_applicable",
                        "max_multiplier": float("nan"),
                        "ess": float("nan"),
                        "ess_ratio": float("nan"),
                        "max_weight": float("nan"),
                        "top1pct_mass": float("nan"),
                    })
                    continue

                if scen_name == "S4b_Uniform_in_time_fine_bins_sensitivity":
                    assert w_s4b is not None and diag_s4b is not None and delta_s4b_star is not None
                    w_scen = w_s4b
                    diag = diag_s4b
                    qL, qI, qT = q_uniform_time
                    b_count = fine_bin_count
                    b_scheme = fine_bin_scheme
                    d_draws = delta_s4b_star[:, m_i]
                else:
                    if scen_name == "S1_Original_protocol":
                        q_tuple = (W_L, W_I, W_T)
                        d_draws = delta_orig_star[:, col_pool]
                        b_count = 1 if is_interior_only else 3
                        b_scheme = "original_protocol_empirical"
                    elif scen_name == "S2_Interior_only":
                        q_tuple = (0.0, 1.0, 0.0)
                        d_draws = mu_seg_star[:, 1, col_pool]
                        b_count = 1
                        b_scheme = "segment_interior_only"
                    elif scen_name == "S3_Equal_segment":
                        q_tuple = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
                        d_draws = (mu_seg_star[:, 0, col_pool] + mu_seg_star[:, 1, col_pool] + mu_seg_star[:, 2, col_pool]) / 3.0
                        b_count = 3
                        b_scheme = "3_segment_equal"
                    elif scen_name == "S4_Uniform_in_time_real_support":
                        q_tuple = q_uniform_time
                        d_draws = (
                            q_tuple[0] * mu_seg_star[:, 0, col_pool]
                            + q_tuple[1] * mu_seg_star[:, 1, col_pool]
                            + q_tuple[2] * mu_seg_star[:, 2, col_pool]
                        )
                        b_count = 3
                        b_scheme = "3_segment_uniform_in_time_0.07_29.93s"
                    elif scen_name in ("S5a_Trailing_25pct", "S5b_Trailing_50pct", "S5c_Trailing_75pct"):
                        p_map = {"S5a_Trailing_25pct": 0.25, "S5b_Trailing_50pct": 0.50, "S5c_Trailing_75pct": 0.75}
                        p_s = p_map[scen_name]
                        rL = W_L / (W_L + W_I)
                        rI = W_I / (W_L + W_I)
                        q_tuple = ((1.0 - p_s) * rL, (1.0 - p_s) * rI, p_s)
                        d_draws = (
                            (1.0 - p_s) * (rL * mu_seg_star[:, 0, col_pool] + rI * mu_seg_star[:, 1, col_pool])
                            + p_s * mu_seg_star[:, 2, col_pool]
                        )
                        b_count = 3
                        b_scheme = f"3_segment_trailing_{int(p_s*100)}pct_fixed_r"
                    elif scen_name == "S6_Trailing_only":
                        q_tuple = (0.0, 0.0, 1.0)
                        d_draws = mu_seg_star[:, 2, col_pool]
                        b_count = 1
                        b_scheme = "segment_trailing_only"
                    else:
                        raise ValueError(f"Unexpected scenario {scen_name}")

                    qL, qI, qT = q_tuple
                    target_q_seg = {0: qL, 1: qI, 2: qT}
                    w_scen, diag = core.reweight_by_target_position_distribution(w_base, seg_labels, target_q_seg)

                # Compute exact full metrics including exact nonlinear weighted MedAE & Q95!
                met = core.compute_weighted_metrics(e["err_A_ns"], e["err_B_ns"], w_scen, include_quantiles=True)
                bs = core.summarize_bootstrap_draws(d_draws)

                # Verify S5a/b/c match 1D curve exactly
                if scen_name in ("S5a_Trailing_25pct", "S5b_Trailing_50pct", "S5c_Trailing_75pct"):
                    p_chk = {"S5a_Trailing_25pct": 0.25, "S5b_Trailing_50pct": 0.50, "S5c_Trailing_75pct": 0.75}[scen_name]
                    ref_c = curve_s5_check[p_chk]
                    core.require(abs(met["Delta_MAE_s"] - ref_c["Delta_s"]) < 1e-12, f"{panel} {mname} {scen_name} Delta mismatch vs 1D curve")
                    core.require(abs(bs["ci_low"] - ref_c["ci_low"]) < 1e-12, f"{panel} {mname} {scen_name} CI low mismatch vs 1D curve")
                    core.require(abs(bs["ci_high"] - ref_c["ci_high"]) < 1e-12, f"{panel} {mname} {scen_name} CI high mismatch vs 1D curve")

                # Verify S1 == S2 on CRLBD_A
                if is_interior_only and scen_name == "S2_Interior_only":
                    core.require(abs(met["Delta_MAE_s"] - scen_delta_map["S1_Original_protocol"]) < 1e-12, "CRLBD_A S1 != S2")

                scen_delta_map[scen_name] = met["Delta_MAE_s"]
                scen_ci_map[scen_name] = (bs["ci_low"], bs["ci_high"])

                scen_rows.append({
                    "dataset": panel,
                    "model": mname,
                    "tier": tier,
                    "scenario": scen_name,
                    "status": "supported",
                    "q_L": qL,
                    "q_I": qI,
                    "q_T": qT,
                    "bin_count": b_count,
                    "bin_scheme": b_scheme,
                    "MAE_A_s": met["MAE_A_s"],
                    "MAE_B_s": met["MAE_B_s"],
                    "Delta_MAE_s": met["Delta_MAE_s"],
                    "boot_mean": bs["boot_mean"],
                    "boot_sd": bs["boot_sd"],
                    "ci_low": bs["ci_low"],
                    "ci_high": bs["ci_high"],
                    "prop_lt_0": bs["prop_lt_0"],
                    "prop_gt_0": bs["prop_gt_0"],
                    "valid_draws": bs["valid_draws"],
                    "sign_vs_original": sign_vs_orig_label(tot_delta, met["Delta_MAE_s"]),
                    "max_multiplier": diag["max_multiplier"],
                    "ess": diag["ess"],
                    "ess_ratio": diag["ess_ratio"],
                    "max_weight": diag["max_weight"],
                    "top1pct_mass": diag["top1pct_mass"],
                })

                ext_rows.append({
                    "dataset": panel,
                    "model": mname,
                    "tier": tier,
                    "scenario": scen_name,
                    "MAE_A_s": met["MAE_A_s"],
                    "MAE_B_s": met["MAE_B_s"],
                    "Delta_MAE_s": met["Delta_MAE_s"],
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
                    "MedAE_A_s": met["MedAE_A_s"],
                    "MedAE_B_s": met["MedAE_B_s"],
                    "Delta_MedAE_s": met["Delta_MedAE_s"],
                    "Q95_A_s": met["Q95_A_s"],
                    "Q95_B_s": met["Q95_B_s"],
                    "Delta_Q95_s": met["Delta_Q95_s"],
                })

            # ---- Deliverable 8: Protocol sensitivity summary ----
            orig_ci = scen_ci_map["S1_Original_protocol"]
            if is_interior_only:
                summary_rows.append({
                    "dataset": panel,
                    "model": mname,
                    "tier": tier,
                    "W_L": W_L,
                    "W_I": W_I,
                    "W_T": W_T,
                    "Delta_original_s": tot_delta,
                    "Delta_original_ci_low": orig_ci[0],
                    "Delta_original_ci_high": orig_ci[1],
                    "p_star": float("nan"),
                    "p_star_ci_low": float("nan"),
                    "p_star_ci_high": float("nan"),
                    "p_star_valid_frac": float("nan"),
                    "margin_p_star_minus_WT": float("nan"),
                    "Delta_S2_interior_s": scen_delta_map["S2_Interior_only"],
                    "Delta_S4_uniform_time_s": float("nan"),
                    "Delta_S4b_fine_bins_s": float("nan"),
                    "Delta_S3_equal_seg_s": float("nan"),
                    "Delta_S6_trailing_only_s": float("nan"),
                    "flips_under_interior_only": False,
                    "flips_under_uniform_in_time": "not_applicable_no_edge_support",
                    "flips_under_equal_segment": "not_applicable_no_edge_support",
                    "flips_under_trailing_only": "not_applicable_no_edge_support",
                    "min_L1_dist_to_boundary": float("nan"),
                    "min_L2_dist_to_boundary": float("nan"),
                    "status_1d": "not_applicable_no_edge_support",
                    "ternary_status": "not_applicable_no_edge_support",
                })
            else:
                assert trans_pooled is not None and p_star_fix_summary is not None
                ps_s, ps_vf, _ = p_star_fix_summary
                d_s2 = scen_delta_map["S2_Interior_only"]
                d_s4 = scen_delta_map["S4_Uniform_in_time_real_support"]
                d_s4b = scen_delta_map["S4b_Uniform_in_time_fine_bins_sensitivity"]
                d_s3 = scen_delta_map["S3_Equal_segment"]
                d_s6 = scen_delta_map["S6_Trailing_only"]
                s_orig = sign_label(tot_delta)
                summary_rows.append({
                    "dataset": panel,
                    "model": mname,
                    "tier": tier,
                    "W_L": W_L,
                    "W_I": W_I,
                    "W_T": W_T,
                    "Delta_original_s": tot_delta,
                    "Delta_original_ci_low": orig_ci[0],
                    "Delta_original_ci_high": orig_ci[1],
                    "p_star": trans_pooled["p_star"],
                    "p_star_ci_low": ps_s["ci_low"],
                    "p_star_ci_high": ps_s["ci_high"],
                    "p_star_valid_frac": ps_vf,
                    "margin_p_star_minus_WT": trans_pooled["margin_p_star_minus_WT"],
                    "Delta_S2_interior_s": d_s2,
                    "Delta_S4_uniform_time_s": d_s4,
                    "Delta_S4b_fine_bins_s": d_s4b,
                    "Delta_S3_equal_seg_s": d_s3,
                    "Delta_S6_trailing_only_s": d_s6,
                    "flips_under_interior_only": sign_label(d_s2) != s_orig,
                    "flips_under_uniform_in_time": sign_label(d_s4) != s_orig,
                    "flips_under_equal_segment": sign_label(d_s3) != s_orig,
                    "flips_under_trailing_only": sign_label(d_s6) != s_orig,
                    "min_L1_dist_to_boundary": trans_pooled["min_L1_dist_to_boundary"],
                    "min_L2_dist_to_boundary": trans_pooled["min_L2_dist_to_boundary"],
                    "status_1d": trans_pooled["status_1d"],
                    "ternary_status": trans_pooled["ternary_status"],
                })

        print(f"[E9] Completed panel {panel} in {time.time() - tp:.2f}s", flush=True)

    # Save all 8 CSV deliverables
    outputs = {
        "E9_segment_weights_and_contributions.csv": pd.DataFrame(seg_rows),
        "E9_ternary_grid_results.csv": pd.DataFrame(tern_rows),
        "E9_1d_trailing_weight_curve.csv": pd.DataFrame(curve_rows),
        "E9_ranking_transition_boundaries.csv": pd.DataFrame(trans_rows),
        "E9_predefined_weighting_scenarios.csv": pd.DataFrame(scen_rows),
        "E9_extended_metrics_reweighted.csv": pd.DataFrame(ext_rows),
        "E9_bootstrap_transition_intervals.csv": pd.DataFrame(boot_int_rows),
        "E9_protocol_sensitivity_summary.csv": pd.DataFrame(summary_rows),
    }

    # Final integrity assertions across all outputs
    df_tern = outputs["E9_ternary_grid_results.csv"]
    df_curve = outputs["E9_1d_trailing_weight_curve.csv"]
    df_trans = outputs["E9_ranking_transition_boundaries.csv"]
    df_scen = outputs["E9_predefined_weighting_scenarios.csv"]
    core.require("CRLBD_A" not in set(df_tern["dataset"]), "CRLBD_A leaked into ternary grid!")
    core.require("CRLBD_A" not in set(df_curve["dataset"]), "CRLBD_A leaked into 1D curve!")
    core.require("CRLBD_A" not in set(df_trans["dataset"]), "CRLBD_A leaked into transition boundaries!")
    crlbd_a_edge = df_scen[(df_scen["dataset"] == "CRLBD_A") & (~df_scen["scenario"].isin(["S1_Original_protocol", "S2_Interior_only"]))]
    core.require(bool((crlbd_a_edge["status"] == "not_applicable_no_edge_support").all()), "CRLBD_A edge scenarios not properly marked")

    # Verify paired_ref max abs diffs are < 1e-11
    for k, v in audit_stats["paired_ref_max_abs_diffs"].items():
        core.require(v < 1e-11, f"paired_ref mismatch on {k}: {v}")

    audit_stats["internal_consistency_checks"] = {
        "crlbd_a_excluded_from_ternary_and_1d": True,
        "crlbd_a_edge_scenarios_marked_not_applicable": True,
        "s5_curve_exact_match": True,
        "all_paired_ref_diffs_lt_1e11": True,
        "row_counts": {fname: int(len(df_o)) for fname, df_o in outputs.items()},
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    for fname, df_o in outputs.items():
        p_out = out_dir / fname
        df_o.to_csv(p_out, index=False)
        print(f"[E9] Wrote {p_out} ({len(df_o)} rows)", flush=True)

    audit_path = out_dir / "e9_audit_summary.json"
    audit_path.write_text(json.dumps(audit_stats, indent=2), encoding="utf-8")
    print(f"[E9] Wrote {audit_path}", flush=True)
    print(f"[E9] ALL DONE in {time.time() - t0:.2f}s!", flush=True)
    print(json.dumps(audit_stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
