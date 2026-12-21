#!/usr/bin/env python3
"""Audited HPC recomputation for the three ESIN 2026-12-21 manuscript revisions.

Block 1 (Item 2): Unified fixed-base-weight 10,000-draw crossed Poisson(1) bootstrap
  (canonical draws.json seeds 2026121701..2026121704) across:
  - Table 4 Part (a) & Fig. 3b rows 1-5 (CZ40, C40, Z40, PhaseNet_static, PhaseNet_dynamic + 20ep)
  - Fig. 3b rows 6-7, Table S5.7, OR5 §4.1 (E8 Matched-C full, no-time, H_s / delta_time,
    segment K_g, both_edges reduction_pct, CRLBD_swap across all 5 panels)
  - Table S3.2 (Static & Dynamic PhaseNet [7,2993] and [0,3000] across CEED, PNSN, BR, BR_dense)
  - Table S3.3 (Static PhaseNet segment decomposition on CEED and PNSN)

Block 2 (Item 3): Unconditional extended-real 95% intervals (2.5th / 97.5th percentiles across
  all 10,000 canonical draws, mapping mu_non_tail > 0 & mu_T >= 0 to +inf, mu_non_tail <= 0 &
  mu_T < 0 to -inf) for BR / BR_dense p* in:
  - E9 ranking transition boundaries (Table 5, BR & BR_dense, all 8 models, pooled + per-seed,
    both fixed_r and reestimated_r)
  - E11 LOSO folds (BR_fixed & BR_dense, all 8 models, full + 13 folds, recomputed & fixed weights)

Block 3 (Item 1): BR PhaseNet matched-detection-rate operating curves & 10,000-draw crossed
  Poisson(1) paired bootstrap (canonical BR seed 2026121702) for Static and Dynamic PhaseNet:
  - All 14 same-tau thresholds (all, leading, interior, trailing)
  - Key discrete matched-detection-rate pairs (incl. Static B@0.15 vs A@0.10, B@0.50 vs A@0.40;
    Dynamic B@0.40 vs A@0.40) across all/leading/interior/trailing + per-seed values
  - Exact continuous quantile-matched detection-rate grid D in [2%..50%] from raw P_max_probability
    + exact crossover detection rate on both 14-point piecewise-linear and continuous curves.
"""
from __future__ import annotations

import concurrent.futures
import glob
import hashlib
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "<HPC_PROJECTS_ROOT>/JEPA_ESIN_E9_E11_20261220/lib")
import esin_e9_e11_core as core

SEEDS = (20261106, 20261107, 20261108)
DRAWS = 10_000
BLOCK = 250
SECOND = 1_000_000_000.0
GRID = np.array([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90]) / 100.0

E8_DIR = Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_V2_20261220/E8/cpu_results/1436116")
E5_EVAL_DIR = Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_V2_20261220/E5/eval")
OUT_E9_REF = Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_E9_E11_20261220/out_e9")
OUT_E11_REF = Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_E9_E11_20261220/out_e11")

E5_EPOCHS = {
    ("Static", "A", 20261106): 10,
    ("Static", "A", 20261107): 16,
    ("Static", "A", 20261108): 13,
    ("Static", "B", 20261106): 15,
    ("Static", "B", 20261107): 6,
    ("Static", "B", 20261108): 15,
    ("Dynamic", "A", 20261106): 40,
    ("Dynamic", "A", 20261107): 34,
    ("Dynamic", "A", 20261108): 40,
    ("Dynamic", "B", 20261106): 38,
    ("Dynamic", "B", 20261107): 38,
    ("Dynamic", "B", 20261108): 19,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def eq1_weights(df: pd.DataFrame) -> np.ndarray:
    """Exact Eq. (1) hierarchical event-equal weights."""
    n_ev = df["event_id"].nunique()
    if n_ev == 0:
        return np.zeros(len(df), dtype=np.float64)
    rec_per_ev = df.groupby("event_id", sort=False)["record_id"].transform("nunique").to_numpy(np.float64)
    win_per_rec = df.groupby(["event_id", "record_id"], sort=False)["window_id"].transform("size").to_numpy(np.float64)
    w = 1.0 / (float(n_ev) * rec_per_ev * win_per_rec)
    assert abs(float(w.sum()) - 1.0) < 1e-12, f"weights sum={w.sum()}"
    return w


def seg_masks(p_rel_ns: np.ndarray) -> dict[str, np.ndarray]:
    lead = p_rel_ns < 3_000_000_000
    inter = (p_rel_ns >= 3_000_000_000) & (p_rel_ns < 27_000_000_000)
    trail = p_rel_ns >= 27_000_000_000
    return {
        "all": np.ones(len(p_rel_ns), dtype=bool),
        "leading": lead,
        "interior": inter,
        "trailing": trail,
        "both_edges": lead | trail,
    }


def extended_real_quantiles(arr: np.ndarray, qs=(0.025, 0.975)) -> tuple[float, ...]:
    """Exact linear-interpolated quantiles on extended reals [-inf, +inf], ignoring NaN."""
    a = np.asarray(arr, dtype=np.float64)
    a = a[~np.isnan(a)]
    m = len(a)
    if m == 0:
        return tuple(float("nan") for _ in qs)
    s = np.sort(a)  # -inf first, finite middle, +inf last
    out = []
    for q in qs:
        pos = q * (m - 1)
        lo = int(np.floor(pos))
        hi = int(np.ceil(pos))
        frac = pos - lo
        v_lo, v_hi = float(s[lo]), float(s[hi])
        if lo == hi or v_lo == v_hi:
            out.append(v_lo)
        elif np.isfinite(v_lo) and np.isfinite(v_hi):
            out.append(v_lo + frac * (v_hi - v_lo))
        else:
            # One endpoint is +-inf and frac in (0, 1)
            if frac == 0.0:
                out.append(v_lo)
            elif frac == 1.0:
                out.append(v_hi)
            elif np.isposinf(v_hi):
                out.append(float("inf"))
            elif np.isneginf(v_lo):
                out.append(float("-inf"))
            else:
                out.append(float("nan"))
    return tuple(out)


def summarize_finite(draws: np.ndarray) -> dict[str, float]:
    d = np.asarray(draws, dtype=np.float64)
    fin = np.isfinite(d)
    valid = d[fin]
    if len(valid) == 0:
        return dict(ci_low=float("nan"), ci_high=float("nan"), boot_mean=float("nan"),
                    boot_sd=float("nan"), valid_draws=0, invalid_draws=len(d))
    lo, hi = np.quantile(valid, [0.025, 0.975], method="linear")
    return dict(
        ci_low=float(lo),
        ci_high=float(hi),
        boot_mean=float(np.mean(valid)),
        boot_sd=float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.0,
        valid_draws=int(len(valid)),
        invalid_draws=int(len(d) - len(valid)),
    )


def summarize_p_star_extended(mu_nt: np.ndarray, mu_T: np.ndarray) -> dict[str, float]:
    """Classify all draws and compute both unconditional extended-real and conditional CIs."""
    nt = np.asarray(mu_nt, dtype=np.float64)
    t = np.asarray(mu_T, dtype=np.float64)
    n_total = len(nt)
    fin = np.isfinite(nt) & np.isfinite(t)
    n_zero_mass = int(np.sum(~fin))

    crossing_pos = fin & (nt > 0.0) & (t < 0.0)  # A favored at p=0, B favored at p=1
    gt_100 = fin & (nt > 0.0) & (t >= 0.0)       # A favored even at p=1 -> +inf (>100%)
    lt_0 = fin & (nt <= 0.0) & (t < 0.0)         # B favored even at p=0 -> -inf (<0%)
    zero_both = fin & (nt == 0.0) & (t == 0.0)
    reversed_cross = fin & (nt < 0.0) & (t > 0.0)
    # Also check (nt == 0) & (t > 0) -> p* = 0? Classify explicitly
    boundary_zero_pos = fin & (nt == 0.0) & (t > 0.0)

    ext_vals = np.full(n_total, np.nan, dtype=np.float64)
    cond_vals = np.full(n_total, np.nan, dtype=np.float64)

    if np.any(crossing_pos):
        p_c = nt[crossing_pos] / (nt[crossing_pos] - t[crossing_pos])
        ext_vals[crossing_pos] = p_c
        cond_vals[crossing_pos] = p_c
    if np.any(reversed_cross):
        p_r = nt[reversed_cross] / (nt[reversed_cross] - t[reversed_cross])
        cond_vals[reversed_cross] = p_r
        ext_vals[reversed_cross] = p_r
    ext_vals[gt_100] = np.inf
    ext_vals[lt_0] = -np.inf
    if np.any(boundary_zero_pos):
        ext_vals[boundary_zero_pos] = 0.0
        cond_vals[boundary_zero_pos] = 0.0

    uncond_lo, uncond_hi = extended_real_quantiles(ext_vals, (0.025, 0.975))
    cond_lo, cond_hi = extended_real_quantiles(cond_vals, (0.025, 0.975))

    return dict(
        n_total=n_total,
        n_crossing=int(np.sum(crossing_pos)),
        n_gt_100pct=int(np.sum(gt_100)),
        n_lt_0pct=int(np.sum(lt_0)),
        n_reversed=int(np.sum(reversed_cross)),
        n_zero_both=int(np.sum(zero_both)),
        n_zero_mass=n_zero_mass,
        uncond_ci_low=uncond_lo,
        uncond_ci_high=uncond_hi,
        cond_ci_low=cond_lo,
        cond_ci_high=cond_hi,
        valid_frac_crossing=float(np.sum(crossing_pos) / (n_total - n_zero_mass)) if (n_total - n_zero_mass) > 0 else float("nan"),
    )


def pair_crossed_sums(
    ev_idx: np.ndarray,
    st_idx: np.ndarray,
    mat_values: np.ndarray,
    ev_mat: np.ndarray,
    st_mat: np.ndarray,
    workers: int = 32,
) -> np.ndarray:
    """Exact crossed Poisson(1) draw sums: sum_i (u_{e(i)} * v_{s(i)} * mat_values[i, :]).

    Groups rows by unique (ev_idx, st_idx) pair first for exactness and BLAS speed.
    Returns array of shape (DRAWS, mat_values.shape[1]).
    """
    n_rows, n_cols = mat_values.shape
    max_st = int(st_idx.max()) + 1
    keys = ev_idx.astype(np.int64) * max_st + st_idx.astype(np.int64)
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    p = len(uniq_keys)
    p_ev = (uniq_keys // max_st).astype(np.int64)
    p_st = (uniq_keys % max_st).astype(np.int64)

    pair_mat = np.zeros((p, n_cols), dtype=np.float64)
    np.add.at(pair_mat, inv, mat_values)

    n_draws = ev_mat.shape[0]
    out = np.empty((n_draws, n_cols), dtype=np.float64)

    def _chunk(start: int):
        end = min(start + BLOCK, n_draws)
        mult = ev_mat[start:end, p_ev].astype(np.float64) * st_mat[start:end, p_st].astype(np.float64)
        out[start:end] = mult @ pair_mat

    starts = list(range(0, n_draws, BLOCK))
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(starts))) as ex:
        list(ex.map(_chunk, starts))
    return out


def load_e5_npz(regime: str, arm: str, seed: int, panel: str) -> tuple[Path, dict[str, np.ndarray]]:
    ep = E5_EPOCHS[(regime, arm, seed)]
    hits = glob.glob(str(E5_EVAL_DIR / f"{regime}_{arm}_{seed}" / "*" / f"{panel}_epoch{ep}.npz"))
    assert len(hits) == 1, f"Expected 1 E5 NPZ for {(regime, arm, seed, panel, ep)}, got {hits}"
    p = Path(hits[0])
    d = np.load(p)
    return p, {k: d[k] for k in d.files}


def main():
    t0 = time.perf_counter()
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", "32"))
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("./out")
    out_dir.mkdir(parents=True, exist_ok=True)

    paths = core.resolve_paths("hpc")
    # Mandatory existence check for canonical draws & voltage
    for req_key in ("draws_json", "voltage", "ceed_component", "ceed_station"):
        assert paths[req_key].exists(), f"Missing canonical path: {req_key} -> {paths[req_key]}"

    print(f"[INFO] Host={socket.gethostname()} Job={os.environ.get('SLURM_JOB_ID','local')} Workers={workers}", flush=True)

    # Load canonical base dataframes & resampling matrices (verifying draws.json SHA-256!)
    base_dfs = {}
    for panel in ("CRLBD_A", "CRLBD_B", "CEED", "PNSN", "BR", "BR_dense"):
        base_dfs[panel] = core.load_panel_dataframe(panel, paths)
        print(f"[INFO] Loaded base {panel}: {len(base_dfs[panel])} rows", flush=True)

    matrices = {}
    lookups = {}
    for domain, ref_panel in (("CRLBD", "CRLBD_A"), ("CEED", "CEED"), ("PNSN", "PNSN"), ("BR", "BR")):
        mat, lkp = core.load_resampling_matrices(domain, base_dfs[ref_panel], paths)
        matrices[domain] = mat
        lookups[domain] = lkp
        print(f"[INFO] Verified canonical draws.json matrices for {domain}: ev={mat[0].shape} st={mat[1].shape}", flush=True)

    def get_indices(panel: str, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dom = "CRLBD" if panel.startswith("CRLBD") else ("BR" if panel.startswith("BR") else panel)
        ev_lkp, st_lkp = lookups[dom]
        ev_idx = ev_lkp.loc[df["event_id"]].to_numpy(np.int64)
        st_idx = st_lkp.loc[df["station_id"]].to_numpy(np.int64)
        return ev_idx, st_idx, matrices[dom][0], matrices[dom][1]

    checks = {}

    # =========================================================================
    # BLOCK 1A: Table 4 & Fig. 3b rows 1-5 (All 8 canonical models on CEED, PNSN, BR)
    # =========================================================================
    print("\n=== BLOCK 1A: Table 4 & Fig. 3b Primary Models (Unified 10k Fixed-Base) ===", flush=True)
    e9_ref = pd.read_csv(OUT_E9_REF / "E9_predefined_weighting_scenarios.csv")
    e9_s1 = e9_ref[e9_ref["scenario"] == "S1_Original_protocol"].set_index(["dataset", "model"])
    paired_ref = pd.read_csv(paths["paired_ref"])

    t4_rows = []
    max_e9_diff = 0.0
    for panel in ("CEED", "PNSN", "BR"):
        df = base_dfs[panel]
        w = df["weight"].to_numpy(np.float64)
        ev_idx, st_idx, ev_mat, st_mat = get_indices(panel, df)
        models = core.compute_paired_window_errors(df, panel, paths, include_supplementary=True, include_phasenet=True)

        m_names = list(models.keys())
        # Stack: [w, w*errA_m0, w*errB_m0, w*diff_m0, ...]
        cols = [w]
        for m in m_names:
            ea = models[m]["err_A_ns"].astype(np.float64).mean(axis=1) / SECOND
            eb = models[m]["err_B_ns"].astype(np.float64).mean(axis=1) / SECOND
            cols.extend([w * ea, w * eb, w * (eb - ea)])
        val_mat = np.column_stack(cols)
        sums = pair_crossed_sums(ev_idx, st_idx, val_mat, ev_mat, st_mat, workers=workers)
        denom = sums[:, 0]
        valid = denom > 0.0

        for idx_m, m in enumerate(m_names):
            c0 = 1 + 3 * idx_m
            ea_pt = float(val_mat[:, c0].sum())
            eb_pt = float(val_mat[:, c0 + 1].sum())
            d_pt = float(val_mat[:, c0 + 2].sum())
            d_draws = np.full(DRAWS, np.nan)
            d_draws[valid] = sums[valid, c0 + 2] / denom[valid]
            bs = summarize_finite(d_draws)
            # Cross-check against E9 S1_Original_protocol
            ref = e9_s1.loc[(panel, m)]
            diff_pt = abs(d_pt - float(ref["Delta_MAE_s"]))
            diff_lo = abs(bs["ci_low"] - float(ref["ci_low"]))
            diff_hi = abs(bs["ci_high"] - float(ref["ci_high"]))
            max_e9_diff = max(max_e9_diff, diff_pt, diff_lo, diff_hi)
            assert max(diff_pt, diff_lo, diff_hi) < 1e-12, f"E9 parity fail {panel} {m}: {diff_pt}, {diff_lo}, {diff_hi}"
            t4_rows.append(dict(
                panel=panel, model=m, decoder="restricted_7_2993",
                A_MAE_s=ea_pt, B_MAE_s=eb_pt, Delta_s=d_pt,
                ci_low_s=bs["ci_low"], ci_high_s=bs["ci_high"],
                draws=DRAWS, valid_draws=bs["valid_draws"],
                method="crossed_poisson_fixed_base_weight",
            ))
    pd.DataFrame(t4_rows).to_csv(out_dir / "unified_table4_primary_10k.csv", index=False, float_format="%.17g")
    checks["block1a_e9_s1_max_abs_diff"] = max_e9_diff
    print(f"[PASS] Block 1A: {len(t4_rows)} rows, max diff vs E9 S1 = {max_e9_diff:.3e}", flush=True)

    # =========================================================================
    # BLOCK 1B: E8 Matched-C Ablation (Unified 10k Fixed-Base across all 5 panels + CRLBD_swap)
    # =========================================================================
    print("\n=== BLOCK 1B: E8 Matched-C Ablation (Unified 10k Fixed-Base) ===", flush=True)
    e8_receipt = json.loads((E8_DIR / "receipt.json").read_bytes())
    e8_rows = []
    e8_crlbd_diffs = {}

    for panel in ("CRLBD_A", "CRLBD_B", "CEED", "PNSN", "BR"):
        npz_path = E8_DIR / f"{panel}.npz"
        assert sha256_file(npz_path) == e8_receipt["panels"][panel]["sha256"], f"E8 sha mismatch {panel}"
        npz = np.load(npz_path)
        df = base_dfs[panel]
        w_all = df["weight"].to_numpy(np.float64)
        truth = df["p_rel_ns"].to_numpy(np.int64)
        ev_idx, st_idx, ev_mat, st_mat = get_indices(panel, df)

        def mean_err(prefix: str) -> np.ndarray:
            arr = np.stack([np.abs(npz[f"{prefix}_{s}"].astype(np.int64) * 10_000_000 - truth) for s in SEEDS], axis=1)
            return arr.astype(np.float64).mean(axis=1) / SECOND

        eA_full = mean_err("C_A")
        eB_full = mean_err("C_B")
        eA_nt = mean_err("C_no_time_A")
        eB_nt = mean_err("C_no_time_B")
        d_full = eB_full - eA_full
        d_nt = eB_nt - eA_nt
        h_vec = d_nt - d_full

        if panel in ("CRLBD_A", "CRLBD_B"):
            e8_crlbd_diffs[panel] = (df, w_all, ev_idx, st_idx, ev_mat, st_mat, d_full, d_nt, h_vec)

        masks = seg_masks(truth)
        # First compute all additive K_g simultaneously using full-panel denominator!
        # Columns: [w_all, for each scope g in (all, leading, interior, trailing, both_edges): w_all*I_g*d_full, w_all*I_g*d_nt, w_all*I_g*h_vec]
        scope_list = ["all", "leading", "interior", "trailing", "both_edges"]
        k_cols = [w_all, w_all * eA_full, w_all * eB_full, w_all * eA_nt, w_all * eB_nt]
        for sc in scope_list:
            m_f = masks[sc].astype(np.float64)
            k_cols.extend([w_all * m_f * d_full, w_all * m_f * d_nt, w_all * m_f * h_vec])
        k_mat = np.column_stack(k_cols)
        k_sums = pair_crossed_sums(ev_idx, st_idx, k_mat, ev_mat, st_mat, workers=workers)
        k_denom = k_sums[:, 0]
        k_valid = k_denom > 0.0

        # Record all-panel A/B/delta/H + all scope K metrics + both_edges reduction_pct
        for sc_i, sc in enumerate(scope_list):
            c0 = 5 + 3 * sc_i
            for m_off, m_name in enumerate(("K_full_T4_s", "K_no_time_T4_s", "K_H_s")):
                pt = float(k_mat[:, c0 + m_off].sum())
                dr = np.full(DRAWS, np.nan)
                dr[k_valid] = k_sums[k_valid, c0 + m_off] / k_denom[k_valid]
                bs = summarize_finite(dr)
                e8_rows.append(dict(
                    panel=panel, scope=sc, metric=m_name, estimate=pt,
                    ci_low=bs["ci_low"], ci_high=bs["ci_high"],
                    draws=DRAWS, valid_draws=bs["valid_draws"],
                    method="crossed_poisson_fixed_base_weight",
                ))
                if sc == "all":
                    alias = {"K_full_T4_s": "delta_full_T4_s", "K_no_time_T4_s": "delta_no_time_T4_s", "K_H_s": "H_s"}[m_name]
                    e8_rows.append(dict(
                        panel=panel, scope="all", metric=alias, estimate=pt,
                        ci_low=bs["ci_low"], ci_high=bs["ci_high"],
                        draws=DRAWS, valid_draws=bs["valid_draws"],
                        method="crossed_poisson_fixed_base_weight",
                    ))
            if sc == "both_edges" and masks[sc].any():
                kf_pt = float(k_mat[:, c0].sum())
                kn_pt = float(k_mat[:, c0 + 1].sum())
                red_pt = 100.0 * (1.0 - kn_pt / kf_pt) if kf_pt != 0.0 else float("nan")
                kf_dr = k_sums[k_valid, c0] / k_denom[k_valid]
                kn_dr = k_sums[k_valid, c0 + 1] / k_denom[k_valid]
                red_dr = np.full(DRAWS, np.nan)
                nz = kf_dr != 0.0
                tmp = np.full(kf_dr.shape, np.nan)
                tmp[nz] = 100.0 * (1.0 - kn_dr[nz] / kf_dr[nz])
                red_dr[k_valid] = tmp
                bs = summarize_finite(red_dr)
                e8_rows.append(dict(
                    panel=panel, scope="both_edges", metric="reduction_pct", estimate=red_pt,
                    ci_low=bs["ci_low"], ci_high=bs["ci_high"],
                    draws=DRAWS, valid_draws=bs["valid_draws"],
                    method="crossed_poisson_fixed_base_weight",
                ))

        # Record all-panel A_full, B_full, A_no_time, B_no_time
        for idx_a, m_name in enumerate(("A_full_T4_s", "B_full_T4_s", "A_no_time_T4_s", "B_no_time_T4_s"), start=1):
            pt = float(k_mat[:, idx_a].sum())
            dr = np.full(DRAWS, np.nan)
            dr[k_valid] = k_sums[k_valid, idx_a] / k_denom[k_valid]
            bs = summarize_finite(dr)
            e8_rows.append(dict(
                panel=panel, scope="all", metric=m_name, estimate=pt,
                ci_low=bs["ci_low"], ci_high=bs["ci_high"],
                draws=DRAWS, valid_draws=bs["valid_draws"],
                method="crossed_poisson_fixed_base_weight",
            ))

        # Conditional segment delta_full_T4_s, delta_no_time_T4_s, H_s (Eq. 1 weights rebuilt on segment)
        for sc in ("leading", "interior", "trailing", "both_edges"):
            mask = masks[sc]
            if not mask.any():
                continue
            sub_df = df.loc[mask].reset_index(drop=True)
            w_sub = eq1_weights(sub_df)
            ev_s, st_s = ev_idx[mask], st_idx[mask]
            s_mat = np.column_stack([w_sub, w_sub * d_full[mask], w_sub * d_nt[mask], w_sub * h_vec[mask]])
            s_sums = pair_crossed_sums(ev_s, st_s, s_mat, ev_mat, st_mat, workers=workers)
            s_den = s_sums[:, 0]
            s_val = s_den > 0.0
            for col_i, m_name in enumerate(("delta_full_T4_s", "delta_no_time_T4_s", "H_s"), start=1):
                pt = float(s_mat[:, col_i].sum())
                dr = np.full(DRAWS, np.nan)
                dr[s_val] = s_sums[s_val, col_i] / s_den[s_val]
                bs = summarize_finite(dr)
                e8_rows.append(dict(
                    panel=panel, scope=sc, metric=m_name, estimate=pt,
                    ci_low=bs["ci_low"], ci_high=bs["ci_high"],
                    draws=DRAWS, valid_draws=bs["valid_draws"],
                    method="crossed_poisson_fixed_base_weight",
                ))

    # CRLBD_swap (expanded minus restricted) under canonical CRLBD 10k crossed draws
    df_a, w_a, ev_a, st_a, evm_c, stm_c, dfull_a, dnt_a, h_a = e8_crlbd_diffs["CRLBD_A"]
    df_b, w_b, ev_b, st_b, _, _, dfull_b, dnt_b, h_b = e8_crlbd_diffs["CRLBD_B"]
    assert np.array_equal(df_a["record_id"].to_numpy(), df_b["record_id"].to_numpy())
    assert np.allclose(w_a, w_b, atol=1e-15, rtol=0.0)
    sw_mat = np.column_stack([w_a, w_a * (dfull_b - dfull_a), w_a * (dnt_b - dnt_a), w_a * (h_b - h_a)])
    sw_sums = pair_crossed_sums(ev_a, st_a, sw_mat, evm_c, stm_c, workers=workers)
    sw_den = sw_sums[:, 0]
    sw_val = sw_den > 0.0
    for col_i, m_name in enumerate(("delta_full_T4_s", "delta_no_time_T4_s", "H_s"), start=1):
        pt = float(sw_mat[:, col_i].sum())
        dr = np.full(DRAWS, np.nan)
        dr[sw_val] = sw_sums[sw_val, col_i] / sw_den[sw_val]
        bs = summarize_finite(dr)
        e8_rows.append(dict(
            panel="CRLBD_swap", scope="expanded_minus_restricted", metric=m_name, estimate=pt,
            ci_low=bs["ci_low"], ci_high=bs["ci_high"],
            draws=DRAWS, valid_draws=bs["valid_draws"],
            method="crossed_poisson_fixed_base_weight",
        ))

    e8_df = pd.DataFrame(e8_rows)
    e8_df.to_csv(out_dir / "unified_e8_ablation_10k.csv", index=False, float_format="%.17g")
    print(f"[PASS] Block 1B: {len(e8_df)} E8 unified 10k rows written", flush=True)
    for _, r in e8_df[(e8_df["scope"].isin(["all", "expanded_minus_restricted"])) & (e8_df["metric"].isin(["delta_full_T4_s", "delta_no_time_T4_s", "H_s"]))].iterrows():
        print(f"  E8 {r['panel']:10s} {r['metric']:18s}: {r['estimate']:+.6f} [{r['ci_low']:+.6f}, {r['ci_high']:+.6f}]", flush=True)

    # =========================================================================
    # BLOCK 1C: Table S3.2 (Static/Dynamic PhaseNet [7,2993] & [0,3000] on CEED/PNSN/BR/BR_dense)
    #           & Table S3.3 (Static PhaseNet segments on CEED/PNSN) under unified 10k fixed-base
    # =========================================================================
    print("\n=== BLOCK 1C: Table S3.2 & S3.3 PhaseNet Unified 10k Fixed-Base ===", flush=True)
    s32_rows = []
    s33_rows = []
    e5_input_hashes = {}

    for panel in ("CEED", "PNSN", "BR", "BR_dense"):
        df = base_dfs[panel]
        w_all = df["weight"].to_numpy(np.float64)
        truth = df["p_rel_ns"].to_numpy(np.int64)
        ev_idx, st_idx, ev_mat, st_mat = get_indices(panel, df)

        for regime in ("Static", "Dynamic"):
            preds = {}
            for arm in ("A", "B"):
                for sd in SEEDS:
                    p_npz, arrs = load_e5_npz(regime, arm, sd, panel)
                    e5_input_hashes[f"{regime}_{arm}_{sd}_{panel}"] = sha256_file(p_npz)
                    preds[(arm, sd)] = arrs

            for dec_key, dec_label in (("P_argmax_restricted", "restricted"), ("P_argmax_full", "full")):
                eA = np.stack([np.abs(preds[("A", s)][dec_key].astype(np.int64) * 10_000_000 - truth) for s in SEEDS], axis=1).astype(np.float64).mean(axis=1) / SECOND
                eB = np.stack([np.abs(preds[("B", s)][dec_key].astype(np.int64) * 10_000_000 - truth) for s in SEEDS], axis=1).astype(np.float64).mean(axis=1) / SECOND
                diff = eB - eA
                mat = np.column_stack([w_all, w_all * eA, w_all * eB, w_all * diff])
                sums = pair_crossed_sums(ev_idx, st_idx, mat, ev_mat, st_mat, workers=workers)
                den = sums[:, 0]
                val = den > 0.0
                dr = np.full(DRAWS, np.nan)
                dr[val] = sums[val, 3] / den[val]
                bs = summarize_finite(dr)
                s32_rows.append(dict(
                    panel=panel, regime=regime, decoder=dec_label,
                    A_MAE_s=float(mat[:, 1].sum()), B_MAE_s=float(mat[:, 2].sum()),
                    Delta_s=float(mat[:, 3].sum()), ci_low_s=bs["ci_low"], ci_high_s=bs["ci_high"],
                    draws=DRAWS, valid_draws=bs["valid_draws"],
                    method="crossed_poisson_fixed_base_weight",
                ))

                # Table S3.3: Static PhaseNet restricted segments on CEED and PNSN
                if regime == "Static" and dec_label == "restricted" and panel in ("CEED", "PNSN"):
                    masks = seg_masks(truth)
                    for sc in ("leading", "interior", "trailing"):
                        mask = masks[sc]
                        sub_df = df.loc[mask].reset_index(drop=True)
                        w_sub = eq1_weights(sub_df)
                        c_mat = np.column_stack([w_sub, w_sub * eA[mask], w_sub * eB[mask], w_sub * diff[mask]])
                        c_sums = pair_crossed_sums(ev_idx[mask], st_idx[mask], c_mat, ev_mat, st_mat, workers=workers)
                        c_den = c_sums[:, 0]
                        c_val = c_den > 0.0
                        c_dr = np.full(DRAWS, np.nan)
                        c_dr[c_val] = c_sums[c_val, 3] / c_den[c_val]
                        c_bs = summarize_finite(c_dr)
                        s33_rows.append(dict(
                            panel=panel, segment=sc, windows=int(mask.sum()),
                            cond_A_s=float(c_mat[:, 1].sum()), cond_B_s=float(c_mat[:, 2].sum()),
                            cond_Delta_s=float(c_mat[:, 3].sum()),
                            cond_ci_low_s=c_bs["ci_low"], cond_ci_high_s=c_bs["ci_high"],
                            K_A_s=float((w_all[mask] * eA[mask]).sum()),
                            K_B_s=float((w_all[mask] * eB[mask]).sum()),
                            K_g_s=float((w_all[mask] * diff[mask]).sum()),
                            draws=DRAWS, valid_draws=c_bs["valid_draws"],
                        ))

    pd.DataFrame(s32_rows).to_csv(out_dir / "unified_table_s3_2_10k.csv", index=False, float_format="%.17g")
    pd.DataFrame(s33_rows).to_csv(out_dir / "unified_table_s3_3_10k.csv", index=False, float_format="%.17g")
    print(f"[PASS] Block 1C: {len(s32_rows)} Table S3.2 rows, {len(s33_rows)} Table S3.3 rows", flush=True)

    # =========================================================================
    # BLOCK 2: Unconditional Extended-Real 95% Quantile Intervals for p*
    #          (E9 BR & BR_dense + E11 LOSO BR_fixed & BR_dense)
    # =========================================================================
    print("\n=== BLOCK 2: Unconditional Extended-Real p* CIs (E9 & E11 LOSO) ===", flush=True)
    e9_trans_ref = pd.read_csv(OUT_E9_REF / "E9_ranking_transition_boundaries.csv")
    e9_ref_idx = e9_trans_ref.set_index(["dataset", "model", "scope"])

    pstar_e9_rows = []
    max_e9_cond_diff = 0.0

    for panel in ("BR", "BR_dense"):
        df = base_dfs[panel]
        w_all = df["weight"].to_numpy(np.float64)
        truth = df["p_rel_ns"].to_numpy(np.int64)
        ev_idx, st_idx, ev_mat, st_mat = get_indices(panel, df)
        seg_arr = core.assign_segments(df, panel)
        mL, mI, mT = (seg_arr == 0), (seg_arr == 1), (seg_arr == 2)
        W_L = float(w_all[mL].sum())
        W_I = float(w_all[mI].sum())
        W_T = float(w_all[mT].sum())
        r_L = W_L / (W_L + W_I)
        r_I = 1.0 - r_L

        # Load all 8 models (for BR_dense, also load PhaseNet_static from E5!)
        models = core.compute_paired_window_errors(df, panel, paths, include_supplementary=True, include_phasenet=True)
        if panel == "BR_dense" and "PhaseNet_static" not in models:
            errA = np.stack([np.abs(load_e5_npz("Static", "A", s, "BR_dense")[1]["P_argmax_restricted"].astype(np.int64) * 10_000_000 - truth) for s in SEEDS], axis=1)
            errB = np.stack([np.abs(load_e5_npz("Static", "B", s, "BR_dense")[1]["P_argmax_restricted"].astype(np.int64) * 10_000_000 - truth) for s in SEEDS], axis=1)
            models["PhaseNet_static"] = {"err_A_ns": errA, "err_B_ns": errB}

        # Precompute segment mass sums per draw: W_L*, W_I*, W_T*
        w_seg_mat = np.column_stack([w_all * mL, w_all * mI, w_all * mT])
        w_seg_sums = pair_crossed_sums(ev_idx, st_idx, w_seg_mat, ev_mat, st_mat, workers=workers)
        wL_s, wI_s, wT_s = w_seg_sums[:, 0], w_seg_sums[:, 1], w_seg_sums[:, 2]
        wNT_s = wL_s + wI_s

        for mname, merr in models.items():
            # Build 4 difference series: pooled + 3 seeds
            d_seeds = (merr["err_B_ns"].astype(np.float64) - merr["err_A_ns"].astype(np.float64)) / SECOND
            d_pool = d_seeds.mean(axis=1)
            series = [("pooled_3seed", d_pool)] + [(f"seed_{sd}", d_seeds[:, i]) for i, sd in enumerate(SEEDS)]

            # Stack L, I, T weighted sums for all 4 series -> 12 columns
            cols = []
            for _, d_vec in series:
                cols.extend([w_all * mL * d_vec, w_all * mI * d_vec, w_all * mT * d_vec])
            k_sums = pair_crossed_sums(ev_idx, st_idx, np.column_stack(cols), ev_mat, st_mat, workers=workers)

            for s_idx, (scope_name, d_vec) in enumerate(series):
                mu_L_pt = float((w_all[mL] * d_vec[mL]).sum() / W_L)
                mu_I_pt = float((w_all[mI] * d_vec[mI]).sum() / W_I)
                mu_T_pt = float((w_all[mT] * d_vec[mT]).sum() / W_T)
                mu_nt_pt = r_L * mu_L_pt + r_I * mu_I_pt
                p_star_pt = mu_nt_pt / (mu_nt_pt - mu_T_pt) if (mu_nt_pt > 0 and mu_T_pt < 0) else float("nan")

                kL_d = k_sums[:, 3 * s_idx]
                kI_d = k_sums[:, 3 * s_idx + 1]
                kT_d = k_sums[:, 3 * s_idx + 2]
                muL_d = np.divide(kL_d, wL_s, out=np.full(DRAWS, np.nan), where=wL_s > 0.0)
                muI_d = np.divide(kI_d, wI_s, out=np.full(DRAWS, np.nan), where=wI_s > 0.0)
                muT_d = np.divide(kT_d, wT_s, out=np.full(DRAWS, np.nan), where=wT_s > 0.0)

                mu_nt_fix_d = r_L * muL_d + r_I * muI_d
                mu_nt_reest_d = np.divide(kL_d + kI_d, wNT_s, out=np.full(DRAWS, np.nan), where=wNT_s > 0.0)

                sf = summarize_p_star_extended(mu_nt_fix_d, muT_d)
                sr = summarize_p_star_extended(mu_nt_reest_d, muT_d)

                # Parity check against archived E9_ranking_transition_boundaries.csv (conditional bounds)
                if (panel, mname, scope_name) in e9_ref_idx.index:
                    ref = e9_ref_idx.loc[(panel, mname, scope_name)]
                    if np.isfinite(float(ref["p_star_boot_ci_low"])):
                        dlo = abs(sf["cond_ci_low"] - float(ref["p_star_boot_ci_low"]))
                        dhi = abs(sf["cond_ci_high"] - float(ref["p_star_boot_ci_high"]))
                        max_e9_cond_diff = max(max_e9_cond_diff, dlo, dhi)
                        assert max(dlo, dhi) < 1e-12, f"E9 p_star cond parity fail {(panel, mname, scope_name)}: {dlo}, {dhi}"

                pstar_e9_rows.append(dict(
                    dataset=panel, model=mname, scope=scope_name,
                    p_star=p_star_pt, mu_L_s=mu_L_pt, mu_I_s=mu_I_pt, mu_T_s=mu_T_pt, mu_non_tail_s=mu_nt_pt,
                    W_L=W_L, W_I=W_I, W_T=W_T, r_L=r_L, r_I=r_I,
                    # Unconditional extended-real CIs (fixed_r)
                    p_star_uncond_ci_low=sf["uncond_ci_low"], p_star_uncond_ci_high=sf["uncond_ci_high"],
                    p_star_cond_ci_low=sf["cond_ci_low"], p_star_cond_ci_high=sf["cond_ci_high"],
                    n_total=sf["n_total"], n_crossing=sf["n_crossing"],
                    n_gt_100pct=sf["n_gt_100pct"], n_lt_0pct=sf["n_lt_0pct"],
                    n_reversed=sf["n_reversed"], n_zero_mass=sf["n_zero_mass"],
                    # Reestimated r
                    p_star_reest_uncond_ci_low=sr["uncond_ci_low"], p_star_reest_uncond_ci_high=sr["uncond_ci_high"],
                    p_star_reest_cond_ci_low=sr["cond_ci_low"], p_star_reest_cond_ci_high=sr["cond_ci_high"],
                    reest_n_crossing=sr["n_crossing"], reest_n_gt_100pct=sr["n_gt_100pct"],
                    reest_n_lt_0pct=sr["n_lt_0pct"],
                ))

    e9_ps_df = pd.DataFrame(pstar_e9_rows)
    e9_ps_df.to_csv(out_dir / "unconditional_p_star_e9.csv", index=False, float_format="%.17g")
    checks["block2_e9_cond_pstar_max_abs_diff"] = max_e9_cond_diff
    print(f"[PASS] Block 2A (E9 p*): {len(e9_ps_df)} rows, max conditional diff vs E9 = {max_e9_cond_diff:.3e}", flush=True)
    for _, r in e9_ps_df[(e9_ps_df["dataset"] == "BR") & (e9_ps_df["scope"] == "pooled_3seed") & (e9_ps_df["model"].isin(["C40", "CZ40", "Z40", "PhaseNet_static", "PhaseNet_dynamic"]))].iterrows():
        print(f"  Table 5 {r['model']:18s}: p*={r['p_star']*100:.2f}% | uncond=[{r['p_star_uncond_ci_low']*100:.4f}%, {r['p_star_uncond_ci_high']*100:.4f}%] | cond=[{r['p_star_cond_ci_low']*100:.4f}%, {r['p_star_cond_ci_high']*100:.4f}%] | gt100={r['n_gt_100pct']} lt0={r['n_lt_0pct']}", flush=True)

    # Block 2B: E11 LOSO unconditional p* CIs (BR_fixed and BR_dense, all 8 models, full + 13 folds, recomputed & fixed)
    e11_fixed_ref = pd.read_csv(OUT_E11_REF / "E11_loso_fixed_grid.csv").set_index(["weighting_mode", "excluded_station", "model"])
    e11_dense_ref = pd.read_csv(OUT_E11_REF / "E11_loso_dense_shift.csv").set_index(["weighting_mode", "excluded_station", "model"])
    pstar_e11_rows = []
    max_e11_cond_diff = 0.0

    for panel, panel_label, ref_idx in (("BR", "BR_fixed", e11_fixed_ref), ("BR_dense", "BR_dense", e11_dense_ref)):
        df = base_dfs[panel]
        truth = df["p_rel_ns"].to_numpy(np.int64)
        ev_idx_all, st_idx_all, ev_mat, st_mat = get_indices(panel, df)
        seg_all = core.assign_segments(df, panel)
        stations = sorted(df["station_id"].unique())
        models = core.compute_paired_window_errors(df, panel, paths, include_supplementary=True, include_phasenet=True)
        if panel == "BR_dense" and "PhaseNet_static" not in models:
            errA = np.stack([np.abs(load_e5_npz("Static", "A", s, "BR_dense")[1]["P_argmax_restricted"].astype(np.int64) * 10_000_000 - truth) for s in SEEDS], axis=1)
            errB = np.stack([np.abs(load_e5_npz("Static", "B", s, "BR_dense")[1]["P_argmax_restricted"].astype(np.int64) * 10_000_000 - truth) for s in SEEDS], axis=1)
            models["PhaseNet_static"] = {"err_A_ns": errA, "err_B_ns": errB}

        m_names = list(models.keys())
        d_pool_map = {m: (models[m]["err_B_ns"].astype(np.float64) - models[m]["err_A_ns"].astype(np.float64)).mean(axis=1) / SECOND for m in m_names}

        mode_folds = [
            ("full", "full", "NONE_FULL", np.ones(len(df), dtype=bool)),
        ]
        for w_mode in ("recomputed", "fixed_renormalized"):
            for st in stations:
                mode_folds.append((w_mode, "loso", st, (df["station_id"] != st).to_numpy()))

        for w_mode, subset_type, excl_st, fmask in mode_folds:
                sub_df = df.loc[fmask].reset_index(drop=True)
                if w_mode == "full":
                    w_sub = df["weight"].to_numpy(np.float64)
                elif w_mode == "recomputed":
                    w_sub = eq1_weights(sub_df)
                else:
                    w_raw = df.loc[fmask, "weight"].to_numpy(np.float64)
                    w_sub = w_raw / float(w_raw.sum())
                seg_sub = seg_all[fmask]
                mL, mI, mT = (seg_sub == 0), (seg_sub == 1), (seg_sub == 2)
                W_L, W_I, W_T = float(w_sub[mL].sum()), float(w_sub[mI].sum()), float(w_sub[mT].sum())
                r_L = W_L / (W_L + W_I)
                r_I = 1.0 - r_L

                # Stack [wL, wI, wT, for each model: w*mL*d, w*mI*d, w*mT*d]
                cols = [w_sub * mL, w_sub * mI, w_sub * mT]
                for m in m_names:
                    dm = d_pool_map[m][fmask]
                    cols.extend([w_sub * mL * dm, w_sub * mI * dm, w_sub * mT * dm])
                sums = pair_crossed_sums(ev_idx_all[fmask], st_idx_all[fmask], np.column_stack(cols), ev_mat, st_mat, workers=workers)
                wL_s, wI_s, wT_s = sums[:, 0], sums[:, 1], sums[:, 2]
                wNT_s = wL_s + wI_s

                for m_i, m in enumerate(m_names):
                    dm = d_pool_map[m][fmask]
                    mu_L = float((w_sub[mL] * dm[mL]).sum() / W_L)
                    mu_I = float((w_sub[mI] * dm[mI]).sum() / W_I)
                    mu_T = float((w_sub[mT] * dm[mT]).sum() / W_T)
                    mu_nt = r_L * mu_L + r_I * mu_I
                    p_star_pt = mu_nt / (mu_nt - mu_T) if (mu_nt > 0 and mu_T < 0) else float("nan")

                    c0 = 3 + 3 * m_i
                    kL_d, kI_d, kT_d = sums[:, c0], sums[:, c0 + 1], sums[:, c0 + 2]
                    muL_d = np.divide(kL_d, wL_s, out=np.full(DRAWS, np.nan), where=wL_s > 0.0)
                    muI_d = np.divide(kI_d, wI_s, out=np.full(DRAWS, np.nan), where=wI_s > 0.0)
                    muT_d = np.divide(kT_d, wT_s, out=np.full(DRAWS, np.nan), where=wT_s > 0.0)
                    mu_nt_reest_d = np.divide(kL_d + kI_d, wNT_s, out=np.full(DRAWS, np.nan), where=wNT_s > 0.0)
                    mu_nt_fix_d = r_L * muL_d + r_I * muI_d

                    # E11 LOSO uses reestimated r_L/r_I inside each draw! Verify parity against E11 ref!
                    sr = summarize_p_star_extended(mu_nt_reest_d, muT_d)
                    sf = summarize_p_star_extended(mu_nt_fix_d, muT_d)

                    if (w_mode, excl_st, m) in ref_idx.index:
                        ref = ref_idx.loc[(w_mode, excl_st, m)]
                        if np.isfinite(float(ref["boot_p_star_ci_low"])):
                            dlo = abs(sr["cond_ci_low"] - float(ref["boot_p_star_ci_low"]))
                            dhi = abs(sr["cond_ci_high"] - float(ref["boot_p_star_ci_high"]))
                            max_e11_cond_diff = max(max_e11_cond_diff, dlo, dhi)
                            assert max(dlo, dhi) < 1e-12, f"E11 cond p_star parity fail {(panel_label, w_mode, excl_st, m)}: {dlo}, {dhi}"

                    pstar_e11_rows.append(dict(
                        panel=panel_label, weighting_mode=w_mode, subset_type=subset_type,
                        excluded_station=excl_st, model=m, p_star=p_star_pt,
                        boot_p_star_uncond_ci_low=sr["uncond_ci_low"],
                        boot_p_star_uncond_ci_high=sr["uncond_ci_high"],
                        boot_p_star_cond_ci_low=sr["cond_ci_low"],
                        boot_p_star_cond_ci_high=sr["cond_ci_high"],
                        n_crossing=sr["n_crossing"], n_gt_100pct=sr["n_gt_100pct"],
                        n_lt_0pct=sr["n_lt_0pct"], n_zero_mass=sr["n_zero_mass"],
                        fixed_r_uncond_ci_low=sf["uncond_ci_low"],
                        fixed_r_uncond_ci_high=sf["uncond_ci_high"],
                        fixed_r_n_gt_100pct=sf["n_gt_100pct"],
                    ))

    e11_ps_df = pd.DataFrame(pstar_e11_rows)
    e11_ps_df.to_csv(out_dir / "unconditional_p_star_e11_loso.csv", index=False, float_format="%.17g")
    checks["block2_e11_cond_pstar_max_abs_diff"] = max_e11_cond_diff
    print(f"[PASS] Block 2B (E11 LOSO p*): {len(e11_ps_df)} rows, max conditional diff vs E11 = {max_e11_cond_diff:.3e}", flush=True)

    # =========================================================================
    # BLOCK 3: BR Matched-Detection-Rate Operating Curves & 10k Crossed Bootstrap
    # =========================================================================
    print("\n=== BLOCK 3: BR Matched-Detection-Rate Analysis (Unified 10k Fixed-Base) ===", flush=True)
    df_br = base_dfs["BR"]
    truth_br = df_br["p_rel_ns"].to_numpy(np.int64)
    ev_br, st_br, evm_br, stm_br = get_indices("BR", df_br)
    br_masks = seg_masks(truth_br)

    def eval_threshold_pair_10k(regime_preds: dict, scope: str, tau_A: float, tau_B: float):
        """Evaluate Arm A at tau_A vs Arm B at tau_B with 10k canonical BR crossed Poisson bootstrap."""
        mask = br_masks[scope]
        sub_df = df_br.loc[mask].reset_index(drop=True)
        w = eq1_weights(sub_df) if scope != "all" else df_br["weight"].to_numpy(np.float64)
        t = truth_br[mask]
        ev_s, st_s = ev_br[mask], st_br[mask]

        # Build per-arm per-seed sufficient statistics: [det, succ500, err_sum] (3 values x 3 seeds x 2 arms = 18 cols)
        cols = [w]
        per_seed_pts = {}
        taus = {"A": np.float32(tau_A), "B": np.float32(tau_B)}
        for arm in ("A", "B"):
            for sd in SEEDS:
                arr = regime_preds[(arm, sd)]
                pick = arr["P_argmax_full"][mask].astype(np.int64) * 10_000_000
                prob = arr["P_max_probability"][mask]
                err_ns = np.abs(pick - t)
                det = prob >= taus[arm]
                hit500 = det & (err_ns <= 500_000_000)
                err_s = det.astype(np.float64) * (err_ns.astype(np.float64) / SECOND)
                d_f = det.astype(np.float64)
                h_f = hit500.astype(np.float64)
                cols.extend([w * d_f, w * h_f, w * err_s])

                d_w = float((w * d_f).sum())
                h_w = float((w * h_f).sum())
                e_w = float((w * err_s).sum())
                per_seed_pts[(arm, sd)] = dict(
                    det=d_w, succ500=h_w,
                    cond_hit=h_w / d_w if d_w > 0 else float("nan"),
                    cond_mae=e_w / d_w if d_w > 0 else float("nan"),
                    n_det=int(det.sum()), n_hit500=int(hit500.sum()),
                )

        mat = np.column_stack(cols)
        sums = pair_crossed_sums(ev_s, st_s, mat, evm_br, stm_br, workers=workers)
        den = sums[:, 0]
        val = den > 0.0
        raw = np.full((DRAWS, 2, 3, 3), np.nan)
        raw[val] = (sums[val, 1:] / den[val, None]).reshape(-1, 2, 3, 3)

        # Point estimates (matching threshold_analysis.py aggregate() convention!)
        pt_raw = mat[:, 1:].sum(axis=0).reshape(2, 3, 3)
        pt_mean = pt_raw.mean(axis=1)  # (2, 3)
        pt_det = pt_mean[:, 0]
        pt_succ = pt_mean[:, 1]
        pt_chit = np.divide(pt_succ, pt_det, out=np.full(2, np.nan), where=pt_det > 0)
        pt_cmae_seed = np.divide(pt_raw[:, :, 2], pt_raw[:, :, 0], out=np.full((2, 3), np.nan), where=pt_raw[:, :, 0] > 0)
        pt_cmae = pt_cmae_seed.mean(axis=1)  # NaN if any seed has 0 detections (same as threshold_analysis.py)

        # Bootstrap draws
        dr_mean = raw.mean(axis=2)  # (DRAWS, 2, 3)
        dr_det = dr_mean[:, :, 0]
        dr_succ = dr_mean[:, :, 1]
        dr_chit = np.divide(dr_succ, dr_det, out=np.full((DRAWS, 2), np.nan), where=dr_det > 0)
        dr_cmae_seed = np.divide(raw[:, :, :, 2], raw[:, :, :, 0], out=np.full((DRAWS, 2, 3), np.nan), where=raw[:, :, :, 0] > 0)
        dr_cmae = dr_cmae_seed.mean(axis=2)

        res = dict(per_seed=per_seed_pts)
        for mname, pt_arr, dr_arr in (
            ("detection_rate", pt_det, dr_det),
            ("success_500ms", pt_succ, dr_succ),
            ("conditional_hit_500ms", pt_chit, dr_chit),
            ("conditional_MAE_s", pt_cmae, dr_cmae),
        ):
            diff_dr = dr_arr[:, 1] - dr_arr[:, 0]
            bs_d = summarize_finite(diff_dr)
            bs_a = summarize_finite(dr_arr[:, 0])
            bs_b = summarize_finite(dr_arr[:, 1])
            res[mname] = dict(
                A=float(pt_arr[0]), A_ci_low=bs_a["ci_low"], A_ci_high=bs_a["ci_high"],
                B=float(pt_arr[1]), B_ci_low=bs_b["ci_low"], B_ci_high=bs_b["ci_high"],
                delta=float(pt_arr[1] - pt_arr[0]),
                delta_ci_low=bs_d["ci_low"], delta_ci_high=bs_d["ci_high"],
                valid_draws=bs_d["valid_draws"],
            )
        return res

    # Load BR predictions for Static and Dynamic PhaseNet
    br_preds = {}
    for regime in ("Static", "Dynamic"):
        br_preds[regime] = {
            (arm, sd): load_e5_npz(regime, arm, sd, "BR")[1]
            for arm in ("A", "B") for sd in SEEDS
        }

    # 3A: All 14 same-tau thresholds (unified 10k crossed bootstrap!)
    same_tau_rows = []
    for regime in ("Static", "Dynamic"):
        for scope in ("all", "leading", "interior", "trailing"):
            for tau in GRID:
                r = eval_threshold_pair_10k(br_preds[regime], scope, float(tau), float(tau))
                for mname in ("detection_rate", "success_500ms", "conditional_hit_500ms", "conditional_MAE_s"):
                    m = r[mname]
                    same_tau_rows.append(dict(
                        panel="BR", regime=regime, scope=scope, tau=float(tau), metric=mname,
                        A=m["A"], A_ci_low=m["A_ci_low"], A_ci_high=m["A_ci_high"],
                        B=m["B"], B_ci_low=m["B_ci_low"], B_ci_high=m["B_ci_high"],
                        delta=m["delta"], delta_ci_low=m["delta_ci_low"], delta_ci_high=m["delta_ci_high"],
                        draws=DRAWS, valid_draws=m["valid_draws"],
                        method="crossed_poisson_fixed_base_weight",
                    ))
    pd.DataFrame(same_tau_rows).to_csv(out_dir / "br_14threshold_10k_crossed.csv", index=False, float_format="%.17g")
    print(f"[PASS] Block 3A (14-tau unified 10k): {len(same_tau_rows)} rows", flush=True)

    # 3B: Key discrete matched-detection-rate pairs (from Table S5.5 grid)
    DISCRETE_PAIRS = [
        # Static matched pairs across the operating curve
        ("Static", 0.05, 0.10, "high_det_~48-57pct"),
        ("Static", 0.10, 0.15, "mid_high_det_~34pct"),
        ("Static", 0.15, 0.25, "mid_det_~19-22pct"),
        ("Static", 0.15, 0.30, "mid_det_~17-19pct"),
        ("Static", 0.20, 0.35, "mid_low_det_~12-14pct"),
        ("Static", 0.20, 0.40, "mid_low_det_~11-12pct"),
        ("Static", 0.25, 0.45, "low_det_~8pct"),
        ("Static", 0.30, 0.45, "crossover_~6-8pct"),
        ("Static", 0.35, 0.50, "low_det_~4.2-5.2pct"),
        ("Static", 0.40, 0.50, "very_low_det_~4.2-4.5pct"),
        ("Static", 0.50, 0.60, "sparse_det_~2pct"),
        # Dynamic matched pairs across the operating curve
        ("Dynamic", 0.15, 0.10, "mid_high_det_~35-37pct"),
        ("Dynamic", 0.25, 0.20, "mid_det_~18-19pct"),
        ("Dynamic", 0.35, 0.30, "low_det_~9pct"),
        ("Dynamic", 0.40, 0.40, "exact_tie_4.83pct"),
        ("Dynamic", 0.45, 0.45, "very_low_det_~3pct"),
        ("Dynamic", 0.50, 0.50, "sparse_det_~2pct"),
    ]
    pair_rows = []
    pair_seed_rows = []
    for regime, tau_A, tau_B, tag in DISCRETE_PAIRS:
        for scope in ("all", "leading", "interior", "trailing"):
            r = eval_threshold_pair_10k(br_preds[regime], scope, tau_A, tau_B)
            row = dict(regime=regime, tag=tag, scope=scope, tau_A=tau_A, tau_B=tau_B, draws=DRAWS)
            for mname in ("detection_rate", "success_500ms", "conditional_hit_500ms", "conditional_MAE_s"):
                m = r[mname]
                for k, v in m.items():
                    row[f"{mname}_{k}"] = v
            pair_rows.append(row)
            if scope == "all":
                for sd in SEEDS:
                    pa = r["per_seed"][("A", sd)]
                    pb = r["per_seed"][("B", sd)]
                    pair_seed_rows.append(dict(
                        regime=regime, tag=tag, tau_A=tau_A, tau_B=tau_B, seed=sd,
                        A_det=pa["det"], B_det=pb["det"],
                        A_succ500=pa["succ500"], B_succ500=pb["succ500"], delta_succ500=pb["succ500"] - pa["succ500"],
                        A_cond_hit=pa["cond_hit"], B_cond_hit=pb["cond_hit"], delta_cond_hit=pb["cond_hit"] - pa["cond_hit"],
                        A_cond_mae=pa["cond_mae"], B_cond_mae=pb["cond_mae"], delta_cond_mae=pb["cond_mae"] - pa["cond_mae"],
                        A_n_det=pa["n_det"], B_n_det=pb["n_det"],
                    ))
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(out_dir / "br_matched_detection_pairs_10k.csv", index=False, float_format="%.17g")
    pd.DataFrame(pair_seed_rows).to_csv(out_dir / "br_matched_detection_pairs_per_seed.csv", index=False, float_format="%.17g")
    print(f"[PASS] Block 3B (Discrete matched pairs 10k): {len(pair_df)} rows", flush=True)
    for _, r in pair_df[(pair_df["scope"] == "all") & (pair_df["tag"].isin(["mid_high_det_~34pct", "low_det_~8pct", "very_low_det_~4.2-4.5pct", "exact_tie_4.83pct"]))].iterrows():
        print(
            f"  {r['regime']:7s} A@{r['tau_A']:.2f} vs B@{r['tau_B']:.2f} | "
            f"det={r['detection_rate_A']*100:.2f}%/{r['detection_rate_B']*100:.2f}% | "
            f"succ={r['success_500ms_A']*100:.2f}%/{r['success_500ms_B']*100:.2f}% "
            f"(Δ={r['success_500ms_delta']*100:+.2f} pp [{r['success_500ms_delta_ci_low']*100:+.2f}, {r['success_500ms_delta_ci_high']*100:+.2f}]) | "
            f"chit={r['conditional_hit_500ms_A']*100:.2f}%/{r['conditional_hit_500ms_B']*100:.2f}% "
            f"(Δ={r['conditional_hit_500ms_delta']*100:+.2f} pp [{r['conditional_hit_500ms_delta_ci_low']*100:+.2f}, {r['conditional_hit_500ms_delta_ci_high']*100:+.2f}]) | "
            f"cMAE={r['conditional_MAE_s_A']:.3f}/{r['conditional_MAE_s_B']:.3f} "
            f"(Δ={r['conditional_MAE_s_delta']:+.3f} s [{r['conditional_MAE_s_delta_ci_low']:+.3f}, {r['conditional_MAE_s_delta_ci_high']:+.3f}])",
            flush=True,
        )

    # 3C: Exact continuous quantile-matched detection-rate grid from raw P_max_probability!
    w_br = df_br["weight"].to_numpy(np.float64)
    TARGET_D = [0.02, 0.03, 0.04, 0.045, 0.0483, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.34, 0.40, 0.50]

    def find_exact_tau(regime_preds: dict, arm: str, target_d: float) -> float:
        """Find exact float32 probability threshold giving pooled 3-seed weighted detection rate ~= target_d."""
        probs = np.concatenate([regime_preds[(arm, sd)]["P_max_probability"] for sd in SEEDS])
        ws = np.concatenate([w_br / 3.0 for _ in SEEDS])
        order = np.argsort(probs)[::-1]  # descending
        cum_w = np.cumsum(ws[order])
        idx = int(np.searchsorted(cum_w, target_d, side="left"))
        idx = min(max(idx, 0), len(probs) - 1)
        return float(probs[order[idx]])

    cont_rows = []
    for regime in ("Static", "Dynamic"):
        for d_tgt in TARGET_D:
            tau_A = find_exact_tau(br_preds[regime], "A", d_tgt)
            tau_B = find_exact_tau(br_preds[regime], "B", d_tgt)
            r = eval_threshold_pair_10k(br_preds[regime], "all", tau_A, tau_B)
            row = dict(regime=regime, target_detection_rate=d_tgt, tau_A=tau_A, tau_B=tau_B, draws=DRAWS)
            for mname in ("detection_rate", "success_500ms", "conditional_hit_500ms", "conditional_MAE_s"):
                m = r[mname]
                for k, v in m.items():
                    row[f"{mname}_{k}"] = v
            cont_rows.append(row)
    cont_df = pd.DataFrame(cont_rows)
    cont_df.to_csv(out_dir / "br_matched_detection_continuous_10k.csv", index=False, float_format="%.17g")
    print(f"[PASS] Block 3C (Continuous exact-matched grid 10k): {len(cont_df)} rows", flush=True)
    for regime in ("Static", "Dynamic"):
        sub = cont_df[cont_df["regime"] == regime]
        print(f"  --- Continuous exact-matched {regime} ---", flush=True)
        for _, r in sub.iterrows():
            print(
                f"    D={r['target_detection_rate']*100:5.2f}% (τA={r['tau_A']:.4f}, τB={r['tau_B']:.4f}) | "
                f"succΔ={r['success_500ms_delta']*100:+.2f} pp [{r['success_500ms_delta_ci_low']*100:+.2f},{r['success_500ms_delta_ci_high']*100:+.2f}] | "
                f"chitΔ={r['conditional_hit_500ms_delta']*100:+.2f} pp [{r['conditional_hit_500ms_delta_ci_low']*100:+.2f},{r['conditional_hit_500ms_delta_ci_high']*100:+.2f}] | "
                f"cMAEΔ={r['conditional_MAE_s_delta']:+.3f} s [{r['conditional_MAE_s_delta_ci_low']:+.3f},{r['conditional_MAE_s_delta_ci_high']:+.3f}]",
                flush=True,
            )

    # Write final receipt with SHA-256 of all outputs
    out_files = {}
    for p in sorted(out_dir.glob("*.csv")):
        out_files[p.name] = dict(bytes=p.stat().st_size, sha256=sha256_file(p))
    receipt = dict(
        status="PASS",
        host=socket.gethostname(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID", "local"),
        workers=workers,
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        elapsed_seconds=round(time.perf_counter() - t0, 3),
        draws_json_sha256=sha256_file(paths["draws_json"]),
        checks=checks,
        outputs=out_files,
    )
    (out_dir / "revision_hpc_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"\n[COMPLETE] All 3 blocks finished in {receipt['elapsed_seconds']} s!", flush=True)


if __name__ == "__main__":
    main()
