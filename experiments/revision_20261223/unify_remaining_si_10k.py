#!/usr/bin/env python3
"""Unify all remaining pre-unification supplementary tables and quantiles onto the
single canonical ESIN standard:
  - 10,000 crossed Poisson(1) earthquake x station draws with fixed Eq. (1) base weights
    (PCG64 seeds: CRLBD=2026121701, BR=2026121702, CEED=2026121703, PNSN=2026121704; 95% CIs)
  - Pooled 3-seed weighted quantiles (w_i / 3 for forced picks; equal-seed normalized
    w_i / (3 * D_k) for thresholded conditional picks)

Strictly read-only on all upstream baselines and archives; writes exclusively inside
<ESIN_ROOT>\\outputs\\manuscripts\\esin_revised_final_20261223_v2\\si_unification_10k\\
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pandas as pd

ROOT = Path(r"<ESIN_ROOT>")
OUT_DIR = Path(r"<ESIN_ROOT>\outputs\manuscripts\esin_revised_final_20261223_v2\si_unification_10k")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "work/esin_e9_e11_20261220/lib"))
sys.path.insert(0, str(ROOT / "work/esin_v2_20261220/E1"))

import esin_e9_e11_core as core
import e1 as e1_mod

SEEDS = (20261106, 20261107, 20261108)
NS = 1_000_000_000
SAMPLE = 10_000_000
DRAWS = 10_000
TAUS = np.array([5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90]) / 100.0

DRAWS_JSON = ROOT / "outputs/esin_joint_20261217/protocol/results01/draws.json"
OR_ZIP = ROOT / "outputs/esin_public_release_20261222/zenodo_data/esin-online-resources-1-to-5-v1.0.0.zip"
E5_DIR = ROOT / "work/esin_effects_20261221/e5"
T3_PRED_DIR = ROOT / "outputs/esin_tier3_20261217/predictions"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(df: pd.DataFrame, name: str) -> Path:
    out = OUT_DIR / name
    df.to_csv(out, index=False, float_format="%.17g", lineterminator="\n")
    return out


def ci95(arr: np.ndarray) -> tuple[float, float, int]:
    fin = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return float("nan"), float("nan"), 0
    lo, hi = np.quantile(fin, [0.025, 0.975], method="linear")
    return float(lo), float(hi), int(len(fin))


def crossed_weighted_means_sparse_cells(
    ev_idx: np.ndarray,
    st_idx: np.ndarray,
    ev_mat: np.ndarray,
    st_mat: np.ndarray,
    base_w: np.ndarray,
    values: np.ndarray,
    block: int = 250,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact crossed Poisson(1) weighted means for arbitrary (n_ev, n_st) sizes
    by compressing windows into unique (event, station) pairs first."""
    # Map each window to a unique (ev, st) pair
    n_st = st_mat.shape[1]
    pair_key = ev_idx.astype(np.int64) * n_st + st_idx.astype(np.int64)
    uniq_keys, inv = np.unique(pair_key, return_inverse=True)
    u_ev = uniq_keys // n_st
    u_st = uniq_keys % n_st
    n_u = len(uniq_keys)
    n_cols = values.shape[1]

    w_u = np.bincount(inv, weights=base_w, minlength=n_u).astype(np.float64)
    wv_u = np.empty((n_u, n_cols), dtype=np.float64)
    for c in range(n_cols):
        wv_u[:, c] = np.bincount(inv, weights=base_w * values[:, c], minlength=n_u)

    means = np.full((DRAWS, n_cols), np.nan, dtype=np.float64)
    valid = np.zeros(DRAWS, dtype=bool)
    for start in range(0, DRAWS, block):
        end = min(start + block, DRAWS)
        m = ev_mat[start:end, u_ev].astype(np.float64) * st_mat[start:end, u_st].astype(np.float64)
        denom = m @ w_u
        ok = denom > 0.0
        valid[start:end] = ok
        num = m @ wv_u
        if ok.all():
            means[start:end] = num / denom[:, None]
        elif ok.any():
            means[start:end][ok] = num[ok] / denom[ok, None]
    return means, valid


def load_e5_panel_predictions(panel: str, frame: pd.DataFrame, regime: str = "Static", rule: str = "restricted_A") -> dict[tuple[str, int], dict[str, np.ndarray]]:
    records = json.loads((E5_DIR / "predictions.json").read_bytes())
    order_hash = hashlib.sha256(("\n".join(frame["window_id"].astype(str)) + "\n").encode()).hexdigest()
    matches = [r for r in records if r["panel"] == panel and r["regime"] == regime and r["rule"] == rule]
    assert len(matches) == 6, f"Expected 6 E5 records for {(panel, regime, rule)}, got {len(matches)}"
    out = {}
    for r in matches:
        assert r["windows"] == len(frame) and r["ordered_ids"] == order_hash
        rel = r["predictions"]["path"].split("/E5/eval/")[1]
        p = E5_DIR / rel
        assert p.stat().st_size == r["predictions"]["bytes"]
        assert sha256_file(p) == r["predictions"]["sha256"]
        with np.load(p, allow_pickle=False) as z:
            out[(r["arm"], int(r["seed"]))] = {k: z[k].copy() for k in z.files}
    return out


# =============================================================================
# BLOCK 1: U.S. Static PhaseNet pooled w_i/3 quantiles (E7 CEED & PNSN)
# =============================================================================
def block_1_us_static_phasenet_pooled_quantiles(paths: dict[str, Path], z_or: zipfile.ZipFile) -> pd.DataFrame:
    t0 = time.perf_counter()
    arch = pd.read_csv(io.BytesIO(z_or.read("Online_Resources/Tables/OR3/E7_phasenet_external_summary.csv")), float_precision="round_trip")
    rows = []

    bin_defs = {
        "all": lambda p: np.ones(len(p), dtype=bool),
        "leading": lambda p: p < 3 * NS,
        "interior": lambda p: (p >= 3 * NS) & (p < 27 * NS),
        "trailing": lambda p: p >= 27 * NS,
        "[3,4)": lambda p: (p >= 3 * NS) & (p < 4 * NS),
        "[4,8)": lambda p: (p >= 4 * NS) & (p < 8 * NS),
        "[8,12)": lambda p: (p >= 8 * NS) & (p < 12 * NS),
        "[12,27)": lambda p: (p >= 12 * NS) & (p < 27 * NS),
    }

    for panel in ("CEED", "PNSN"):
        frame = core.load_panel_dataframe(panel, paths)
        pred = pd.read_parquet(paths[f"PhaseNet_{panel}"]).reset_index(drop=True)
        assert len(pred) == len(frame)
        np.testing.assert_array_equal(pred["window_id"].to_numpy(), frame["window_id"].to_numpy())
        p_rel = frame["p_rel_ns"].to_numpy(np.int64)
        np.testing.assert_array_equal(pred["p_rel_ns"].to_numpy(np.int64), p_rel)

        for scope, mask_fn in bin_defs.items():
            mask = mask_fn(p_rel)
            sub_f = frame.loc[mask]
            sub_p = pred.loc[mask]
            w = core.compute_event_equal_weights(sub_f)
            w3 = np.repeat(w / 3.0, 3)

            for decoder, suf in [("restricted", "7_2993"), ("full", "0_3000")]:
                err_A = np.column_stack([sub_p[f"A_{s}_abs_err_{suf}_s"].to_numpy(np.float64) for s in SEEDS])
                err_B = np.column_stack([sub_p[f"B_{s}_abs_err_{suf}_s"].to_numpy(np.float64) for s in SEEDS])

                mae_A = float((w @ err_A).mean())
                mae_B = float((w @ err_B).mean())
                hit500_A = float((w @ (err_A <= 0.5 + 1e-12)).mean())
                hit500_B = float((w @ (err_B <= 0.5 + 1e-12)).mean())
                gt5_A = float((w @ (err_A > 5.0 + 1e-12)).mean())
                gt5_B = float((w @ (err_B > 5.0 + 1e-12)).mean())

                # Verify old seed-mean quantiles AND MAE match archived E7 summary exactly
                old_row = arch[(arch["panel"] == panel) & (arch["scope"] == scope) & (arch["decoder"] == decoder)].iloc[0]
                assert abs(mae_A - old_row["A_MAE_s"]) < 1e-11, (panel, scope, decoder, mae_A, old_row["A_MAE_s"])
                assert abs(mae_B - old_row["B_MAE_s"]) < 1e-11
                old_med_A = float(np.mean([core.compute_weighted_quantile(err_A[:, k], w, 0.50) for k in range(3)]))
                old_med_B = float(np.mean([core.compute_weighted_quantile(err_B[:, k], w, 0.50) for k in range(3)]))
                old_q95_A = float(np.mean([core.compute_weighted_quantile(err_A[:, k], w, 0.95) for k in range(3)]))
                old_q95_B = float(np.mean([core.compute_weighted_quantile(err_B[:, k], w, 0.95) for k in range(3)]))
                assert abs(old_med_A - old_row["A_MedAE_s"]) < 1e-6, (panel, scope, old_med_A, old_row["A_MedAE_s"])
                assert abs(old_q95_A - old_row["A_Q95_s"]) < 1e-6, (panel, scope, old_q95_A, old_row["A_Q95_s"])

                # Unified pooled w_i/3 quantiles
                p_med_A = core.compute_weighted_quantile(err_A.ravel(), w3, 0.50)
                p_med_B = core.compute_weighted_quantile(err_B.ravel(), w3, 0.50)
                p_q90_A = core.compute_weighted_quantile(err_A.ravel(), w3, 0.90)
                p_q90_B = core.compute_weighted_quantile(err_B.ravel(), w3, 0.90)
                p_q95_A = core.compute_weighted_quantile(err_A.ravel(), w3, 0.95)
                p_q95_B = core.compute_weighted_quantile(err_B.ravel(), w3, 0.95)
                p_q99_A = core.compute_weighted_quantile(err_A.ravel(), w3, 0.99)
                p_q99_B = core.compute_weighted_quantile(err_B.ravel(), w3, 0.99)

                rows.append(dict(
                    panel=panel, scope=scope, decoder=decoder, tau=np.nan, windows=int(len(sub_f)),
                    A_MAE_s=mae_A, B_MAE_s=mae_B, delta_MAE_s=mae_B - mae_A,
                    A_hit500=hit500_A, B_hit500=hit500_B, A_gross_gt5s=gt5_A, B_gross_gt5s=gt5_B,
                    old_seedmean_A_MedAE_s=old_med_A, old_seedmean_B_MedAE_s=old_med_B,
                    old_seedmean_A_Q95_s=old_q95_A, old_seedmean_B_Q95_s=old_q95_B,
                    pooled_A_MedAE_s=p_med_A, pooled_B_MedAE_s=p_med_B, delta_pooled_MedAE_s=p_med_B - p_med_A,
                    pooled_A_Q90_s=p_q90_A, pooled_B_Q90_s=p_q90_B, delta_pooled_Q90_s=p_q90_B - p_q90_A,
                    pooled_A_Q95_s=p_q95_A, pooled_B_Q95_s=p_q95_B, delta_pooled_Q95_s=p_q95_B - p_q95_A,
                    pooled_A_Q99_s=p_q99_A, pooled_B_Q99_s=p_q99_B, delta_pooled_Q99_s=p_q99_B - p_q99_A,
                ))

            # Also check threshold tau = 0.30 on scope == 'all' (Table S3.4)
            if scope == "all":
                tau32 = np.float32(0.30)
                err_A = np.column_stack([sub_p[f"A_{s}_abs_err_0_3000_s"].to_numpy(np.float64) for s in SEEDS])
                err_B = np.column_stack([sub_p[f"B_{s}_abs_err_0_3000_s"].to_numpy(np.float64) for s in SEEDS])
                det_A = np.column_stack([(sub_p[f"A_{s}_peak_prob_0_3000"].to_numpy(np.float32) >= tau32) for s in SEEDS])
                det_B = np.column_stack([(sub_p[f"B_{s}_peak_prob_0_3000"].to_numpy(np.float32) >= tau32) for s in SEEDS])

                dA_k = np.array([float(w[det_A[:, k]].sum()) for k in range(3)])
                dB_k = np.array([float(w[det_B[:, k]].sum()) for k in range(3)])
                cmae_A = float(np.mean([(w[det_A[:, k]] @ err_A[det_A[:, k], k]) / dA_k[k] for k in range(3)]))
                cmae_B = float(np.mean([(w[det_B[:, k]] @ err_B[det_B[:, k], k]) / dB_k[k] for k in range(3)]))
                old_med_A = float(np.mean([core.compute_weighted_quantile(err_A[det_A[:, k], k], w[det_A[:, k]], 0.50) for k in range(3)]))
                old_med_B = float(np.mean([core.compute_weighted_quantile(err_B[det_B[:, k], k], w[det_B[:, k]], 0.50) for k in range(3)]))
                old_q95_A = float(np.mean([core.compute_weighted_quantile(err_A[det_A[:, k], k], w[det_A[:, k]], 0.95) for k in range(3)]))
                old_q95_B = float(np.mean([core.compute_weighted_quantile(err_B[det_B[:, k], k], w[det_B[:, k]], 0.95) for k in range(3)]))

                # Equal-seed pooled conditional weights: w_i / (3 * D_k) on detected windows (reduces to w_i/3 when D_k=1)
                wa_eq = np.concatenate([w[det_A[:, k]] / (3.0 * dA_k[k]) for k in range(3)])
                ea_eq = np.concatenate([err_A[det_A[:, k], k] for k in range(3)])
                wb_eq = np.concatenate([w[det_B[:, k]] / (3.0 * dB_k[k]) for k in range(3)])
                eb_eq = np.concatenate([err_B[det_B[:, k], k] for k in range(3)])

                p_med_A = core.compute_weighted_quantile(ea_eq, wa_eq, 0.50)
                p_med_B = core.compute_weighted_quantile(eb_eq, wb_eq, 0.50)
                p_q95_A = core.compute_weighted_quantile(ea_eq, wa_eq, 0.95)
                p_q95_B = core.compute_weighted_quantile(eb_eq, wb_eq, 0.95)

                # Also check global detected weight pooling: w_i / sum(D_k)
                wa_gl = np.concatenate([w[det_A[:, k]] for k in range(3)])
                wb_gl = np.concatenate([w[det_B[:, k]] for k in range(3)])
                g_med_A = core.compute_weighted_quantile(ea_eq, wa_gl, 0.50)
                g_med_B = core.compute_weighted_quantile(eb_eq, wb_gl, 0.50)
                g_q95_A = core.compute_weighted_quantile(ea_eq, wa_gl, 0.95)
                g_q95_B = core.compute_weighted_quantile(eb_eq, wb_gl, 0.95)
                print(
                    f"[Block 1 tau=0.30 {panel}] cMAE={cmae_A:.3f}/{cmae_B:.3f} | "
                    f"seedmean Med/Q95=({old_med_A:.3f}/{old_med_B:.3f}, {old_q95_A:.3f}/{old_q95_B:.3f}) | "
                    f"pooled_eq Med/Q95=({p_med_A:.3f}/{p_med_B:.3f}, {p_q95_A:.3f}/{p_q95_B:.3f}) | "
                    f"pooled_gl Med/Q95=({g_med_A:.3f}/{g_med_B:.3f}, {g_q95_A:.3f}/{g_q95_B:.3f})"
                )
                rows.append(dict(
                    panel=panel, scope="all", decoder="threshold", tau=0.30, windows=int(len(sub_f)),
                    A_MAE_s=cmae_A, B_MAE_s=cmae_B, delta_MAE_s=cmae_B - cmae_A,
                    A_hit500=np.nan, B_hit500=np.nan, A_gross_gt5s=np.nan, B_gross_gt5s=np.nan,
                    old_seedmean_A_MedAE_s=old_med_A, old_seedmean_B_MedAE_s=old_med_B,
                    old_seedmean_A_Q95_s=old_q95_A, old_seedmean_B_Q95_s=old_q95_B,
                    pooled_A_MedAE_s=p_med_A, pooled_B_MedAE_s=p_med_B, delta_pooled_MedAE_s=p_med_B - p_med_A,
                    pooled_A_Q90_s=np.nan, pooled_B_Q90_s=np.nan, delta_pooled_Q90_s=np.nan,
                    pooled_A_Q95_s=p_q95_A, pooled_B_Q95_s=p_q95_B, delta_pooled_Q95_s=p_q95_B - p_q95_A,
                    pooled_A_Q99_s=np.nan, pooled_B_Q99_s=np.nan, delta_pooled_Q99_s=np.nan,
                ))

    df = pd.DataFrame(rows)
    print(f"[Block 1] Done in {time.perf_counter() - t0:.2f}s — {len(df)} rows.")
    return df


# =============================================================================
# BLOCK 2: Table S5.3 unified 10k fixed-base crossed 95% CIs (CRLBD_B, CEED, PNSN)
# =============================================================================
def block_2_table_s5_3_10k(paths: dict[str, Path], z_or: zipfile.ZipFile) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()
    arch_cr = pd.read_csv(io.BytesIO(z_or.read("Online_Resources/Tables/OR3/crossed_results.csv")), float_precision="round_trip")
    arch_t4 = pd.read_csv(io.BytesIO(z_or.read("Online_Resources/Tables/OR3/unified_table4_primary_10k.csv")), float_precision="round_trip")
    e1_dec = pd.read_csv(ROOT / "outputs/esin_v2_20261220/E1/E1_AB_decomposition.csv", float_precision="round_trip").query("seed == 'mean3'").set_index(["panel", "model"])

    rows = []
    spot = {}

    panel_specs = [
        ("CRLBD_B", "CRLBD", ["CZ", "C", "Z", "CZ_static", "CZ_match", "C_no_time", "CZ_no_time", "PhaseNet_full", "PhaseNet_restricted", "PhaseNet_250"]),
        ("CEED", "CEED", ["CZ", "C", "Z", "CZ_static", "CZ_match", "CZ_no_time", "C_no_time"]),
        ("PNSN", "PNSN", ["CZ", "C", "Z", "CZ_static", "CZ_match", "C_no_time", "CZ_no_time"]),
    ]

    for panel, domain, models in panel_specs:
        frame_e1, picks_e1 = e1_mod.load_panel(panel)
        frame = core.load_panel_dataframe(panel, paths)
        np.testing.assert_array_equal(frame_e1["window_id"].to_numpy(), frame["window_id"].to_numpy())
        (ev_mat, st_mat), (ev_lookup, st_lookup) = core.load_resampling_matrices(domain, frame, paths)
        ev_i = ev_lookup.loc[frame["event_id"]].to_numpy(np.int64)
        st_i = st_lookup.loc[frame["station_id"]].to_numpy(np.int64)
        w = frame["weight"].to_numpy(np.float64)
        truth_ns = frame["p_rel_ns"].to_numpy(np.int64)

        # Also add Dynamic PhaseNet (restricted) from verified per_window parquet
        dyn_df = pd.read_parquet(paths[f"PhaseNet_dynamic_{panel}"]).reset_index(drop=True)
        if not np.array_equal(dyn_df["window_id"].to_numpy(), frame["window_id"].to_numpy()):
            dyn_df = dyn_df.set_index("window_id").loc[frame["window_id"]].reset_index()
        np.testing.assert_array_equal(dyn_df["window_id"].to_numpy(), frame["window_id"].to_numpy())

        diffs_list = []
        model_all = models + ["Dynamic_PhaseNet_restricted"]
        for m in models:
            da = np.mean([np.abs(picks_e1[m, "A", str(s)].astype(np.int64) * SAMPLE - truth_ns) / NS for s in SEEDS], axis=0)
            db = np.mean([np.abs(picks_e1[m, "B", str(s)].astype(np.int64) * SAMPLE - truth_ns) / NS for s in SEEDS], axis=0)
            diffs_list.append(db - da)
        # Dynamic PhaseNet
        da_dyn = np.mean([dyn_df[f"A_{s}_abs_error_s"].to_numpy(np.float64) for s in SEEDS], axis=0)
        db_dyn = np.mean([dyn_df[f"B_{s}_abs_error_s"].to_numpy(np.float64) for s in SEEDS], axis=0)
        diffs_list.append(db_dyn - da_dyn)

        vals = np.column_stack(diffs_list)
        means, valid = crossed_weighted_means_sparse_cells(ev_i, st_i, ev_mat, st_mat, w, vals)
        assert int(valid.sum()) == DRAWS

        for k, m in enumerate(model_all):
            pt = float(w @ vals[:, k])
            lo, hi, vd = ci95(means[:, k])
            if m != "Dynamic_PhaseNet_restricted":
                ref_dec = e1_dec.loc[(panel, m)]
                assert abs(pt - ref_dec["Delta_B_minus_A_s"]) < 1e-11, (panel, m, pt, ref_dec["Delta_B_minus_A_s"])
                dS_pt = float(ref_dec["geometric_gap_s"])
                dG_pt = float(ref_dec["gain_gap_s"])
            else:
                dS_pt, dG_pt = np.nan, np.nan

            # Cross-check against crossed_results / unified_table4_primary_10k
            if panel == "CRLBD_B" and m in ("CZ", "C", "Z"):
                cr_row = arch_cr[(arch_cr["selection"] == "restricted_A") & (arch_cr["model"] == f"{m}40") & (arch_cr["estimand"] == "Delta_E")].iloc[0]
                assert abs(lo - cr_row["ci_low"]) < 1e-12 and abs(hi - cr_row["ci_high"]) < 1e-12
            if panel in ("CEED", "PNSN") and m in ("CZ", "C", "Z"):
                t4_row = arch_t4[(arch_t4["panel"] == panel) & (arch_t4["model"] == f"{m}40")].iloc[0]
                assert abs(lo - t4_row["ci_low_s"]) < 1e-12 and abs(hi - t4_row["ci_high_s"]) < 1e-12

            rows.append(dict(
                panel=panel, model=m, dM_s=pt, dM_ci_low_s=lo, dM_ci_high_s=hi,
                dS_s=dS_pt, dG_s=dG_pt, draws=DRAWS, valid_draws=vd,
                seed=core.DOMAIN_SEEDS[domain], method="crossed_poisson_fixed_base_weight",
            ))
            if (panel == "CRLBD_B" and m in ("C_no_time", "PhaseNet_250")) or (panel == "CEED" and m == "C_no_time"):
                spot[(panel, m)] = (domain, ev_i, st_i, w, vals[:, k], means[:50, k].copy())

    df = pd.DataFrame(rows)
    print(f"[Block 2] Done in {time.perf_counter() - t0:.2f}s — {len(df)} Table S5.3 rows verified (<1e-12 parity with crossed_results & Table 4).")
    return df, spot


# =============================================================================
# BLOCK 3: Table S5.6 / E3 14-threshold Static PhaseNet unified 10k crossed (95%)
# =============================================================================
def block_3_e3_14threshold_10k(paths: dict[str, Path], z_or: zipfile.ZipFile) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()
    arch_e3 = pd.read_csv(io.BytesIO(z_or.read("Online_Resources/Tables/OR5/E3_multithreshold_summary.csv")), float_precision="round_trip")
    rows = []
    spot = {}

    panel_scopes = [
        ("CRLBD_A", "CRLBD", ["all"]),
        ("CRLBD_B", "CRLBD", ["all", "leading", "interior", "trailing"]),
        ("CEED", "CEED", ["all"]),
        ("PNSN", "PNSN", ["all"]),
    ]

    seg_masks = {
        "all": lambda p: np.ones(len(p), dtype=bool),
        "leading": lambda p: p < 3 * NS,
        "interior": lambda p: (p >= 3 * NS) & (p < 27 * NS),
        "trailing": lambda p: p >= 27 * NS,
    }

    for panel, domain, scopes in panel_scopes:
        frame = core.load_panel_dataframe(panel, paths)
        (ev_mat, st_mat), (ev_lookup, st_lookup) = core.load_resampling_matrices(domain, frame, paths)
        p_rel = frame["p_rel_ns"].to_numpy(np.int64)

        # Load per-seed full-window peak prob (float32) & abs error (float64)
        prob_A, prob_B, err_A, err_B = [], [], [], []
        if panel.startswith("CRLBD"):
            e5_p = load_e5_panel_predictions(panel, frame, regime="Static", rule="restricted_A")
            for s in SEEDS:
                for arm, pl, el in [("A", prob_A, err_A), ("B", prob_B, err_B)]:
                    d = e5_p[(arm, s)]
                    pl.append(d["P_max_probability"].astype(np.float32))
                    el.append(np.abs(d["P_argmax_full"].astype(np.int64) * SAMPLE - p_rel) / NS)
        else:
            pred = pd.read_parquet(paths[f"PhaseNet_{panel}"]).reset_index(drop=True)
            np.testing.assert_array_equal(pred["window_id"].to_numpy(), frame["window_id"].to_numpy())
            for s in SEEDS:
                for arm, pl, el in [("A", prob_A, err_A), ("B", prob_B, err_B)]:
                    pl.append(pred[f"{arm}_{s}_peak_prob_0_3000"].to_numpy(np.float32))
                    el.append(pred[f"{arm}_{s}_abs_err_0_3000_s"].to_numpy(np.float64))

        for scope in scopes:
            mask = seg_masks[scope](p_rel)
            sub_f = frame.loc[mask]
            w = core.compute_event_equal_weights(sub_f)
            ev_i = ev_lookup.loc[sub_f["event_id"]].to_numpy(np.int64)
            st_i = st_lookup.loc[sub_f["station_id"]].to_numpy(np.int64)

            # Build matrix of all 14 taus x 2 arms x 3 seeds x 3 quantities (det, suc500, det*err)
            # Total cols = 14 * 18 = 252
            n_sub = int(mask.sum())
            cols = np.empty((n_sub, len(TAUS) * 18), dtype=np.float64)
            for ti, tau in enumerate(TAUS):
                tau32 = np.float32(tau)
                base_col = ti * 18
                for arm_i, (pl, el) in enumerate([(prob_A, err_A), (prob_B, err_B)]):
                    for si in range(3):
                        dm = pl[si][mask] >= tau32
                        ae = el[si][mask]
                        c0 = base_col + (arm_i * 3 + si) * 3
                        cols[:, c0] = dm.astype(np.float64)
                        cols[:, c0 + 1] = (dm & (ae <= 0.5 + 1e-12)).astype(np.float64)
                        cols[:, c0 + 2] = np.where(dm, ae, 0.0)

            pt_all = w @ cols  # (252,)
            dr_all, valid = crossed_weighted_means_sparse_cells(ev_i, st_i, ev_mat, st_mat, w, cols, block=250)
            assert int(valid.sum()) == DRAWS, (panel, scope, valid.sum())

            for ti, tau in enumerate(TAUS):
                base_col = ti * 18
                ref_r = arch_e3[(arch_e3["panel"] == panel) & (arch_e3["scope"] == scope) & np.isclose(arch_e3["tau"], tau)].iloc[0]

                def extract(vec_pt, mat_dr, arm_i):
                    d_p = np.array([vec_pt[base_col + (arm_i * 3 + si) * 3] for si in range(3)])
                    s_p = np.array([vec_pt[base_col + (arm_i * 3 + si) * 3 + 1] for si in range(3)])
                    e_p = np.array([vec_pt[base_col + (arm_i * 3 + si) * 3 + 2] for si in range(3)])
                    d_d = np.stack([mat_dr[:, base_col + (arm_i * 3 + si) * 3] for si in range(3)], axis=0)
                    s_d = np.stack([mat_dr[:, base_col + (arm_i * 3 + si) * 3 + 1] for si in range(3)], axis=0)
                    e_d = np.stack([mat_dr[:, base_col + (arm_i * 3 + si) * 3 + 2] for si in range(3)], axis=0)

                    det_pt = float(d_p.mean())
                    suc_pt = float(s_p.mean())
                    chit_pt = suc_pt / det_pt if det_pt > 0 else float("nan")
                    cmae_pt = float(np.mean(e_p / d_p)) if np.all(d_p > 0) else float("nan")

                    det_dr = d_d.mean(axis=0)
                    suc_dr = s_d.mean(axis=0)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        chit_dr = np.where(det_dr > 0, suc_dr / det_dr, np.nan)
                        seed_cmae = np.where(d_d > 0, e_d / d_d, np.nan)
                        cmae_dr = np.where(np.all(d_d > 0, axis=0), seed_cmae.mean(axis=0), np.nan)
                    return dict(
                        detection_rate=(det_pt, det_dr),
                        success_500ms=(suc_pt, suc_dr),
                        conditional_hit_500ms=(chit_pt, chit_dr),
                        conditional_MAE_s=(cmae_pt, cmae_dr),
                    )

                rA = extract(pt_all, dr_all, 0)
                rB = extract(pt_all, dr_all, 1)

                for met in ("detection_rate", "success_500ms", "conditional_hit_500ms", "conditional_MAE_s"):
                    pA, dA = rA[met]
                    pB, dB = rB[met]
                    d_pt = pB - pA if (np.isfinite(pA) and np.isfinite(pB)) else float("nan")
                    if np.isfinite(ref_r[f"delta_{met}"]):
                        assert abs(d_pt - float(ref_r[f"delta_{met}"])) < 1e-10, (panel, scope, tau, met, d_pt, ref_r[f"delta_{met}"])
                    a_lo, a_hi, _ = ci95(dA)
                    b_lo, b_hi, _ = ci95(dB)
                    d_lo, d_hi, vd = ci95(dB - dA)
                    rows.append(dict(
                        panel=panel, scope=scope, tau=float(tau), windows=n_sub, metric=met,
                        A=pA, A_ci_low=a_lo, A_ci_high=a_hi,
                        B=pB, B_ci_low=b_lo, B_ci_high=b_hi,
                        delta=d_pt, delta_ci_low=d_lo, delta_ci_high=d_hi,
                        draws=DRAWS, valid_draws=vd, seed=core.DOMAIN_SEEDS[domain],
                        method="crossed_poisson_fixed_base_weight",
                    ))
                    if scope == "all" and np.isclose(tau, 0.30) and met == "detection_rate" and panel in ("CRLBD_B", "CEED"):
                        # Store mean detection difference per window for 50-draw spot check
                        det_diff = (
                            np.mean([(prob_B[si][mask] >= np.float32(0.30)).astype(np.float64) for si in range(3)], axis=0)
                            - np.mean([(prob_A[si][mask] >= np.float32(0.30)).astype(np.float64) for si in range(3)], axis=0)
                        )
                        spot[(f"E3_{panel}", "tau0.30_det")] = (domain, ev_i, st_i, w, det_diff, (dB - dA)[:50].copy())

        print(f"[Block 3] Finished {panel} ({scopes}) at {time.perf_counter() - t0:.1f}s")

    df = pd.DataFrame(rows)
    print(f"[Block 3] Done in {time.perf_counter() - t0:.2f}s — {len(df)} unified 10k 14-threshold rows, all point estimates match <1e-10.")
    return df, spot


# =============================================================================
# BLOCK 4: Matched-session CZ_static vs CZ_match BR conditional interior (10k)
# =============================================================================
def block_4_cz_match_br_interior_10k(paths: dict[str, Path]) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()
    br = core.load_panel_dataframe("BR", paths)
    (ev_mat, st_mat), (ev_lookup, st_lookup) = core.load_resampling_matrices("BR", br, paths)
    p_rel = br["p_rel_ns"].to_numpy(np.int64)
    int_mask = (p_rel >= 3 * NS) & (p_rel < 27 * NS)
    assert int(int_mask.sum()) == 9305
    sub = br.loc[int_mask]
    w_int = core.compute_event_equal_weights(sub)
    ev_i = ev_lookup.loc[sub["event_id"]].to_numpy(np.int64)
    st_i = st_lookup.loc[sub["station_id"]].to_numpy(np.int64)
    t_int = p_rel[int_mask]

    def load_tier3_br(prefix: str) -> tuple[np.ndarray, np.ndarray]:
        ea = np.mean([
            np.abs(np.load(T3_PRED_DIR / f"{prefix}_A_{s}.npz", allow_pickle=False)["BR"][int_mask].astype(np.int64) * SAMPLE - t_int) / NS
            for s in SEEDS
        ], axis=0)
        eb = np.mean([
            np.abs(np.load(T3_PRED_DIR / f"{prefix}_B_{s}.npz", allow_pickle=False)["BR"][int_mask].astype(np.int64) * SAMPLE - t_int) / NS
            for s in SEEDS
        ], axis=0)
        return ea, eb

    st_a, st_b = load_tier3_br("CZ_static")
    ma_a, ma_b = load_tier3_br("CZ_match")
    d_static = st_b - st_a
    d_match = ma_b - ma_a
    d_shift = d_match - d_static

    vals = np.column_stack([st_a, st_b, d_static, ma_a, ma_b, d_match, d_shift])
    means, valid = crossed_weighted_means_sparse_cells(ev_i, st_i, ev_mat, st_mat, w_int, vals)
    assert int(valid.sum()) == DRAWS

    names = ["CZ_static_A", "CZ_static_B", "CZ_static_Delta", "CZ_match_A", "CZ_match_B", "CZ_match_Delta", "Shift_match_minus_static"]
    rows = []
    for k, nm in enumerate(names):
        pt = float(w_int @ vals[:, k])
        lo, hi, vd = ci95(means[:, k])
        rows.append(dict(
            panel="BR_fixed_interior", windows=9305, estimand=nm,
            estimate_s=pt, ci_low_s=lo, ci_high_s=hi,
            draws=DRAWS, valid_draws=vd, seed=2026121702,
            method="crossed_poisson_fixed_base_weight",
        ))
    df = pd.DataFrame(rows)
    # Sanity check point estimates match archived +2.606, +2.566, -0.040
    st_pt = df.loc[df["estimand"] == "CZ_static_Delta", "estimate_s"].iloc[0]
    ma_pt = df.loc[df["estimand"] == "CZ_match_Delta", "estimate_s"].iloc[0]
    sh_pt = df.loc[df["estimand"] == "Shift_match_minus_static", "estimate_s"].iloc[0]
    sh_lo = df.loc[df["estimand"] == "Shift_match_minus_static", "ci_low_s"].iloc[0]
    sh_hi = df.loc[df["estimand"] == "Shift_match_minus_static", "ci_high_s"].iloc[0]
    assert abs(round(st_pt, 3) - 2.606) < 1e-9, st_pt
    assert abs(round(ma_pt, 3) - 2.566) < 1e-9, ma_pt
    assert abs(round(sh_pt, 3) - (-0.040)) < 1e-9, sh_pt
    print(f"[Block 4] Done in {time.perf_counter() - t0:.2f}s — CZ_static={st_pt:+.6f}, CZ_match={ma_pt:+.6f}, shift={sh_pt:+.6f} [{sh_lo:+.6f}, {sh_hi:+.6f}] s (10,000 draws)")
    spot = {("BR_interior", "CZ_match_shift"): ("BR", ev_i, st_i, w_int, d_shift, means[:50, 6].copy())}
    return df, spot


# =============================================================================
# BLOCK 5: BR 6-bin position intervals for C & CZ (canonical 10k seed 2026121702)
# =============================================================================
def block_5_br_6bin_positions_10k(paths: dict[str, Path], z_or: zipfile.ZipFile) -> tuple[pd.DataFrame, dict]:
    t0 = time.perf_counter()
    arch_pos = pd.read_csv(io.BytesIO(z_or.read("Online_Resources/Tables/OR3/position_results.csv")), float_precision="round_trip")
    br = core.load_panel_dataframe("BR", paths)
    (ev_mat, st_mat), (ev_lookup, st_lookup) = core.load_resampling_matrices("BR", br, paths)
    p_rel = br["p_rel_ns"].to_numpy(np.int64)

    bins = [
        (1, "[0.07,3)", p_rel < 3 * NS),
        (2, "[3,4)", (p_rel >= 3 * NS) & (p_rel < 4 * NS)),
        (3, "[4,8)", (p_rel >= 4 * NS) & (p_rel < 8 * NS)),
        (4, "[8,12)", (p_rel >= 8 * NS) & (p_rel < 12 * NS)),
        (5, "[12,27)", (p_rel >= 12 * NS) & (p_rel < 27 * NS)),
        (6, "[27,29.93]", p_rel >= 27 * NS),
    ]

    rows = []
    spot = {}
    for bin_id, label, mask in bins:
        sub = br.loc[mask]
        w_sub = core.compute_event_equal_weights(sub)
        ev_i = ev_lookup.loc[sub["event_id"]].to_numpy(np.int64)
        st_i = st_lookup.loc[sub["station_id"]].to_numpy(np.int64)
        t_sub = p_rel[mask]

        cols = []
        models_b = ["C", "CZ", "Z"]
        for m in models_b:
            ea = np.mean([np.abs(sub[f"A_{m}_b40_s{s}"].to_numpy(np.int64) * SAMPLE - t_sub) / NS for s in SEEDS], axis=0)
            eb = np.mean([np.abs(sub[f"B_{m}_b40_s{s}"].to_numpy(np.int64) * SAMPLE - t_sub) / NS for s in SEEDS], axis=0)
            cols.extend([ea, eb, eb - ea])
        mat = np.column_stack(cols)
        means, valid = crossed_weighted_means_sparse_cells(ev_i, st_i, ev_mat, st_mat, w_sub, mat)

        for k, m in enumerate(models_b):
            pt_a = float(w_sub @ mat[:, 3 * k])
            pt_b = float(w_sub @ mat[:, 3 * k + 1])
            pt_d = float(w_sub @ mat[:, 3 * k + 2])
            a_lo, a_hi, _ = ci95(means[:, 3 * k])
            b_lo, b_hi, _ = ci95(means[:, 3 * k + 1])
            d_lo, d_hi, vd = ci95(means[:, 3 * k + 2])
            if m in ("C", "CZ"):
                old = arch_pos[(arch_pos["dataset"] == "BR") & (arch_pos["input"] == m) & (arch_pos["bin_id"] == bin_id)].iloc[0]
                assert abs(pt_a - old["A_s"]) < 1e-10 and abs(pt_b - old["B_s"]) < 1e-10 and abs(pt_d - old["B_minus_A_s"]) < 1e-10
            rows.append(dict(
                dataset="BR", input=m, epoch_budget=40, bin_id=bin_id, position_s=label,
                events=int(sub["event_id"].nunique()), stations=int(sub["station_id"].nunique()),
                records=int(sub["record_id"].nunique()), windows=int(len(sub)),
                A_s=pt_a, A_ci_low_s=a_lo, A_ci_high_s=a_hi,
                B_s=pt_b, B_ci_low_s=b_lo, B_ci_high_s=b_hi,
                B_minus_A_s=pt_d, lower_s=d_lo, upper_s=d_hi,
                level_pct=95, draws=DRAWS, valid_draws=vd, seed=2026121702,
                method="crossed_poisson_fixed_base_weight",
            ))
            if m == "C" and bin_id == 1:
                spot[("BR_6bin", "C_bin1")] = ("BR", ev_i, st_i, w_sub, mat[:, 3 * k + 2], means[:50, 3 * k + 2].copy())

    df = pd.DataFrame(rows)
    print(f"[Block 5] Done in {time.perf_counter() - t0:.2f}s — {len(df)} BR 6-bin rows unified to canonical 10,000 draws.")
    return df, spot


# =============================================================================
# BLOCK 6: Independent unvectorized 50-draw spot check across all new blocks
# =============================================================================
def block_6_spot_check(paths: dict[str, Path], spot_items: dict) -> dict[str, float]:
    t0 = time.perf_counter()
    cache_mats = {}
    max_diffs = {}
    for label, (domain, ev_i, st_i, w, val, vec50) in spot_items.items():
        if domain not in cache_mats:
            base_panel = {"CRLBD": "CRLBD_B", "BR": "BR", "CEED": "CEED", "PNSN": "PNSN"}[domain]
            df_d = core.load_panel_dataframe(base_panel, paths)
            (em, sm), _ = core.load_resampling_matrices(domain, df_d, paths)
            cache_mats[domain] = (em, sm)
        em, sm = cache_mats[domain]
        ref = np.empty(50, dtype=np.float64)
        for d in range(50):
            wd = w * em[d, ev_i] * sm[d, st_i]
            ref[d] = np.sum(wd * val) / np.sum(wd)
        diff = float(np.max(np.abs(ref - vec50)))
        assert diff < 1e-12, (label, diff)
        max_diffs[str(label)] = diff
    print(f"[Block 6] Independent 50-draw spot-check passed in {time.perf_counter() - t0:.2f}s — max diff = {max(max_diffs.values()):.2e}.")
    return max_diffs


def main():
    t_all = time.perf_counter()
    paths = core.resolve_paths("local")
    paths["draws_json"] = DRAWS_JSON
    paths["voltage"] = ROOT / "outputs/esin_joint_20261217/protocol/inputs/voltage.csv"
    z_or = zipfile.ZipFile(OR_ZIP)

    df_b1 = block_1_us_static_phasenet_pooled_quantiles(paths, z_or)
    df_b2, spot2 = block_2_table_s5_3_10k(paths, z_or)
    df_b3, spot3 = block_3_e3_14threshold_10k(paths, z_or)
    df_b4, spot4 = block_4_cz_match_br_interior_10k(paths)
    df_b5, spot5 = block_5_br_6bin_positions_10k(paths, z_or)
    spot_diffs = block_6_spot_check(paths, {**spot2, **spot3, **spot4, **spot5})

    written = [
        write_csv(df_b1, "e7_us_static_phasenet_pooled_quantiles.csv"),
        write_csv(df_b2, "table_s5_3_unified_10k.csv"),
        write_csv(df_b3, "e3_14threshold_nonbr_unified_10k.csv"),
        write_csv(df_b4, "cz_match_br_interior_unified_10k.csv"),
        write_csv(df_b5, "br_6bin_positions_unified_10k.csv"),
    ]

    # Audit qualitative claims in Table S5.6 under unified 10k fixed-base crossed schedule
    s56_audit = {}
    for pan in ("CEED", "PNSN"):
        sub = df_b3[(df_b3["panel"] == pan) & (df_b3["scope"] == "all")]
        det_pos = int((sub[sub["metric"] == "detection_rate"]["delta_ci_low"] > 0).sum())
        suc_pos = int((sub[sub["metric"] == "success_500ms"]["delta_ci_low"] > 0).sum())
        # Check high-threshold conditional changes favoring A
        chit_A = sub[(sub["metric"] == "conditional_hit_500ms") & (sub["delta"] < 0)]
        cmae_A = sub[(sub["metric"] == "conditional_MAE_s") & (sub["delta"] > 0)]
        chit_zero_incl = int(((chit_A["delta_ci_low"] <= 0) & (chit_A["delta_ci_high"] >= 0)).sum())
        cmae_zero_incl = int(((cmae_A["delta_ci_low"] <= 0) & (cmae_A["delta_ci_high"] >= 0)).sum())
        s56_audit[pan] = dict(
            det_ci_pos_of_14=det_pos,
            suc_ci_pos_of_14=suc_pos,
            cond_hit_A_favored_n=len(chit_A),
            cond_hit_A_favored_includes_zero=chit_zero_incl,
            cond_mae_A_favored_n=len(cmae_A),
            cond_mae_A_favored_includes_zero=cmae_zero_incl,
        )

    receipt = dict(
        status="PASS",
        elapsed_s=round(time.perf_counter() - t_all, 2),
        draws_json_sha256=sha256_file(DRAWS_JSON),
        outputs={p.name: dict(bytes=p.stat().st_size, sha256=sha256_file(p)) for p in written},
        table_s5_6_us_10k_audit=s56_audit,
        spot_check_50draw_max_diffs=spot_diffs,
    )
    (OUT_DIR / "remaining_si_10k_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print("\n=== SUMMARY: BLOCK 1 (U.S. Static PhaseNet Pooled w_i/3 Quantiles vs Old Seed-Mean) ===")
    b1_show = df_b1[(df_b1["decoder"].isin(["restricted", "threshold"])) & (df_b1["scope"].isin(["all", "leading", "interior", "trailing"]))]
    print(b1_show[["panel", "scope", "decoder", "old_seedmean_A_MedAE_s", "pooled_A_MedAE_s", "old_seedmean_B_MedAE_s", "pooled_B_MedAE_s", "old_seedmean_A_Q95_s", "pooled_A_Q95_s", "old_seedmean_B_Q95_s", "pooled_B_Q95_s"]].round(3).to_string(index=False))

    print("\n=== SUMMARY: BLOCK 2 (Table S5.3 Unified 10k Crossed 95% CIs) ===")
    print(df_b2[["panel", "model", "dM_s", "dM_ci_low_s", "dM_ci_high_s", "dS_s", "dG_s"]].round(3).to_string(index=False))

    print("\n=== SUMMARY: BLOCK 3 (Table S5.6 US 10k Fixed-Base Audit) ===")
    print(json.dumps(s56_audit, indent=2))

    print("\n=== SUMMARY: BLOCK 4 (Matched-session CZ BR Conditional Interior 10k) ===")
    print(df_b4[["estimand", "estimate_s", "ci_low_s", "ci_high_s"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
