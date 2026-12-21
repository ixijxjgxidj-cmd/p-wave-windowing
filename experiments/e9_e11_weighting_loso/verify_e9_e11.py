"""Independent Adversarial Verification Auditor for ESIN Supplementary Experiments E9, E10, and E11.

Implements ALL 13 mandatory automated checks (Section 12.3) plus PDF/font/unmodified-workspace
checks and a full SHA-256 + byte-size inventory of all 27 CSVs, 10 PDFs, and 3 Markdown reports.

Independence guarantee:
- Does NOT import esin_e9_e11_core.py for statistical computations; re-implements hierarchical
  event-equal weighting, int64-ns residual arithmetic, exact weighted quantiles with Fraction
  tie-breaking, segment reweighting, 12-bin standardization, and analytical p* transition
  solving independently from raw parquets and output CSVs.
- Strictly read-only on all frozen inputs, ESIN_Clean_EN.docx, esin_v2_20261220, and E9-E11 outputs.
- Writes ONLY <ESIN_ROOT>\\outputs\\esin_e9_e11_20261220\\RESULTS_VERIFICATION.json.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pymupdf


# =============================================================================
# Constants & Read-Only Input / Output Paths
# =============================================================================

OUT_ROOT = Path(r"<ESIN_ROOT>\outputs\esin_e9_e11_20261220")
E9_DIR = OUT_ROOT / "09_evaluation_weight_sensitivity"
E10_DIR = OUT_ROOT / "10_matched_interior_evaluation"
E11_DIR = OUT_ROOT / "11_station_robustness"
OUT_JSON = OUT_ROOT / "RESULTS_VERIFICATION.json"

RAW_ROOT = Path(r"<ESIN_ROOT>\outputs")
E5_DYNAMIC_ROOT = Path(r"<ESIN_ROOT>\work\esin_e9_e11_20261220\inputs\e5_dynamic")
RAW_PATHS = {
    "CRLBD_A": RAW_ROOT / r"esin_data_20261214\detail\CRLBD_windows_A.parquet",
    "CRLBD_B": RAW_ROOT / r"esin_data_20261214\detail\CRLBD_windows_B.parquet",
    "CEED": RAW_ROOT / r"esin_data_20261214\detail\CEED_windows.parquet",
    "PNSN": RAW_ROOT / r"esin_data_20261214\detail\PNSN_windows.parquet",
    "BR": RAW_ROOT / r"esin_frozen_20261217\fixed_predictions.parquet",
    "BR_dense": RAW_ROOT / r"esin_frozen_20261217\dense_predictions.parquet",
    "BR_pairs": RAW_ROOT / r"esin_frozen_20261217\pairs_signed_ns.parquet",
    "PhaseNet_CRLBD_A": RAW_ROOT / r"esin_tier3_20261217\metrics\phase01\per_window_PhaseNet_CRLBD_A.parquet",
    "PhaseNet_CRLBD_B": RAW_ROOT / r"esin_tier3_20261217\metrics\phase01\per_window_PhaseNet_CRLBD_B.parquet",
    "PhaseNet_BR": RAW_ROOT / r"esin_tier3_20261217\metrics\phase01\per_window_PhaseNet_BR.parquet",
    "PhaseNet_CEED": RAW_ROOT / r"esin_v2_20261220\E7\E7_phasenet_CEED_predictions.parquet",
    "PhaseNet_PNSN": RAW_ROOT / r"esin_v2_20261220\E7\E7_phasenet_PNSN_predictions.parquet",
    "PhaseNet_dynamic_CRLBD_A": E5_DYNAMIC_ROOT / "per_window_PhaseNet_dynamic_CRLBD_A.parquet",
    "PhaseNet_dynamic_CRLBD_B": E5_DYNAMIC_ROOT / "per_window_PhaseNet_dynamic_CRLBD_B.parquet",
    "PhaseNet_dynamic_CEED": E5_DYNAMIC_ROOT / "per_window_PhaseNet_dynamic_CEED.parquet",
    "PhaseNet_dynamic_PNSN": E5_DYNAMIC_ROOT / "per_window_PhaseNet_dynamic_PNSN.parquet",
    "PhaseNet_dynamic_BR": E5_DYNAMIC_ROOT / "per_window_PhaseNet_dynamic_BR.parquet",
    "PhaseNet_dynamic_BR_dense": E5_DYNAMIC_ROOT / "per_window_PhaseNet_dynamic_BR_dense.parquet",
    "E5_per_seed": RAW_ROOT / r"esin_v2_20261220\E5\E5_per_seed_results.csv",
    "E5_verification": RAW_ROOT / r"esin_v2_20261220\E5\E5_verification.json",
    "E7_summary": RAW_ROOT / r"esin_v2_20261220\E7\E7_phasenet_external_summary.csv",
    "E7_consistency": RAW_ROOT / r"esin_v2_20261220\E7\E7_reference_consistency_check.json",
    "paired_ref": RAW_ROOT / r"esin_evidence_20261217\results\paired.csv",
    "BR_robustness_ref": RAW_ROOT / r"esin_frozen_20261217\BR_robustness.csv",
    "BR_records": RAW_ROOT / r"esin_data_20261214\detail\BR_records.parquet",
    "BR_fixed_eligibility": RAW_ROOT / r"esin_data_20261214\detail\BR_fixed_eligibility.parquet",
    "ESIN_Clean_EN": RAW_ROOT / r"manuscripts\esin_acceptance_polish_20261219\final\ESIN_Clean_EN.docx",
}

SEEDS = (20261106, 20261107, 20261108)
SECOND = 1_000_000_000
SEG_BOUNDS_NS = (3 * SECOND, 27 * SECOND)
TOTAL_SPAN_S = 29.93 - 0.07  # 29.86 s

E9_CSVS = [
    "E9_segment_weights_and_contributions.csv",
    "E9_ternary_grid_results.csv",
    "E9_1d_trailing_weight_curve.csv",
    "E9_ranking_transition_boundaries.csv",
    "E9_predefined_weighting_scenarios.csv",
    "E9_extended_metrics_reweighted.csv",
    "E9_bootstrap_transition_intervals.csv",
    "E9_protocol_sensitivity_summary.csv",
]
E10_CSVS = [
    "E10_record_pairing_audit.csv",
    "E10_matched_interior_results.csv",
    "E10_matched_edge_results.csv",
    "E10_interior_bin_distributions.csv",
    "E10_position_standardized_results.csv",
    "E10_reweighting_diagnostics.csv",
    "E10_full_record_additive_decomposition.csv",
    "E10_all_subsets_summary.csv",
    "E10_bootstrap_distributions.csv",
    "E10_model_sensitivity_comparison.csv",
]
E11_CSVS = [
    "E11_br_station_inventory.csv",
    "E11_loso_fixed_grid.csv",
    "E11_loso_dense_shift.csv",
    "E11_loso_overlapping_pairs.csv",
    "E11_loso_per_seed.csv",
    "E11_individual_station_performance.csv",
    "E11_station_influence_ranking.csv",
    "E11_ittb_diagnostic.csv",
    "E11_robustness_summary.csv",
]

E9_PDFS = [
    "Fig_E9a_ternary_phase_diagrams.pdf",
    "Fig_E9b_trailing_weight_transition_curves.pdf",
    "Fig_E9c_predefined_scenarios_comparison.pdf",
]
E10_PDFS = [
    "Fig_E10a_matched_interior_vs_edge.pdf",
    "Fig_E10b_interior_position_standardization.pdf",
    "Fig_E10c_additive_decomposition_waterfall.pdf",
]
E11_PDFS = [
    "Fig_E11a_loso_stability_summary.pdf",
    "Fig_E11b_individual_station_heterogeneity.pdf",
    "Fig_E11c_station_influence_and_transition.pdf",
    "Fig_E11d_ittb_diagnostic.pdf",
]

REPORTS = [
    E9_DIR / "E9_evaluation_weight_report.md",
    E10_DIR / "E10_matched_evaluation_report.md",
    E11_DIR / "E11_station_robustness_report.md",
]
SLURM_RECEIPTS = [
    E9_DIR / "slurm_receipt.txt",
    E10_DIR / "slurm_receipt.txt",
    E11_DIR / "slurm_receipt.txt",
]


# =============================================================================
# Independent Mathematical Helpers (Zero Dependency on core library)
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def indep_event_equal_weights(df: pd.DataFrame) -> np.ndarray:
    """w_i = 1 / (E * R_e * W_er)."""
    n_ev = df["event_id"].nunique()
    r_per_ev = df.groupby("event_id", sort=False)["record_id"].transform("nunique").to_numpy(np.float64)
    w_per_rec = df.groupby("record_id", sort=False)["window_id"].transform("size").to_numpy(np.float64)
    return 1.0 / (float(n_ev) * r_per_ev * w_per_rec)


def indep_pair_weights(df: pd.DataFrame) -> np.ndarray:
    """w_p = 1 / (E_pair * P_e)."""
    n_ev = df["event_id"].nunique()
    p_per_ev = df.groupby("event_id", sort=False)["event_id"].transform("size").to_numpy(np.float64)
    return 1.0 / (float(n_ev) * p_per_ev)


def indep_segments(df: pd.DataFrame, panel: str) -> np.ndarray:
    """0=leading [0.07,3), 1=interior [3,27), 2=trailing [27,29.93]."""
    if panel == "BR_dense":
        axis_ns = np.rint(df["target_offset_s"].to_numpy(np.float64) * SECOND).astype(np.int64)
    else:
        axis_ns = df["p_rel_ns"].to_numpy(np.int64)
    return np.where(axis_ns < SEG_BOUNDS_NS[0], 0, np.where(axis_ns < SEG_BOUNDS_NS[1], 1, 2)).astype(np.int8)


def indep_weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Exact sorted cumulative-weight quantile matching EXP-114/115 (with Fraction tie check)."""
    vals = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    pos = w > 0.0
    vals = vals[pos]
    w = w[pos]
    w = w / w.sum()
    order = np.argsort(vals, kind="mergesort")
    vals_s = vals[order]
    w_s = w[order]
    cum = np.cumsum(w_s)
    idx = int(np.searchsorted(cum, q, side="left"))
    if idx >= len(vals_s):
        idx = len(vals_s) - 1
    if abs(cum[idx] - q) < 1e-10 and idx + 1 < len(vals_s):
        qf = Fraction(str(q))
        acc = Fraction(0)
        tot = sum(Fraction(float(x)) for x in w_s)
        for j, x in enumerate(w_s):
            acc += Fraction(float(x))
            if acc >= qf * tot:
                idx = j
                break
    return float(vals_s[idx])


def indep_load_errors(df: pd.DataFrame, panel: str, model: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (err_A_ns, err_B_ns) shape (N, 3) int64 directly from raw parquets."""
    p_rel = df["p_rel_ns"].to_numpy(np.int64)
    n = len(df)
    err_A = np.empty((n, 3), dtype=np.int64)
    err_B = np.empty((n, 3), dtype=np.int64)
    if model in ("PhaseNet_static", "PhaseNet_dynamic"):
        pn_key = f"PhaseNet_{panel}" if model == "PhaseNet_static" else f"PhaseNet_dynamic_{panel}"
        pn = pd.read_parquet(RAW_PATHS[pn_key]).reset_index(drop=True)
        if not np.array_equal(pn["window_id"].to_numpy(), df["window_id"].to_numpy()):
            pn = pn.set_index("window_id").loc[df["window_id"]].reset_index()
        assert np.array_equal(pn["window_id"].to_numpy(), df["window_id"].to_numpy())
        assert np.array_equal(pn["p_rel_ns"].to_numpy(np.int64), p_rel)
        for k, s in enumerate(SEEDS):
            if f"A_{s}_pick_sample" in pn.columns:
                pa = pn[f"A_{s}_pick_sample"].to_numpy(np.int64)
                pb = pn[f"B_{s}_pick_sample"].to_numpy(np.int64)
                ref_a = pn[f"A_{s}_abs_error_s"].to_numpy(np.float64) if f"A_{s}_abs_error_s" in pn.columns else None
                ref_b = pn[f"B_{s}_abs_error_s"].to_numpy(np.float64) if f"B_{s}_abs_error_s" in pn.columns else None
            else:
                pa = pn[f"A_{s}_pred_sample_7_2993"].to_numpy(np.int64)
                pb = pn[f"B_{s}_pred_sample_7_2993"].to_numpy(np.int64)
                ref_a = pn[f"A_{s}_abs_err_7_2993_s"].to_numpy(np.float64) if f"A_{s}_abs_err_7_2993_s" in pn.columns else None
                ref_b = pn[f"B_{s}_abs_err_7_2993_s"].to_numpy(np.float64) if f"B_{s}_abs_err_7_2993_s" in pn.columns else None
            ea = np.abs(pa * 10_000_000 - p_rel)
            eb = np.abs(pb * 10_000_000 - p_rel)
            if ref_a is not None:
                assert float(np.abs(ea / SECOND - ref_a).max()) < 1e-12
            if ref_b is not None:
                assert float(np.abs(eb / SECOND - ref_b).max()) < 1e-12
            err_A[:, k] = ea
            err_B[:, k] = eb
    else:
        m = re.fullmatch(r"([A-Z]+)(\d+)", model)
        assert m is not None, f"Unexpected model name: {model}"
        var, bud = m.group(1), int(m.group(2))
        for k, s in enumerate(SEEDS):
            pa = df[f"A_{var}_b{bud}_s{s}"].to_numpy(np.int64)
            pb = df[f"B_{var}_b{bud}_s{s}"].to_numpy(np.int64)
            err_A[:, k] = np.abs(pa * 10_000_000 - p_rel)
            err_B[:, k] = np.abs(pb * 10_000_000 - p_rel)
    return err_A, err_B


def indep_metrics(err_A_ns: np.ndarray, err_B_ns: np.ndarray, w: np.ndarray) -> dict[str, float]:
    ea_s = err_A_ns.astype(np.float64) / SECOND
    eb_s = err_B_ns.astype(np.float64) / SECOND
    mae_a = float((w @ ea_s).mean())
    mae_b = float((w @ eb_s).mean())
    w3 = np.repeat(w / 3.0, 3)
    med_a = indep_weighted_quantile(ea_s.ravel(), w3, 0.50)
    med_b = indep_weighted_quantile(eb_s.ravel(), w3, 0.50)
    q95_a = indep_weighted_quantile(ea_s.ravel(), w3, 0.95)
    q95_b = indep_weighted_quantile(eb_s.ravel(), w3, 0.95)
    hit500_a = float((w @ (err_A_ns <= SECOND // 2).astype(np.float64)).mean())
    hit500_b = float((w @ (err_B_ns <= SECOND // 2).astype(np.float64)).mean())
    g1_a = float((w @ (err_A_ns > SECOND).astype(np.float64)).mean())
    g1_b = float((w @ (err_B_ns > SECOND).astype(np.float64)).mean())
    g2_a = float((w @ (err_A_ns > 2 * SECOND).astype(np.float64)).mean())
    g2_b = float((w @ (err_B_ns > 2 * SECOND).astype(np.float64)).mean())
    return {
        "MAE_A_s": mae_a, "MAE_B_s": mae_b, "Delta_MAE_s": mae_b - mae_a,
        "MedAE_A_s": med_a, "MedAE_B_s": med_b, "Delta_MedAE_s": med_b - med_a,
        "Q95_A_s": q95_a, "Q95_B_s": q95_b, "Delta_Q95_s": q95_b - q95_a,
        "hit_500ms_A": hit500_a, "hit_500ms_B": hit500_b, "Delta_hit_500ms": hit500_b - hit500_a,
        "gross_gt1_A": g1_a, "gross_gt1_B": g1_b, "Delta_gross_gt1": g1_b - g1_a,
        "gross_gt2_A": g2_a, "gross_gt2_B": g2_b, "Delta_gross_gt2": g2_b - g2_a,
    }


def indep_reweight_by_groups(w: np.ndarray, groups: np.ndarray, target_q: dict[int, float]) -> np.ndarray:
    w_new = np.zeros_like(w, dtype=np.float64)
    for g, qv in target_q.items():
        if qv > 0.0:
            mask = groups == g
            Wg = float(w[mask].sum())
            assert Wg > 0.0, f"Empty support for group {g}"
            w_new[mask] = w[mask] * (qv / Wg)
    return w_new


def indep_p_star(mu_L: float, mu_I: float, mu_T: float, W_L: float, W_I: float, W_T: float) -> float:
    r_L = W_L / (W_L + W_I)
    r_I = W_I / (W_L + W_I)
    mu_nt = r_L * mu_L + r_I * mu_I
    denom = mu_nt - mu_T
    if abs(denom) <= 1e-12 or mu_nt * mu_T > 1e-12:
        return float("nan")
    raw_p = mu_nt / denom
    if -1e-12 <= raw_p <= 1.0 + 1e-12:
        return float(np.clip(raw_p, 0.0, 1.0))
    return float("nan")


# Cache raw parquets to avoid redundant disk reads
_PARQUET_CACHE: dict[str, pd.DataFrame] = {}


def get_raw_df(key: str) -> pd.DataFrame:
    if key not in _PARQUET_CACHE:
        _PARQUET_CACHE[key] = pd.read_parquet(RAW_PATHS[key]).reset_index(drop=True)
    return _PARQUET_CACHE[key]


# =============================================================================
# Check 01: Segment weight & contribution additive identities
# =============================================================================

def check_01_segment_weight_sum() -> dict[str, Any]:
    df = pd.read_csv(E9_DIR / "E9_segment_weights_and_contributions.csv")
    max_w_diff = 0.0
    max_k_diff = 0.0
    max_mu_diff = 0.0
    max_mae_mu_diff = 0.0
    n_pairs = 0
    bad_rows: list[str] = []

    for (ds, mdl), grp in df.groupby(["dataset", "model"], sort=False):
        n_pairs += 1
        segs = set(grp["segment"].tolist())
        if segs != {"leading", "interior", "trailing"}:
            bad_rows.append(f"{ds}/{mdl}: missing segments {segs}")
            continue
        w_sum = float(grp["W_g"].sum())
        k_sum = float(grp["K_g_s"].sum())
        deltas = grp["total_Delta_s"].to_numpy(np.float64)
        if np.ptp(deltas) > 1e-12:
            bad_rows.append(f"{ds}/{mdl}: inconsistent total_Delta_s across segments")
        delta = float(deltas[0])
        w_err = abs(w_sum - 1.0)
        k_err = abs(k_sum - delta)
        max_w_diff = max(max_w_diff, w_err)
        max_k_diff = max(max_k_diff, k_err)
        if w_err >= 1e-12:
            bad_rows.append(f"{ds}/{mdl}: |sum(W_g)-1|={w_err:.3e}")
        if k_err >= 1e-12:
            bad_rows.append(f"{ds}/{mdl}: |sum(K_g)-Delta|={k_err:.3e}")

        for _, r in grp.iterrows():
            wg = float(r["W_g"])
            if wg > 0.0:
                mu_calc = float(r["K_g_s"]) / wg
                mu_err = abs(float(r["mu_g_s"]) - mu_calc)
                mae_err = abs((float(r["mae_B_g_s"]) - float(r["mae_A_g_s"])) - float(r["mu_g_s"]))
                max_mu_diff = max(max_mu_diff, mu_err)
                max_mae_mu_diff = max(max_mae_mu_diff, mae_err)
                if mu_err >= 1e-12 or mae_err >= 1e-12:
                    bad_rows.append(f"{ds}/{mdl}/{r['segment']}: mu_err={mu_err:.3e}, mae_err={mae_err:.3e}")
            else:
                if not pd.isna(r["mu_g_s"]):
                    bad_rows.append(f"{ds}/{mdl}/{r['segment']}: W_g==0 but mu_g_s is not NaN")

    pn_dyn_panels = sorted(df.loc[df["model"] == "PhaseNet_dynamic", "dataset"].unique().tolist())
    pn_stat_panels = sorted(df.loc[df["model"] == "PhaseNet_static", "dataset"].unique().tolist())
    expected_6 = ["BR", "BR_dense", "CEED", "CRLBD_A", "CRLBD_B", "PNSN"]
    expected_5 = ["BR", "CEED", "CRLBD_A", "CRLBD_B", "PNSN"]
    if pn_dyn_panels != expected_6:
        bad_rows.append(f"PhaseNet_dynamic panels mismatch: got {pn_dyn_panels}, expected {expected_6}")
    if pn_stat_panels != expected_5:
        bad_rows.append(f"PhaseNet_static panels mismatch: got {pn_stat_panels}, expected {expected_5}")

    passed = (len(bad_rows) == 0) and (n_pairs == 47) and max_w_diff < 1e-12 and max_k_diff < 1e-12 and max_mu_diff < 1e-12
    return {
        "pass": bool(passed),
        "n_dataset_model_pairs": n_pairs,
        "n_rows": int(len(df)),
        "phasenet_dynamic_panels": pn_dyn_panels,
        "phasenet_static_panels": pn_stat_panels,
        "max_abs_diff_W_sum": max_w_diff,
        "max_abs_diff_K_sum": max_k_diff,
        "max_abs_diff_mu_g": max_mu_diff,
        "max_abs_diff_maeB_minus_maeA_vs_mu": max_mae_mu_diff,
        "errors": bad_rows,
    }


# =============================================================================
# Check 02: BR Figure 4b exact reproduction + 36 panel x TCN paired.csv xcheck
# =============================================================================

def check_02_br_fig4b_exact_reproduction() -> dict[str, Any]:
    seg_df = pd.read_csv(E9_DIR / "E9_segment_weights_and_contributions.csv")
    scen_df = pd.read_csv(E9_DIR / "E9_predefined_weighting_scenarios.csv")
    ext_df = pd.read_csv(E9_DIR / "E9_extended_metrics_reweighted.csv")
    paired = pd.read_csv(RAW_PATHS["paired_ref"])
    e7_sum = pd.read_csv(RAW_PATHS["E7_summary"])

    # (a) BR CZ40 vs manuscript Figure 4b
    br_cz = seg_df[(seg_df["dataset"] == "BR") & (seg_df["model"] == "CZ40")].set_index("segment")
    fig4b_targets = {
        "W_L": (float(br_cz.loc["leading", "W_g"]), 0.1005999),
        "K_L": (float(br_cz.loc["leading", "K_g_s"]), 0.430373),
        "W_I": (float(br_cz.loc["interior", "W_g"]), 0.8015795),
        "K_I": (float(br_cz.loc["interior", "K_g_s"]), 1.693727),
        "W_T": (float(br_cz.loc["trailing", "W_g"]), 0.0978206),
        "K_T": (float(br_cz.loc["trailing", "K_g_s"]), -0.355825),
        "Delta": (float(br_cz.loc["interior", "total_Delta_s"]), 1.768276),
    }
    fig4b_diffs = {k: abs(v[0] - v[1]) for k, v in fig4b_targets.items()}
    max_fig4b_diff = max(fig4b_diffs.values())

    # Independent raw parquet check of BR CZ40
    br_raw = get_raw_df("BR")
    w_br = indep_event_equal_weights(br_raw)
    seg_br = indep_segments(br_raw, "BR")
    ea_br, eb_br = indep_load_errors(br_raw, "BR", "CZ40")
    d_br = (eb_br - ea_br).mean(axis=1) / SECOND
    raw_br_diffs = {}
    for code, sname in enumerate(("leading", "interior", "trailing")):
        m = seg_br == code
        raw_br_diffs[f"W_{sname}"] = abs(float(w_br[m].sum()) - float(br_cz.loc[sname, "W_g"]))
        raw_br_diffs[f"K_{sname}"] = abs(float(w_br[m] @ d_br[m]) - float(br_cz.loc[sname, "K_g_s"]))
    raw_br_diffs["Delta"] = abs(float(w_br @ d_br) - float(br_cz.loc["interior", "total_Delta_s"]))
    max_raw_br_diff = max(raw_br_diffs.values())

    # (b) Cross-check ALL 36 panel x TCN model combinations against frozen EXP-115 paired.csv
    p_pooled = paired[paired["seed"] == "pooled"]
    s1_scen = scen_df[scen_df["scenario"] == "S1_Original_protocol"].set_index(["dataset", "model"])
    s1_ext = ext_df[ext_df["scenario"] == "S1_Original_protocol"].set_index(["dataset", "model"])
    seg_idx = seg_df.set_index(["dataset", "model", "segment"])

    max_mae_diff = 0.0
    max_ci_diff = 0.0
    max_quant_diff = 0.0
    max_rate_diff = 0.0
    max_seg_W_diff = 0.0
    max_seg_K_diff = 0.0
    max_seg_cond_diff = 0.0
    n_all_checked = 0
    n_seg_checked = 0
    errors: list[str] = []

    for _, row in p_pooled.iterrows():
        panel = str(row["panel"])
        model = f"{row['variant']}{int(row['epoch_budget'])}"
        pos = str(row["position_s"])
        if pos == "all":
            n_all_checked += 1
            sc = s1_scen.loc[(panel, model)]
            ex = s1_ext.loc[(panel, model)]
            for c_ref, c_e9 in [("A_MAE_s", "MAE_A_s"), ("B_MAE_s", "MAE_B_s"), ("B_minus_A_MAE_s", "Delta_MAE_s")]:
                diff = abs(float(row[c_ref]) - float(sc[c_e9]))
                max_mae_diff = max(max_mae_diff, diff)
                if diff >= 1e-12:
                    errors.append(f"paired all {panel}/{model}/{c_ref}: diff={diff:.3e}")
            for c_ref, c_e9 in [("ci_low_s", "ci_low"), ("ci_high_s", "ci_high")]:
                diff = abs(float(row[c_ref]) - float(sc[c_e9]))
                max_ci_diff = max(max_ci_diff, diff)
                if diff >= 1e-12:
                    errors.append(f"paired ci {panel}/{model}/{c_ref}: diff={diff:.3e}")
            for c_ref, c_e9 in [
                ("A_MedAE_s", "MedAE_A_s"), ("B_MedAE_s", "MedAE_B_s"), ("B_minus_A_MedAE_s", "Delta_MedAE_s"),
                ("A_Q95_s", "Q95_A_s"), ("B_Q95_s", "Q95_B_s"), ("B_minus_A_Q95_s", "Delta_Q95_s"),
            ]:
                diff = abs(float(row[c_ref]) - float(ex[c_e9]))
                max_quant_diff = max(max_quant_diff, diff)
                if diff >= 1e-12:
                    errors.append(f"paired quant {panel}/{model}/{c_ref}: diff={diff:.3e}")
            for c_ref, c_e9 in [
                ("A_hit_500ms", "hit_500ms_A"), ("B_hit_500ms", "hit_500ms_B"),
                ("A_gross_gt1", "gross_gt1_A"), ("B_gross_gt1", "gross_gt1_B"),
                ("A_gross_gt2", "gross_gt2_A"), ("B_gross_gt2", "gross_gt2_B"),
            ]:
                diff = abs(float(row[c_ref]) - float(ex[c_e9]))
                max_rate_diff = max(max_rate_diff, diff)
                if diff >= 1e-12:
                    errors.append(f"paired rate {panel}/{model}/{c_ref}: diff={diff:.3e}")
        elif pos in ("leading", "interior", "trailing"):
            if str(row["status"]) != "observed":
                continue
            n_seg_checked += 1
            sg = seg_idx.loc[(panel, model, pos)]
            dW = abs(float(row["weight_share"]) - float(sg["W_g"]))
            dK = abs(float(row["K_s"]) - float(sg["K_g_s"]))
            dC = abs(float(row["B_minus_A_MAE_s"]) - float(sg["cond_Delta_s"]))
            max_seg_W_diff = max(max_seg_W_diff, dW)
            max_seg_K_diff = max(max_seg_K_diff, dK)
            max_seg_cond_diff = max(max_seg_cond_diff, dC)
            if max(dW, dK, dC) >= 1e-12:
                errors.append(f"paired seg {panel}/{model}/{pos}: dW={dW:.3e}, dK={dK:.3e}, dC={dC:.3e}")

    # (c) Bonus cross-check of E9 PhaseNet_static CEED & PNSN against read-only E7 summary
    e7_diffs: dict[str, float] = {}
    if RAW_PATHS["E7_summary"].exists():
        for ds in ("CEED", "PNSN"):
            sub = e7_sum[
                (e7_sum["panel"] == ds)
                & (e7_sum["scope"] == "all")
                & (e7_sum["decoder"] == "restricted")
            ]
            if len(sub) == 1:
                r = sub.iloc[0]
                sc = s1_scen.loc[(ds, "PhaseNet_static")]
                d_all = max(
                    abs(float(r["A_MAE_s"]) - float(sc["MAE_A_s"])),
                    abs(float(r["B_MAE_s"]) - float(sc["MAE_B_s"])),
                    abs(float(r["delta_MAE_s"]) - float(sc["Delta_MAE_s"])),
                )
                for sname in ("leading", "interior", "trailing"):
                    sg = seg_idx.loc[(ds, "PhaseNet_static", sname)]
                    d_all = max(d_all, abs(float(r[f"delta_K_{sname}_s"]) - float(sg["K_g_s"])))
                e7_diffs[ds] = d_all
                if d_all >= 1e-12:
                    errors.append(f"E7 PhaseNet_static {ds} diff={d_all:.3e}")

    # (d) Exact PhaseNet_dynamic cross-check against read-only E5_per_seed_results.csv (< 1e-12 s) across ALL 6 panels
    e5_df = pd.read_csv(RAW_PATHS["E5_per_seed"])
    e5_dyn = e5_df[
        (e5_df["selection"] == "restricted_A")
        & (e5_df["decoder"] == "restricted")
        & (e5_df["regime"] == "Dynamic")
    ]
    e5_verif = json.loads(RAW_PATHS["E5_verification"].read_text(encoding="utf-8"))

    all_6_panels = ("CRLBD_A", "CRLBD_B", "CEED", "PNSN", "BR", "BR_dense")
    n_e5_per_seed_checked = 0
    n_e5_seg_cells_checked = 0
    max_e5_raw_per_seed_mae_diff = 0.0
    max_e5_e9_pooled_mae_diff = 0.0
    max_e5_e9_seg_W_diff = 0.0
    max_e5_e9_seg_K_diff = 0.0
    max_e5_e9_seg_cond_diff = 0.0
    e5_panel_max_diffs: dict[str, dict[str, float]] = {}

    for ds in all_6_panels:
        sub_e5 = e5_dyn[e5_dyn["panel"] == ds]
        df_raw = get_raw_df(ds)
        w_raw = indep_event_equal_weights(df_raw)
        ea_raw, eb_raw = indep_load_errors(df_raw, ds, "PhaseNet_dynamic")
        ea_s_mat = ea_raw.astype(np.float64) / SECOND
        eb_s_mat = eb_raw.astype(np.float64) / SECOND

        p_raw_max = 0.0
        for s_idx, seed in enumerate(SEEDS):
            for arm, mat in [("A", ea_s_mat), ("B", eb_s_mat)]:
                row_e5 = sub_e5[(sub_e5["region"] == "all") & (sub_e5["arm"] == arm) & (sub_e5["seed"] == seed)]
                if len(row_e5) != 1:
                    errors.append(f"E5 missing/duplicate row for {ds}/all/{arm}/{seed}: n={len(row_e5)}")
                    continue
                n_e5_per_seed_checked += 1
                calc_mae = float(w_raw @ mat[:, s_idx])
                ref_mae = float(row_e5.iloc[0]["MAE_s"])
                d = abs(calc_mae - ref_mae)
                p_raw_max = max(p_raw_max, d)
                max_e5_raw_per_seed_mae_diff = max(max_e5_raw_per_seed_mae_diff, d)
                if d >= 1e-12:
                    errors.append(f"E5 raw per-seed {ds}/{arm}/{seed}: diff={d:.3e}")

        # Pooled S1 vs E5 3-seed mean
        e5_all_a = float(sub_e5[(sub_e5["region"] == "all") & (sub_e5["arm"] == "A")]["MAE_s"].mean())
        e5_all_b = float(sub_e5[(sub_e5["region"] == "all") & (sub_e5["arm"] == "B")]["MAE_s"].mean())
        sc = s1_scen.loc[(ds, "PhaseNet_dynamic")]
        d_pool = max(
            abs(e5_all_a - float(sc["MAE_A_s"])),
            abs(e5_all_b - float(sc["MAE_B_s"])),
            abs((e5_all_b - e5_all_a) - float(sc["Delta_MAE_s"])),
        )
        max_e5_e9_pooled_mae_diff = max(max_e5_e9_pooled_mae_diff, d_pool)
        if d_pool >= 1e-12:
            errors.append(f"E5 pooled S1 {ds} vs E9 diff={d_pool:.3e}")

        # Segment W_g, K_g_s, cond_Delta_s vs E5 per-region rows
        p_seg_max = 0.0
        regions = ("interior",) if ds == "CRLBD_A" else ("leading", "interior", "trailing")
        for reg in regions:
            sub_a = sub_e5[(sub_e5["region"] == reg) & (sub_e5["arm"] == "A")]
            sub_b = sub_e5[(sub_e5["region"] == reg) & (sub_e5["arm"] == "B")]
            if len(sub_a) != 3 or len(sub_b) != 3:
                errors.append(f"E5 segment rows incomplete for {ds}/{reg}: A={len(sub_a)}, B={len(sub_b)}")
                continue
            n_e5_seg_cells_checked += 1
            sg = seg_idx.loc[(ds, "PhaseNet_dynamic", reg)]
            e5_W = float(sub_a["weight_share"].mean())
            e5_K = float(sub_b["global_contribution_s"].mean() - sub_a["global_contribution_s"].mean())
            e5_cond = float(sub_b["MAE_s"].mean() - sub_a["MAE_s"].mean())
            dW = abs(e5_W - float(sg["W_g"]))
            dK = abs(e5_K - float(sg["K_g_s"]))
            dC = abs(e5_cond - float(sg["cond_Delta_s"]))
            max_e5_e9_seg_W_diff = max(max_e5_e9_seg_W_diff, dW)
            max_e5_e9_seg_K_diff = max(max_e5_e9_seg_K_diff, dK)
            max_e5_e9_seg_cond_diff = max(max_e5_e9_seg_cond_diff, dC)
            p_seg_max = max(p_seg_max, dW, dK, dC)
            if max(dW, dK, dC) >= 1e-12:
                errors.append(f"E5 seg {ds}/{reg}: dW={dW:.3e}, dK={dK:.3e}, dC={dC:.3e}")

        e5_panel_max_diffs[ds] = {
            "raw_per_seed_mae_max_diff": p_raw_max,
            "e9_s1_pooled_mae_max_diff": d_pool,
            "e9_segment_W_K_cond_max_diff": p_seg_max,
        }

    passed = (
        len(errors) == 0
        and n_all_checked == 36
        and n_seg_checked == 96
        and n_e5_per_seed_checked == 36
        and n_e5_seg_cells_checked == 16
        and max_fig4b_diff < 1e-6
        and max_raw_br_diff < 1e-12
        and max(
            max_mae_diff, max_ci_diff, max_quant_diff, max_rate_diff,
            max_seg_W_diff, max_seg_K_diff, max_seg_cond_diff,
            max_e5_raw_per_seed_mae_diff, max_e5_e9_pooled_mae_diff,
            max_e5_e9_seg_W_diff, max_e5_e9_seg_K_diff, max_e5_e9_seg_cond_diff,
        ) < 1e-12
    )
    return {
        "pass": bool(passed),
        "br_cz40_fig4b_values": {k: {"observed": v[0], "target": v[1], "abs_diff": abs(v[0] - v[1])} for k, v in fig4b_targets.items()},
        "max_fig4b_diff": max_fig4b_diff,
        "max_raw_br_cz40_diff": max_raw_br_diff,
        "paired_csv_all_rows_checked": n_all_checked,
        "paired_csv_segment_rows_checked": n_seg_checked,
        "max_paired_mae_diff": max_mae_diff,
        "max_paired_ci_diff": max_ci_diff,
        "max_paired_quantile_diff": max_quant_diff,
        "max_paired_rate_diff": max_rate_diff,
        "max_paired_seg_W_diff": max_seg_W_diff,
        "max_paired_seg_K_diff": max_seg_K_diff,
        "max_paired_seg_cond_Delta_diff": max_seg_cond_diff,
        "e7_phasenet_s1_delta_diffs": e7_diffs,
        "e5_phasenet_dynamic_per_seed_mae_checked": n_e5_per_seed_checked,
        "e5_phasenet_dynamic_seg_cells_checked": n_e5_seg_cells_checked,
        "max_e5_raw_per_seed_mae_diff": max_e5_raw_per_seed_mae_diff,
        "max_e5_e9_pooled_mae_diff": max_e5_e9_pooled_mae_diff,
        "max_e5_e9_seg_W_diff": max_e5_e9_seg_W_diff,
        "max_e5_e9_seg_K_diff": max_e5_e9_seg_K_diff,
        "max_e5_e9_seg_cond_diff": max_e5_e9_seg_cond_diff,
        "e5_panel_max_diffs": e5_panel_max_diffs,
        "e5_verification_status": e5_verif.get("status"),
        "e5_training_epoch1_bitwise": e5_verif.get("training_epoch1_bitwise"),
        "errors": errors,
    }


# =============================================================================
# Check 03: Zero extrapolation on CRLBD_A
# =============================================================================

def check_03_zero_extrapolation_crlbd_a() -> dict[str, Any]:
    seg = pd.read_csv(E9_DIR / "E9_segment_weights_and_contributions.csv")
    tern = pd.read_csv(E9_DIR / "E9_ternary_grid_results.csv", usecols=["dataset"])
    c1d = pd.read_csv(E9_DIR / "E9_1d_trailing_weight_curve.csv", usecols=["dataset"])
    trans = pd.read_csv(E9_DIR / "E9_ranking_transition_boundaries.csv", usecols=["dataset"])
    boot = pd.read_csv(E9_DIR / "E9_bootstrap_transition_intervals.csv", usecols=["dataset"])
    scen = pd.read_csv(E9_DIR / "E9_predefined_weighting_scenarios.csv")
    ext = pd.read_csv(E9_DIR / "E9_extended_metrics_reweighted.csv")

    errors: list[str] = []
    # 1. Segment weights on CRLBD_A
    ca_seg = seg[seg["dataset"] == "CRLBD_A"]
    models_ca = sorted(ca_seg["model"].unique().tolist())
    if len(models_ca) != 8 or "PhaseNet_dynamic" not in models_ca:
        errors.append(f"Expected 8 CRLBD_A models (incl. PhaseNet_dynamic), got {len(models_ca)}: {models_ca}")
    for mdl, g in ca_seg.groupby("model"):
        g = g.set_index("segment")
        if float(g.loc["leading", "W_g"]) != 0.0 or float(g.loc["trailing", "W_g"]) != 0.0 or abs(float(g.loc["interior", "W_g"]) - 1.0) > 1e-15:
            errors.append(f"CRLBD_A/{mdl} unexpected segment weights")
        if int(g.loc["leading", "windows"]) != 0 or int(g.loc["trailing", "windows"]) != 0 or int(g.loc["interior", "windows"]) != 7979:
            errors.append(f"CRLBD_A/{mdl} unexpected window counts")

    # 2. Absent from ternary, 1D curve, transition boundaries, bootstrap transition intervals
    absent_counts = {
        "E9_ternary_grid_results.csv": int((tern["dataset"] == "CRLBD_A").sum()),
        "E9_1d_trailing_weight_curve.csv": int((c1d["dataset"] == "CRLBD_A").sum()),
        "E9_ranking_transition_boundaries.csv": int((trans["dataset"] == "CRLBD_A").sum()),
        "E9_bootstrap_transition_intervals.csv": int((boot["dataset"] == "CRLBD_A").sum()),
    }
    for fname, cnt in absent_counts.items():
        if cnt != 0:
            errors.append(f"CRLBD_A present in {fname}: {cnt} rows")

    # 3. Predefined scenarios: S1 == S2 supported, S3-S6 not_applicable_no_edge_support
    ca_scen = scen[scen["dataset"] == "CRLBD_A"]
    edge_scens = {
        "S3_Equal_segment",
        "S4_Uniform_in_time_real_support",
        "S4b_Uniform_in_time_fine_bins_sensitivity",
        "S5a_Trailing_25pct",
        "S5b_Trailing_50pct",
        "S5c_Trailing_75pct",
        "S6_Trailing_only",
    }
    max_s1_s2_diff = 0.0
    for mdl, g in ca_scen.groupby("model"):
        g = g.set_index("scenario")
        for s in ("S1_Original_protocol", "S2_Interior_only"):
            if g.loc[s, "status"] != "supported":
                errors.append(f"CRLBD_A/{mdl}/{s} status={g.loc[s, 'status']}")
        for col in ("MAE_A_s", "MAE_B_s", "Delta_MAE_s", "ci_low", "ci_high"):
            d = abs(float(g.loc["S1_Original_protocol", col]) - float(g.loc["S2_Interior_only", col]))
            max_s1_s2_diff = max(max_s1_s2_diff, d)
            if d >= 1e-12:
                errors.append(f"CRLBD_A/{mdl} S1 vs S2 {col} diff={d:.3e}")
        for s in edge_scens:
            if g.loc[s, "status"] != "not_applicable_no_edge_support":
                errors.append(f"CRLBD_A/{mdl}/{s} status={g.loc[s, 'status']}")
            if not pd.isna(g.loc[s, "Delta_MAE_s"]):
                errors.append(f"CRLBD_A/{mdl}/{s} Delta_MAE_s is not NaN")

    # 4. Extended metrics: only S1 & S2 for CRLBD_A
    ca_ext = ext[ext["dataset"] == "CRLBD_A"]
    ext_scens = set(ca_ext["scenario"].unique().tolist())
    if ext_scens != {"S1_Original_protocol", "S2_Interior_only"}:
        errors.append(f"CRLBD_A extended metrics scenarios={ext_scens}")

    passed = len(errors) == 0 and max_s1_s2_diff < 1e-12
    return {
        "pass": bool(passed),
        "crlbd_a_models": models_ca,
        "absent_row_counts": absent_counts,
        "max_S1_vs_S2_diff": max_s1_s2_diff,
        "n_not_applicable_edge_rows": int((ca_scen["status"] == "not_applicable_no_edge_support").sum()),
        "errors": errors,
    }


# =============================================================================
# Check 04: E9 analytical p*, S5a/b/c vs 1D curve, ternary grid formula
# =============================================================================

def check_04_e9_analytical_vs_grid_consistency() -> dict[str, Any]:
    trans = pd.read_csv(E9_DIR / "E9_ranking_transition_boundaries.csv")
    scen = pd.read_csv(E9_DIR / "E9_predefined_weighting_scenarios.csv")
    c1d = pd.read_csv(E9_DIR / "E9_1d_trailing_weight_curve.csv")
    tern = pd.read_csv(E9_DIR / "E9_ternary_grid_results.csv")
    seg = pd.read_csv(E9_DIR / "E9_segment_weights_and_contributions.csv")

    errors: list[str] = []

    # (a) Analytical p* zero-crossing residual
    valid_trans = trans[trans["has_valid_transition_1d"] == True]  # noqa: E712
    max_pstar_res = 0.0
    max_mu_nt_err = 0.0
    max_margin_err = 0.0
    for _, r in valid_trans.iterrows():
        ps = float(r["p_star"])
        if not (0.0 <= ps <= 1.0):
            errors.append(f"p* out of [0,1]: {r['dataset']}/{r['model']}/{r['scope']} = {ps}")
        mu_nt_calc = float(r["r_L"]) * float(r["mu_L_s"]) + float(r["r_I"]) * float(r["mu_I_s"])
        max_mu_nt_err = max(max_mu_nt_err, abs(mu_nt_calc - float(r["mu_non_tail_s"])))
        res = abs((1.0 - ps) * float(r["mu_non_tail_s"]) + ps * float(r["mu_T_s"]))
        max_pstar_res = max(max_pstar_res, res)
        margin_err = abs(float(r["margin_p_star_minus_WT"]) - (ps - float(r["W_T"])))
        max_margin_err = max(max_margin_err, margin_err)
        if res >= 1e-10:
            errors.append(f"p* residual >= 1e-10: {r['dataset']}/{r['model']}/{r['scope']} res={res:.3e}")

    # (b) S5a/S5b/S5c vs 1D curve (fixed_empirical) at p=0.25, 0.50, 0.75
    c1d_fix = c1d[c1d["r_mode"] == "fixed_empirical"].copy()
    c1d_fix["p_key"] = np.rint(c1d_fix["p"].to_numpy(np.float64) * 1000).astype(int)
    c1d_idx = c1d_fix.set_index(["dataset", "model", "p_key"])
    scen_map = [("S5a_Trailing_25pct", 250), ("S5b_Trailing_50pct", 500), ("S5c_Trailing_75pct", 750)]
    max_s5_delta_diff = 0.0
    max_s5_ci_diff = 0.0
    n_s5_checked = 0
    for sc_name, p_key in scen_map:
        sub = scen[(scen["scenario"] == sc_name) & (scen["status"] == "supported")]
        for _, r in sub.iterrows():
            n_s5_checked += 1
            ref = c1d_idx.loc[(r["dataset"], r["model"], p_key)]
            for c_sc, c_1d in [
                ("Delta_MAE_s", "Delta_s"), ("MAE_A_s", "MAE_A_s"), ("MAE_B_s", "MAE_B_s"),
                ("q_L", "q_L"), ("q_I", "q_I"), ("q_T", "q_T"),
            ]:
                d = abs(float(r[c_sc]) - float(ref[c_1d]))
                max_s5_delta_diff = max(max_s5_delta_diff, d)
                if d >= 1e-12:
                    errors.append(f"S5 vs 1D {r['dataset']}/{r['model']}/{sc_name}/{c_sc}: diff={d:.3e}")
            for c_ci in ("ci_low", "ci_high"):
                d = abs(float(r[c_ci]) - float(ref[c_ci]))
                max_s5_ci_diff = max(max_s5_ci_diff, d)
                if d >= 1e-12:
                    errors.append(f"S5 vs 1D CI {r['dataset']}/{r['model']}/{sc_name}/{c_ci}: diff={d:.3e}")

    # (c) All 123,624 rows of ternary grid vs q_L*mu_L + q_I*mu_I + q_T*mu_T
    piv = seg.pivot(index=["dataset", "model"], columns="segment", values="mu_g_s").reset_index()
    m = tern.merge(piv, on=["dataset", "model"], how="left", validate="many_to_one")
    q_sum_err = float(np.abs(m["q_L"] + m["q_I"] + m["q_T"] - 1.0).max())
    delta_calc = m["q_L"] * m["leading"] + m["q_I"] * m["interior"] + m["q_T"] * m["trailing"]
    tern_delta_err = float(np.abs(m["Delta_s"] - delta_calc).max())
    if q_sum_err >= 1e-12:
        errors.append(f"Ternary q sum error={q_sum_err:.3e}")
    if tern_delta_err >= 1e-12:
        errors.append(f"Ternary Delta formula error={tern_delta_err:.3e}")

    # (d) Explicitly verify PhaseNet_dynamic coverage across all 5 full-segment panels (+ CRLBD_A in scen/summary)
    expected_full5 = ["BR", "BR_dense", "CEED", "CRLBD_B", "PNSN"]
    expected_all6 = ["BR", "BR_dense", "CEED", "CRLBD_A", "CRLBD_B", "PNSN"]
    boot_e9 = pd.read_csv(E9_DIR / "E9_bootstrap_transition_intervals.csv", usecols=["dataset", "model"])
    sum_e9 = pd.read_csv(E9_DIR / "E9_protocol_sensitivity_summary.csv", usecols=["dataset", "model"])
    pn_dyn_coverage = {
        "E9_ranking_transition_boundaries.csv": sorted(trans.loc[trans["model"] == "PhaseNet_dynamic", "dataset"].unique().tolist()),
        "E9_1d_trailing_weight_curve.csv": sorted(c1d.loc[c1d["model"] == "PhaseNet_dynamic", "dataset"].unique().tolist()),
        "E9_ternary_grid_results.csv": sorted(tern.loc[tern["model"] == "PhaseNet_dynamic", "dataset"].unique().tolist()),
        "E9_bootstrap_transition_intervals.csv": sorted(boot_e9.loc[boot_e9["model"] == "PhaseNet_dynamic", "dataset"].unique().tolist()),
        "E9_predefined_weighting_scenarios.csv": sorted(scen.loc[scen["model"] == "PhaseNet_dynamic", "dataset"].unique().tolist()),
        "E9_protocol_sensitivity_summary.csv": sorted(sum_e9.loc[sum_e9["model"] == "PhaseNet_dynamic", "dataset"].unique().tolist()),
    }
    for fname, panels_found in pn_dyn_coverage.items():
        exp = expected_all6 if fname in ("E9_predefined_weighting_scenarios.csv", "E9_protocol_sensitivity_summary.csv") else expected_full5
        if panels_found != exp:
            errors.append(f"PhaseNet_dynamic missing panels in {fname}: got {panels_found}, expected {exp}")

    passed = (
        len(errors) == 0
        and max_pstar_res < 1e-10
        and max(max_mu_nt_err, max_margin_err, max_s5_delta_diff, max_s5_ci_diff, q_sum_err, tern_delta_err) < 1e-12
    )
    return {
        "pass": bool(passed),
        "n_valid_pstar_rows": int(len(valid_trans)),
        "max_pstar_zero_residual": max_pstar_res,
        "max_mu_non_tail_diff": max_mu_nt_err,
        "max_margin_diff": max_margin_err,
        "n_s5_vs_1d_checked": n_s5_checked,
        "max_s5_vs_1d_point_diff": max_s5_delta_diff,
        "max_s5_vs_1d_ci_diff": max_s5_ci_diff,
        "n_ternary_rows_checked": int(len(tern)),
        "max_ternary_q_sum_diff": q_sum_err,
        "max_ternary_delta_formula_diff": tern_delta_err,
        "phasenet_dynamic_e9_panel_coverage": pn_dyn_coverage,
        "errors": errors,
    }


# =============================================================================
# Check 05: Independent raw-parquet recomputation of exact nonlinear MedAE & Q95
# =============================================================================

def _indep_fine_bins(df: pd.DataFrame, panel: str) -> tuple[np.ndarray, dict[int, float]]:
    if panel == "BR_dense":
        axis_s = df["target_offset_s"].to_numpy(np.float64)
        uniq = np.sort(np.unique(axis_s))
        widths: list[float] = []
        v2b: dict[float, int] = {}
        bi = 0
        for lo, hi in [(0.07, 3.0), (3.0, 27.0), (27.0, 29.93)]:
            pts = uniq[(uniq >= lo - 1e-9) & (uniq < hi - 1e-9)] if hi < 29.93 else uniq[(uniq >= lo - 1e-9) & (uniq <= hi + 1e-9)]
            mids = [lo] + [0.5 * (float(pts[k]) + float(pts[k + 1])) for k in range(len(pts) - 1)] + [hi]
            for k, pt in enumerate(pts):
                widths.append(mids[k + 1] - mids[k])
                v2b[float(pt)] = bi
                bi += 1
        labels = np.array([v2b[float(v)] for v in axis_s], dtype=np.int32)
        return labels, {k: widths[k] / TOTAL_SPAN_S for k in range(len(widths))}
    edges_ns = np.array([70_000_000] + [i * 2 * SECOND for i in range(1, 15)] + [29_930_000_000], dtype=np.int64)
    widths_s = np.diff(edges_ns).astype(np.float64) / SECOND
    labels = np.searchsorted(edges_ns[1:-1], df["p_rel_ns"].to_numpy(np.int64), side="right").astype(np.int32)
    return labels, {k: float(widths_s[k] / TOTAL_SPAN_S) for k in range(len(widths_s))}


def check_05_e9_nonlinear_medae_q95() -> dict[str, Any]:
    ext = pd.read_csv(E9_DIR / "E9_extended_metrics_reweighted.csv").set_index(["dataset", "model", "scenario"])
    sample_cases = [
        ("BR", "CZ40", [
            "S1_Original_protocol", "S2_Interior_only", "S3_Equal_segment",
            "S4_Uniform_in_time_real_support", "S4b_Uniform_in_time_fine_bins_sensitivity",
            "S5a_Trailing_25pct", "S5b_Trailing_50pct", "S5c_Trailing_75pct", "S6_Trailing_only",
        ]),
        ("BR", "PhaseNet_static", ["S1_Original_protocol", "S2_Interior_only", "S4_Uniform_in_time_real_support", "S6_Trailing_only"]),
        ("BR", "PhaseNet_dynamic", [
            "S1_Original_protocol", "S2_Interior_only", "S3_Equal_segment",
            "S4_Uniform_in_time_real_support", "S4b_Uniform_in_time_fine_bins_sensitivity",
            "S5b_Trailing_50pct", "S6_Trailing_only",
        ]),
        ("BR_dense", "CZ40", ["S1_Original_protocol", "S4_Uniform_in_time_real_support", "S4b_Uniform_in_time_fine_bins_sensitivity", "S6_Trailing_only"]),
        ("BR_dense", "PhaseNet_dynamic", [
            "S1_Original_protocol", "S2_Interior_only", "S4_Uniform_in_time_real_support",
            "S4b_Uniform_in_time_fine_bins_sensitivity", "S5b_Trailing_50pct", "S6_Trailing_only",
        ]),
        ("CRLBD_A", "PhaseNet_dynamic", ["S1_Original_protocol", "S2_Interior_only"]),
        ("CRLBD_B", "PhaseNet_static", ["S1_Original_protocol", "S2_Interior_only", "S4_Uniform_in_time_real_support", "S5b_Trailing_50pct"]),
        ("CRLBD_B", "PhaseNet_dynamic", ["S1_Original_protocol", "S2_Interior_only", "S4_Uniform_in_time_real_support", "S5b_Trailing_50pct", "S6_Trailing_only"]),
        ("CEED", "PhaseNet_static", ["S1_Original_protocol", "S2_Interior_only", "S4_Uniform_in_time_real_support", "S6_Trailing_only"]),
        ("CEED", "PhaseNet_dynamic", ["S1_Original_protocol", "S2_Interior_only", "S4_Uniform_in_time_real_support", "S6_Trailing_only"]),
        ("PNSN", "PhaseNet_static", ["S1_Original_protocol", "S4_Uniform_in_time_real_support"]),
        ("PNSN", "PhaseNet_dynamic", ["S1_Original_protocol", "S2_Interior_only", "S4_Uniform_in_time_real_support", "S6_Trailing_only"]),
    ]

    max_medae_diff = 0.0
    max_q95_diff = 0.0
    max_mae_diff = 0.0
    max_rate_diff = 0.0
    n_cases = 0
    errors: list[str] = []
    nonlinearity_proof: dict[str, Any] = {}

    for panel, model, scens in sample_cases:
        df = get_raw_df(panel)
        w0 = indep_event_equal_weights(df)
        segs = indep_segments(df, panel)
        W_L = float(w0[segs == 0].sum())
        W_I = float(w0[segs == 1].sum())
        r_L = W_L / (W_L + W_I)
        r_I = W_I / (W_L + W_I)
        ea, eb = indep_load_errors(df, panel, model)
        fine_labels, fine_q = _indep_fine_bins(df, panel)

        q_defs = {
            "S1_Original_protocol": ("orig", None),
            "S2_Interior_only": ("seg", {0: 0.0, 1: 1.0, 2: 0.0}),
            "S3_Equal_segment": ("seg", {0: 1.0 / 3.0, 1: 1.0 / 3.0, 2: 1.0 / 3.0}),
            "S4_Uniform_in_time_real_support": ("seg", {0: 2.93 / TOTAL_SPAN_S, 1: 24.0 / TOTAL_SPAN_S, 2: 2.93 / TOTAL_SPAN_S}),
            "S4b_Uniform_in_time_fine_bins_sensitivity": ("fine", fine_q),
            "S5a_Trailing_25pct": ("seg", {0: 0.75 * r_L, 1: 0.75 * r_I, 2: 0.25}),
            "S5b_Trailing_50pct": ("seg", {0: 0.50 * r_L, 1: 0.50 * r_I, 2: 0.50}),
            "S5c_Trailing_75pct": ("seg", {0: 0.25 * r_L, 1: 0.25 * r_I, 2: 0.75}),
            "S6_Trailing_only": ("seg", {0: 0.0, 1: 0.0, 2: 1.0}),
        }

        for sc in scens:
            n_cases += 1
            kind, qdict = q_defs[sc]
            if kind == "orig":
                w_sc = w0
            elif kind == "seg":
                w_sc = indep_reweight_by_groups(w0, segs, qdict)
            else:
                w_sc = indep_reweight_by_groups(w0, fine_labels, qdict)

            m_calc = indep_metrics(ea, eb, w_sc)
            ref = ext.loc[(panel, model, sc)]

            for k in ("MedAE_A_s", "MedAE_B_s", "Delta_MedAE_s"):
                d = abs(m_calc[k] - float(ref[k]))
                max_medae_diff = max(max_medae_diff, d)
                if d >= 1e-12:
                    errors.append(f"{panel}/{model}/{sc}/{k}: calc={m_calc[k]} vs csv={ref[k]} diff={d:.3e}")
            for k in ("Q95_A_s", "Q95_B_s", "Delta_Q95_s"):
                d = abs(m_calc[k] - float(ref[k]))
                max_q95_diff = max(max_q95_diff, d)
                if d >= 1e-12:
                    errors.append(f"{panel}/{model}/{sc}/{k}: calc={m_calc[k]} vs csv={ref[k]} diff={d:.3e}")
            for k in ("MAE_A_s", "MAE_B_s", "Delta_MAE_s"):
                d = abs(m_calc[k] - float(ref[k]))
                max_mae_diff = max(max_mae_diff, d)
                if d >= 1e-12:
                    errors.append(f"{panel}/{model}/{sc}/{k}: diff={d:.3e}")
            for k in ("hit_500ms_A", "hit_500ms_B", "gross_gt1_A", "gross_gt1_B", "gross_gt2_A", "gross_gt2_B"):
                d = abs(m_calc[k] - float(ref[k]))
                max_rate_diff = max(max_rate_diff, d)
                if d >= 1e-12:
                    errors.append(f"{panel}/{model}/{sc}/{k}: diff={d:.3e}")

        # Demonstrate exact non-linearity on BR CZ40 S3_Equal_segment vs linear blend of segment MedAEs
        if panel == "BR" and model == "CZ40":
            seg_dmed = []
            for g in (0, 1, 2):
                wg = indep_reweight_by_groups(w0, segs, {0: float(g == 0), 1: float(g == 1), 2: float(g == 2)})
                seg_dmed.append(indep_metrics(ea, eb, wg)["Delta_MedAE_s"])
            linear_blend = float(np.mean(seg_dmed))
            exact_s3 = float(ext.loc[("BR", "CZ40", "S3_Equal_segment"), "Delta_MedAE_s"])
            nonlinearity_proof = {
                "BR_CZ40_segment_Delta_MedAE_L_I_T": seg_dmed,
                "naive_linear_equal_blend_Delta_MedAE": linear_blend,
                "exact_reweighted_S3_Delta_MedAE": exact_s3,
                "abs_nonlinearity_gap_s": abs(exact_s3 - linear_blend),
            }

    passed = (
        len(errors) == 0
        and max(max_medae_diff, max_q95_diff, max_mae_diff, max_rate_diff) < 1e-12
        and nonlinearity_proof.get("abs_nonlinearity_gap_s", 0.0) > 0.1
    )
    return {
        "pass": bool(passed),
        "n_reweighted_scenarios_independently_recomputed": n_cases,
        "max_abs_diff_MedAE_s": max_medae_diff,
        "max_abs_diff_Q95_s": max_q95_diff,
        "max_abs_diff_MAE_s": max_mae_diff,
        "max_abs_diff_rates": max_rate_diff,
        "nonlinearity_proof": nonlinearity_proof,
        "errors": errors,
    }


# =============================================================================
# Check 06: E10 exact 7,979 1-to-1 record pairing from raw parquets
# =============================================================================

def check_06_e10_exact_record_pairing() -> dict[str, Any]:
    df_R = get_raw_df("CRLBD_A")
    df_E = get_raw_df("CRLBD_B")
    audit = pd.read_csv(E10_DIR / "E10_record_pairing_audit.csv").set_index("subset")

    errors: list[str] = []
    if len(df_R) != 7979 or len(df_E) != 7979:
        errors.append(f"Row counts R={len(df_R)}, E={len(df_E)} != 7979")

    # Align by record_id if not identical order (and check if already identical order)
    same_order = bool(np.array_equal(df_R["record_id"].to_numpy(), df_E["record_id"].to_numpy()))
    if not same_order:
        df_R_al = df_R.sort_values("record_id").reset_index(drop=True)
        df_E_al = df_E.sort_values("record_id").reset_index(drop=True)
    else:
        df_R_al, df_E_al = df_R, df_E

    col_matches = {}
    for col in ("record_id", "event_id", "station_id", "reference_P_ns"):
        ok = bool(np.array_equal(df_R_al[col].to_numpy(), df_E_al[col].to_numpy()))
        col_matches[col] = ok
        if not ok:
            errors.append(f"Mismatch on {col}")

    w_R = indep_event_equal_weights(df_R_al)
    w_E = indep_event_equal_weights(df_E_al)
    max_w_diff = float(np.abs(w_R - w_E).max())
    if max_w_diff >= 1e-14:
        errors.append(f"Weight diff between R and E = {max_w_diff:.3e}")

    seg_R = indep_segments(df_R_al, "CRLBD_A")
    seg_E = indep_segments(df_E_al, "CRLBD_B")
    r_counts = {"leading": int((seg_R == 0).sum()), "interior": int((seg_R == 1).sum()), "trailing": int((seg_R == 2).sum())}
    e_counts = {"leading": int((seg_E == 0).sum()), "interior": int((seg_E == 1).sum()), "trailing": int((seg_E == 2).sum())}

    if r_counts != {"leading": 0, "interior": 7979, "trailing": 0}:
        errors.append(f"R-all segment counts unexpected: {r_counts}")
    if e_counts != {"leading": 735, "interior": 6451, "trailing": 793}:
        errors.append(f"E-all segment counts unexpected: {e_counts}")

    # Cross-check all 5 subset rows against E10_record_pairing_audit.csv
    subsets = {
        "all": np.ones(len(df_R_al), dtype=bool),
        "interior": seg_E == 1,
        "edge": seg_E != 1,
        "leading": seg_E == 0,
        "trailing": seg_E == 2,
    }
    max_audit_diff = 0.0
    p_R_s = df_R_al["p_rel_ns"].to_numpy(np.float64) / SECOND
    p_E_s = df_E_al["p_rel_ns"].to_numpy(np.float64) / SECOND
    abs_shift = np.abs(p_E_s - p_R_s)

    for sname, mask in subsets.items():
        ref = audit.loc[sname]
        n_rec = int(mask.sum())
        n_ev = int(df_R_al.loc[mask, "event_id"].nunique())
        n_st = int(df_R_al.loc[mask, "station_id"].nunique())
        w_mass = float(w_R[mask].sum())
        if int(ref["records"]) != n_rec or int(ref["events"]) != n_ev or int(ref["stations"]) != n_st:
            errors.append(f"Audit count mismatch on {sname}")
        max_audit_diff = max(max_audit_diff, abs(w_mass - float(ref["full_sample_weight_mass"])))
        max_audit_diff = max(max_audit_diff, abs(float(abs_shift[mask].mean()) - float(ref["abs_p_rel_shift_mean_s"])))
        if int(ref["R_leading_count"]) != int((seg_R[mask] == 0).sum()) or int(ref["R_interior_count"]) != int((seg_R[mask] == 1).sum()):
            errors.append(f"Audit R segment count mismatch on {sname}")
        if int(ref["E_leading_count"]) != int((seg_E[mask] == 0).sum()) or int(ref["E_interior_count"]) != int((seg_E[mask] == 1).sum()) or int(ref["E_trailing_count"]) != int((seg_E[mask] == 2).sum()):
            errors.append(f"Audit E segment count mismatch on {sname}")

    passed = len(errors) == 0 and max_w_diff < 1e-14 and max_audit_diff < 1e-12
    return {
        "pass": bool(passed),
        "n_matched_records": int(len(df_R_al)),
        "row_order_identical_in_parquets": same_order,
        "column_exact_matches": col_matches,
        "max_weight_diff_R_vs_E": max_w_diff,
        "R_segment_counts": r_counts,
        "E_segment_counts": e_counts,
        "max_audit_csv_diff": max_audit_diff,
        "errors": errors,
    }


# =============================================================================
# Check 07: E10 Layer 4 exact additive identity + raw-parquet recomputation
# =============================================================================

def check_07_e10_layer4_additive_identity() -> dict[str, Any]:
    decomp = pd.read_csv(E10_DIR / "E10_full_record_additive_decomposition.csv")
    errors: list[str] = []
    max_H_sum_diff = 0.0
    max_I_def_diff = 0.0
    max_W_sum_diff = 0.0
    max_share_sum_diff = 0.0
    max_nu_diff = 0.0

    for _, r in decomp.iterrows():
        key = f"{r['model']}/{r['seed']}"
        d_W = abs(float(r["W_L"]) + float(r["W_I"]) + float(r["W_T"]) - 1.0)
        d_H = abs(float(r["H_L_s"]) + float(r["H_I_s"]) + float(r["H_T_s"]) - float(r["I_all_s"]))
        d_I = abs(float(r["I_all_s"]) - (float(r["Delta_E_all_s"]) - float(r["Delta_R_all_s"])))
        d_sh = abs(float(r["share_L"]) + float(r["share_I"]) + float(r["share_T"]) - 1.0)
        d_nu = max(
            abs(float(r["nu_L_s"]) - float(r["H_L_s"]) / float(r["W_L"])),
            abs(float(r["nu_I_s"]) - float(r["H_I_s"]) / float(r["W_I"])),
            abs(float(r["nu_T_s"]) - float(r["H_T_s"]) / float(r["W_T"])),
        )
        max_W_sum_diff = max(max_W_sum_diff, d_W)
        max_H_sum_diff = max(max_H_sum_diff, d_H)
        max_I_def_diff = max(max_I_def_diff, d_I)
        max_share_sum_diff = max(max_share_sum_diff, d_sh)
        max_nu_diff = max(max_nu_diff, d_nu)
        if max(d_W, d_H, d_I, d_sh, d_nu) >= 1e-12:
            errors.append(f"{key}: d_W={d_W:.3e}, d_H={d_H:.3e}, d_I={d_I:.3e}, d_sh={d_sh:.3e}, d_nu={d_nu:.3e}")

    # Independent raw-parquet recomputation for CZ40, PhaseNet_static, and PhaseNet_dynamic
    # covering Layer 1 (matched interior), Layer 2 (matched edge/leading/trailing), and Layer 4 (full additive decomposition)
    l1_csv = pd.read_csv(E10_DIR / "E10_matched_interior_results.csv")
    l2_csv = pd.read_csv(E10_DIR / "E10_matched_edge_results.csv")
    all_sub_csv = pd.read_csv(E10_DIR / "E10_all_subsets_summary.csv")
    mod_sens_csv = pd.read_csv(E10_DIR / "E10_model_sensitivity_comparison.csv")

    expected_8_models = ["C20", "C40", "CZ20", "CZ40", "PhaseNet_dynamic", "PhaseNet_static", "Z20", "Z40"]
    for fname, cdf in [
        ("E10_matched_interior_results.csv", l1_csv),
        ("E10_matched_edge_results.csv", l2_csv),
        ("E10_full_record_additive_decomposition.csv", decomp),
        ("E10_all_subsets_summary.csv", all_sub_csv),
        ("E10_model_sensitivity_comparison.csv", mod_sens_csv),
    ]:
        found_m = sorted(cdf["model"].unique().tolist())
        if found_m != expected_8_models:
            errors.append(f"{fname} models mismatch: got {found_m}, expected {expected_8_models}")

    df_R = get_raw_df("CRLBD_A")
    df_E = get_raw_df("CRLBD_B")
    if not np.array_equal(df_R["record_id"].to_numpy(), df_E["record_id"].to_numpy()):
        df_R = df_R.sort_values("record_id").reset_index(drop=True)
        df_E = df_E.sort_values("record_id").reset_index(drop=True)
    w_all = indep_event_equal_weights(df_R)
    seg_E = indep_segments(df_E, "CRLBD_B")
    decomp_idx = decomp.set_index(["model", "seed"])
    l1_idx = l1_csv.set_index(["model", "seed"])
    l2_idx = l2_csv.set_index(["subset", "model", "seed"])

    l1_l2_masks = {
        "interior": seg_E == 1,
        "edge": seg_E != 1,
        "leading": seg_E == 0,
        "trailing": seg_E == 2,
    }
    l1_l2_weights = {
        sname: indep_event_equal_weights(df_R.loc[mask].reset_index(drop=True))
        for sname, mask in l1_l2_masks.items()
    }

    max_raw_diff = 0.0
    max_l1_l2_raw_diff = 0.0
    n_raw_checked = 0
    n_l1_l2_checked = 0
    for mdl in ("CZ40", "PhaseNet_static", "PhaseNet_dynamic"):
        ea_R, eb_R = indep_load_errors(df_R, "CRLBD_A", mdl)
        ea_E, eb_E = indep_load_errors(df_E, "CRLBD_B", mdl)
        dR_mat = (eb_R - ea_R).astype(np.float64) / SECOND
        dE_mat = (eb_E - ea_E).astype(np.float64) / SECOND
        seed_vecs = [("pooled", dR_mat.mean(axis=1), dE_mat.mean(axis=1))] + [
            (str(s), dR_mat[:, k], dE_mat[:, k]) for k, s in enumerate(SEEDS)
        ]
        # Layer 4 full-sample additive decomposition
        for s_lbl, dR, dE in seed_vecs:
            n_raw_checked += 1
            h = dE - dR
            calc = {
                "Delta_R_all_s": float(w_all @ dR),
                "Delta_E_all_s": float(w_all @ dE),
                "I_all_s": float(w_all @ h),
                "H_L_s": float(w_all[seg_E == 0] @ h[seg_E == 0]),
                "H_I_s": float(w_all[seg_E == 1] @ h[seg_E == 1]),
                "H_T_s": float(w_all[seg_E == 2] @ h[seg_E == 2]),
            }
            ref = decomp_idx.loc[(mdl, s_lbl)]
            for col, val in calc.items():
                diff = abs(val - float(ref[col]))
                max_raw_diff = max(max_raw_diff, diff)
                if diff >= 1e-12:
                    errors.append(f"Raw Layer 4 {mdl}/{s_lbl}/{col}: diff={diff:.3e}")

        # Layers 1 & 2 matched interior / edge / leading / trailing
        for sname, mask in l1_l2_masks.items():
            w_sub = l1_l2_weights[sname]
            i_col = "I_interior_s" if sname == "interior" else "I_rule_s"
            mR_pool = indep_metrics(ea_R[mask], eb_R[mask], w_sub)
            mE_pool = indep_metrics(ea_E[mask], eb_E[mask], w_sub)
            ref_pool = l1_idx.loc[(mdl, "pooled")] if sname == "interior" else l2_idx.loc[(sname, mdl, "pooled")]
            n_l1_l2_checked += 1
            for calc_v, col in [
                (mR_pool["MAE_A_s"], "MAE_A_R_s"), (mR_pool["MAE_B_s"], "MAE_B_R_s"), (mR_pool["Delta_MAE_s"], "Delta_R_s"),
                (mE_pool["MAE_A_s"], "MAE_A_E_s"), (mE_pool["MAE_B_s"], "MAE_B_E_s"), (mE_pool["Delta_MAE_s"], "Delta_E_s"),
                (mE_pool["Delta_MAE_s"] - mR_pool["Delta_MAE_s"], i_col),
                (mR_pool["MedAE_A_s"], "MedAE_A_R_s"), (mR_pool["MedAE_B_s"], "MedAE_B_R_s"),
                (mE_pool["MedAE_A_s"], "MedAE_A_E_s"), (mE_pool["MedAE_B_s"], "MedAE_B_E_s"),
                (mR_pool["Q95_A_s"], "Q95_A_R_s"), (mR_pool["Q95_B_s"], "Q95_B_R_s"),
                (mE_pool["Q95_A_s"], "Q95_A_E_s"), (mE_pool["Q95_B_s"], "Q95_B_E_s"),
            ]:
                diff = abs(calc_v - float(ref_pool[col]))
                max_l1_l2_raw_diff = max(max_l1_l2_raw_diff, diff)
                if diff >= 1e-12:
                    errors.append(f"Raw Layer 1/2 {sname}/{mdl}/pooled/{col}: diff={diff:.3e}")
            for s_i, seed in enumerate(SEEDS):
                n_l1_l2_checked += 1
                dR_s = float(w_sub @ dR_mat[mask, s_i])
                dE_s = float(w_sub @ dE_mat[mask, s_i])
                ref_s = l1_idx.loc[(mdl, str(seed))] if sname == "interior" else l2_idx.loc[(sname, mdl, str(seed))]
                for calc_v, col in [(dR_s, "Delta_R_s"), (dE_s, "Delta_E_s"), (dE_s - dR_s, i_col)]:
                    diff = abs(calc_v - float(ref_s[col]))
                    max_l1_l2_raw_diff = max(max_l1_l2_raw_diff, diff)
                    if diff >= 1e-12:
                        errors.append(f"Raw Layer 1/2 {sname}/{mdl}/{seed}/{col}: diff={diff:.3e}")

    passed = (
        len(errors) == 0
        and len(decomp) == 32
        and max(
            max_H_sum_diff, max_I_def_diff, max_W_sum_diff, max_share_sum_diff,
            max_nu_diff, max_raw_diff, max_l1_l2_raw_diff,
        ) < 1e-12
    )
    return {
        "pass": bool(passed),
        "n_model_seed_rows_checked": int(len(decomp)),
        "max_abs_diff_H_sum_vs_I_all": max_H_sum_diff,
        "max_abs_diff_I_all_vs_DeltaE_minus_DeltaR": max_I_def_diff,
        "max_abs_diff_W_sum": max_W_sum_diff,
        "max_abs_diff_share_sum": max_share_sum_diff,
        "max_abs_diff_nu_g": max_nu_diff,
        "n_raw_model_seed_rows_recomputed": n_raw_checked,
        "max_raw_parquet_recomp_diff": max_raw_diff,
        "n_raw_layer1_layer2_rows_recomputed": n_l1_l2_checked,
        "max_raw_layer1_layer2_diff": max_l1_l2_raw_diff,
        "errors": errors,
    }


# =============================================================================
# Check 08: E10 Layer 3 12-bin interior standardization
# =============================================================================

def check_08_e10_layer3_12bin_standardization() -> dict[str, Any]:
    bins_csv = pd.read_csv(E10_DIR / "E10_interior_bin_distributions.csv")
    diag_csv = pd.read_csv(E10_DIR / "E10_reweighting_diagnostics.csv")
    std_csv = pd.read_csv(E10_DIR / "E10_position_standardized_results.csv")

    df_R = get_raw_df("CRLBD_A")
    df_E = get_raw_df("CRLBD_B")
    if not np.array_equal(df_R["record_id"].to_numpy(), df_E["record_id"].to_numpy()):
        df_R = df_R.sort_values("record_id").reset_index(drop=True)
        df_E = df_E.sort_values("record_id").reset_index(drop=True)

    seg_E = indep_segments(df_E, "CRLBD_B")
    int_idx = np.flatnonzero(seg_E == 1)
    df_R_int = df_R.iloc[int_idx].reset_index(drop=True)
    df_E_int = df_E.iloc[int_idx].reset_index(drop=True)
    w_int = indep_event_equal_weights(df_R_int)

    edges_ns = np.arange(3, 29, 2, dtype=np.int64) * SECOND
    bins_R = np.searchsorted(edges_ns[1:-1], df_R_int["p_rel_ns"].to_numpy(np.int64), side="right")
    bins_E = np.searchsorted(edges_ns[1:-1], df_E_int["p_rel_ns"].to_numpy(np.int64), side="right")
    W_R_bin = np.array([float(w_int[bins_R == k].sum()) for k in range(12)], dtype=np.float64)
    W_E_bin = np.array([float(w_int[bins_E == k].sum()) for k in range(12)], dtype=np.float64)
    n_R_bin = np.array([int((bins_R == k).sum()) for k in range(12)], dtype=np.int64)
    n_E_bin = np.array([int((bins_E == k).sum()) for k in range(12)], dtype=np.int64)

    errors: list[str] = []
    if not (np.all(W_R_bin > 0) and np.all(W_E_bin > 0) and np.all(n_R_bin > 0) and np.all(n_E_bin > 0)):
        errors.append("Missing positive support in one or more 12 interior bins")

    w_sum_err = max(abs(float(W_R_bin.sum()) - 1.0), abs(float(W_E_bin.sum()) - 1.0))
    if w_sum_err >= 1e-12:
        errors.append(f"Raw bin weight sum error = {w_sum_err:.3e}")

    # Verify E10_reweighting_diagnostics.csv
    max_diag_w_err = float(np.abs(diag_csv["weight_sum"] - 1.0).max())
    if max_diag_w_err >= 1e-12:
        errors.append(f"Diagnostics weight_sum error = {max_diag_w_err:.3e}")
    if not (diag_csv["supported_bins"] == 12).all():
        errors.append("supported_bins != 12 in E10_reweighting_diagnostics.csv")
    if not ((diag_csv["boot_valid_draws"] == 10000).all() and (diag_csv["boot_inestimable_draws"] == 0).all()):
        errors.append("Bootstrap draws not 10,000/10,000 valid in E10_reweighting_diagnostics.csv")
    if not ((std_csv["valid_draws"] == 10000).all() and (std_csv["inestimable_draws"] == 0).all()):
        errors.append("Bootstrap draws not 10,000/10,000 valid in E10_position_standardized_results.csv")

    # Cross-check E10_interior_bin_distributions.csv
    q_unif = {k: 1.0 / 12.0 for k in range(12)}
    avg_vec = 0.5 * (W_R_bin + W_E_bin)
    avg_vec = avg_vec / avg_vec.sum()
    q_avg = {k: float(avg_vec[k]) for k in range(12)}

    max_bin_csv_diff = 0.0
    if len(bins_csv) != 96 or "PhaseNet_dynamic" not in bins_csv["model"].unique():
        errors.append(f"E10_interior_bin_distributions.csv unexpected rows/models: rows={len(bins_csv)}")
    if len(std_csv) != 64 or "PhaseNet_dynamic" not in std_csv["model"].unique():
        errors.append(f"E10_position_standardized_results.csv unexpected rows/models: rows={len(std_csv)}")
    for mdl_b in ("CZ40", "PhaseNet_dynamic"):
        sub_b = bins_csv[bins_csv["model"] == mdl_b].sort_values("bin_idx")
        for k in range(12):
            r = sub_b.iloc[k]
            if int(r["n_R"]) != int(n_R_bin[k]) or int(r["n_E"]) != int(n_E_bin[k]):
                errors.append(f"Bin {k} ({mdl_b}) count mismatch")
            max_bin_csv_diff = max(
                max_bin_csv_diff,
                abs(float(r["W_R_k"]) - W_R_bin[k]),
                abs(float(r["W_E_k"]) - W_E_bin[k]),
                abs(float(r["q_uniform"]) - q_unif[k]),
                abs(float(r["q_avg"]) - q_avg[k]),
            )

    # Independently recompute standardized metrics for CZ40, PhaseNet_static, and PhaseNet_dynamic (pooled + 3 seeds)
    std_idx = std_csv.set_index(["scheme", "model", "seed"])
    max_std_mae_diff = 0.0
    max_std_quant_diff = 0.0
    n_std_checked = 0

    for scheme, tq in [("uniform_12bin", q_unif), ("average_empirical_12bin", q_avg)]:
        wR_std = indep_reweight_by_groups(w_int, bins_R, tq)
        wE_std = indep_reweight_by_groups(w_int, bins_E, tq)
        w_sum_err = max(w_sum_err, abs(float(wR_std.sum()) - 1.0), abs(float(wE_std.sum()) - 1.0))

        for mdl in ("CZ40", "PhaseNet_static", "PhaseNet_dynamic"):
            ea_R, eb_R = indep_load_errors(df_R_int, "CRLBD_A", mdl)
            ea_E, eb_E = indep_load_errors(df_E_int, "CRLBD_B", mdl)
            # Pooled
            n_std_checked += 1
            mR = indep_metrics(ea_R, eb_R, wR_std)
            mE = indep_metrics(ea_E, eb_E, wE_std)
            ref = std_idx.loc[(scheme, mdl, "pooled")]
            for calc_v, col in [
                (mR["Delta_MAE_s"], "Delta_R_std_s"),
                (mE["Delta_MAE_s"], "Delta_E_std_s"),
                (mE["Delta_MAE_s"] - mR["Delta_MAE_s"], "I_standardized_s"),
            ]:
                d = abs(calc_v - float(ref[col]))
                max_std_mae_diff = max(max_std_mae_diff, d)
                if d >= 1e-12:
                    errors.append(f"Layer 3 {scheme}/{mdl}/pooled/{col}: diff={d:.3e}")
            for calc_v, col in [
                (mR["MedAE_A_s"], "MedAE_A_R_std_s"), (mR["MedAE_B_s"], "MedAE_B_R_std_s"),
                (mE["MedAE_A_s"], "MedAE_A_E_std_s"), (mE["MedAE_B_s"], "MedAE_B_E_std_s"),
                (mR["Q95_A_s"], "Q95_A_R_std_s"), (mR["Q95_B_s"], "Q95_B_R_std_s"),
                (mE["Q95_A_s"], "Q95_A_E_std_s"), (mE["Q95_B_s"], "Q95_B_E_std_s"),
            ]:
                d = abs(calc_v - float(ref[col]))
                max_std_quant_diff = max(max_std_quant_diff, d)
                if d >= 1e-12:
                    errors.append(f"Layer 3 quant {scheme}/{mdl}/pooled/{col}: diff={d:.3e}")

            # Per-seed
            for s_i, s in enumerate(SEEDS):
                n_std_checked += 1
                dR_s = float(wR_std @ ((eb_R[:, s_i] - ea_R[:, s_i]).astype(np.float64) / SECOND))
                dE_s = float(wE_std @ ((eb_E[:, s_i] - ea_E[:, s_i]).astype(np.float64) / SECOND))
                ref_s = std_idx.loc[(scheme, mdl, str(s))]
                for calc_v, col in [
                    (dR_s, "Delta_R_std_s"), (dE_s, "Delta_E_std_s"), (dE_s - dR_s, "I_standardized_s")
                ]:
                    d = abs(calc_v - float(ref_s[col]))
                    max_std_mae_diff = max(max_std_mae_diff, d)
                    if d >= 1e-12:
                        errors.append(f"Layer 3 {scheme}/{mdl}/{s}/{col}: diff={d:.3e}")

    passed = (
        len(errors) == 0
        and max(w_sum_err, max_diag_w_err, max_bin_csv_diff, max_std_mae_diff, max_std_quant_diff) < 1e-12
    )
    return {
        "pass": bool(passed),
        "n_interior_records": int(len(int_idx)),
        "min_bin_count_R": int(n_R_bin.min()),
        "max_bin_count_R": int(n_R_bin.max()),
        "min_bin_count_E": int(n_E_bin.min()),
        "max_bin_count_E": int(n_E_bin.max()),
        "min_bin_weight_R": float(W_R_bin.min()),
        "min_bin_weight_E": float(W_E_bin.min()),
        "max_weight_sum_diff": max(w_sum_err, max_diag_w_err),
        "max_bin_csv_diff": max_bin_csv_diff,
        "boot_valid_draws_all_10000": bool((std_csv["valid_draws"] == 10000).all()),
        "n_scheme_model_seed_recomputed": n_std_checked,
        "max_std_mae_diff": max_std_mae_diff,
        "max_std_quantile_diff": max_std_quant_diff,
        "errors": errors,
    }


# =============================================================================
# Check 09: E11 LOSO zero leakage, BR_robustness.csv exact match, pair formula
# =============================================================================

def check_09_e11_loso_zero_leakage_and_ref_match() -> dict[str, Any]:
    br_rob = pd.read_csv(RAW_PATHS["BR_robustness_ref"])
    e11_fix = pd.read_csv(E11_DIR / "E11_loso_fixed_grid.csv")
    e11_den = pd.read_csv(E11_DIR / "E11_loso_dense_shift.csv")
    e11_prs = pd.read_csv(E11_DIR / "E11_loso_overlapping_pairs.csv")

    errors: list[str] = []

    # (a) Cross-check ALL 173 rows of frozen BR_robustness.csv
    fix_idx = e11_fix[(e11_fix["subset_type"] == "loso") & (e11_fix["weighting_mode"] == "recomputed")].set_index(["excluded_station", "model"])
    den_idx = e11_den[(e11_den["subset_type"] == "loso") & (e11_den["weighting_mode"] == "recomputed")].set_index(["excluded_station", "model"])
    prs_idx = e11_prs[(e11_prs["subset_type"] == "loso") & (e11_prs["weighting_mode"] == "recomputed")].set_index(["excluded_station", "model"])

    max_rob_diff = 0.0
    n_rob_checked = 0
    n_complete19_checked = 0

    br_den_raw = get_raw_df("BR_dense")
    for _, r in br_rob.iterrows():
        test = str(r["test"])
        panel = str(r["panel"])
        scope = str(r["scope"])
        st = str(r["excluded_station"])
        mdl = f"{r['model']}{int(r['budget'])}"
        if test == "omit_one_station":
            n_rob_checked += 1
            if panel == "fixed":
                row_e11 = fix_idx.loc[(st, mdl)]
                if scope == "all":
                    vals = (float(row_e11["MAE_A_s"]), float(row_e11["MAE_B_s"]), float(row_e11["Delta_MAE_s"]))
                    if (int(row_e11["events"]), int(row_e11["stations"]), int(row_e11["records"]), int(row_e11["windows"])) != (
                        int(r["events"]), int(r["stations"]), int(r["records"]), int(r["windows_or_pairs"])
                    ):
                        errors.append(f"BR_rob fixed all count mismatch {st}/{mdl}")
                else:
                    sc_key = {"leading": "L", "interior": "I", "trailing": "T"}[scope]
                    vals = (
                        float(row_e11[f"cond_MAE_A_{sc_key}_s"]),
                        float(row_e11[f"cond_MAE_B_{sc_key}_s"]),
                        float(row_e11[f"cond_Delta_{sc_key}_s"]),
                    )
            elif panel == "dense":
                row_e11 = den_idx.loc[(st, mdl)]
                if scope == "all":
                    vals = (float(row_e11["MAE_A_s"]), float(row_e11["MAE_B_s"]), float(row_e11["Delta_MAE_s"]))
                    if (int(row_e11["events"]), int(row_e11["stations"]), int(row_e11["records"]), int(row_e11["windows"])) != (
                        int(r["events"]), int(r["stations"]), int(r["records"]), int(r["windows_or_pairs"])
                    ):
                        errors.append(f"BR_rob dense all count mismatch {st}/{mdl}")
                else:
                    sc_key = {"leading": "L", "interior": "I", "trailing": "T"}[scope]
                    vals = (
                        float(row_e11[f"cond_MAE_A_{sc_key}_s"]),
                        float(row_e11[f"cond_MAE_B_{sc_key}_s"]),
                        float(row_e11[f"cond_Delta_{sc_key}_s"]),
                    )
            elif panel == "pair":
                row_e11 = prs_idx.loc[(st, mdl)]
                vals = (float(row_e11["drift_MAE_A_s"]), float(row_e11["drift_MAE_B_s"]), float(row_e11["Delta_drift_s"]))
                if (int(row_e11["events"]), int(row_e11["stations"]), int(row_e11["records"]), int(row_e11["pairs"])) != (
                    int(r["events"]), int(r["stations"]), int(r["records"]), int(r["windows_or_pairs"])
                ):
                    errors.append(f"BR_rob pair count mismatch {st}/{mdl}")
            else:
                errors.append(f"Unknown panel in BR_robustness.csv: {panel}")
                continue
            d = max(abs(vals[0] - float(r["A_s"])), abs(vals[1] - float(r["B_s"])), abs(vals[2] - float(r["B_minus_A_s"])))
            max_rob_diff = max(max_rob_diff, d)
            if d >= 1e-12:
                errors.append(f"BR_rob diff >= 1e-12 on {panel}/{scope}/{st}/{mdl}: {d:.3e}")
        elif test == "complete_19_offsets":
            # Verify against raw dense parquet filtered to complete 19-offset records
            n_complete19_checked += 1
            rec_cnt = br_den_raw.groupby("record_id")["window_id"].transform("size")
            sub_c19 = br_den_raw[rec_cnt == 19].reset_index(drop=True)
            if scope != "all":
                s_code = {"leading": 0, "interior": 1, "trailing": 2}[scope]
                sub_c19 = sub_c19[indep_segments(sub_c19, "BR_dense") == s_code].reset_index(drop=True)
            w_c19 = indep_event_equal_weights(sub_c19)
            ea_c, eb_c = indep_load_errors(sub_c19, "BR_dense", mdl)
            m_c = indep_metrics(ea_c, eb_c, w_c19)
            d = max(abs(m_c["MAE_A_s"] - float(r["A_s"])), abs(m_c["MAE_B_s"] - float(r["B_s"])), abs(m_c["Delta_MAE_s"] - float(r["B_minus_A_s"])))
            max_rob_diff = max(max_rob_diff, d)
            if d >= 1e-12:
                errors.append(f"BR_rob complete_19_offsets/{scope}/{mdl}: diff={d:.3e}")

    # (b) Independent raw-parquet recomputation dropping BR.ITTB and BR.GUAJ
    br_fix_raw = get_raw_df("BR")
    w_fix_full = indep_event_equal_weights(br_fix_raw)
    br_prs_raw = get_raw_df("BR_pairs")
    w_prs_full = indep_pair_weights(br_prs_raw)

    # (c) Exact 0 ns pair drift formula verification on TCN CZ40 (all 6 strategy x seed cols)
    wmap = br_fix_raw.set_index("window_id")
    w1 = wmap.loc[br_prs_raw["window_id"]]
    w2 = wmap.loc[br_prs_raw["second_window_id"]]
    c1 = w1["core_start_ns"].to_numpy(np.int64)
    c2 = w2["core_start_ns"].to_numpy(np.int64)
    pair_formula_max_ns: dict[str, int] = {}
    for s in SEEDS:
        for strat in ("A", "B"):
            col = f"{strat}_CZ_b40_s{s}"
            calc = (c2 + w2[col].to_numpy(np.int64) * 10_000_000) - (c1 + w1[col].to_numpy(np.int64) * 10_000_000)
            ref = br_prs_raw[col].to_numpy(np.int64)
            md = int(np.abs(calc - ref).max())
            pair_formula_max_ns[col] = md
            if md != 0:
                errors.append(f"Pair formula mismatch on {col}: {md} ns")

    # Independent PhaseNet_static and PhaseNet_dynamic pair signed drifts
    pn_pair_abs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for pn_mdl, pn_key in [("PhaseNet_static", "PhaseNet_BR"), ("PhaseNet_dynamic", "PhaseNet_dynamic_BR")]:
        pn_br = pd.read_parquet(RAW_PATHS[pn_key]).set_index("window_id")
        pn1 = pn_br.loc[br_prs_raw["window_id"]]
        pn2 = pn_br.loc[br_prs_raw["second_window_id"]]
        arr_A = np.empty((len(br_prs_raw), 3), dtype=np.int64)
        arr_B = np.empty((len(br_prs_raw), 3), dtype=np.int64)
        for k, s in enumerate(SEEDS):
            sa = (c2 + pn2[f"A_{s}_pick_sample"].to_numpy(np.int64) * 10_000_000) - (c1 + pn1[f"A_{s}_pick_sample"].to_numpy(np.int64) * 10_000_000)
            sb = (c2 + pn2[f"B_{s}_pick_sample"].to_numpy(np.int64) * 10_000_000) - (c1 + pn1[f"B_{s}_pick_sample"].to_numpy(np.int64) * 10_000_000)
            arr_A[:, k] = np.abs(sa)
            arr_B[:, k] = np.abs(sb)
        pn_pair_abs[pn_mdl] = (arr_A, arr_B)

    # Cross-check E11 full-sample PhaseNet_dynamic BR_pairs against read-only E5_per_seed_results.csv (panel=BR_overlap)
    e5_df = pd.read_csv(RAW_PATHS["E5_per_seed"])
    e5_ov = e5_df[
        (e5_df["panel"] == "BR_overlap")
        & (e5_df["region"] == "all")
        & (e5_df["selection"] == "restricted_A")
        & (e5_df["decoder"] == "restricted")
        & (e5_df["regime"] == "Dynamic")
    ]
    e5_ov_a = float(e5_ov[e5_ov["arm"] == "A"]["MAE_s"].mean())
    e5_ov_b = float(e5_ov[e5_ov["arm"] == "B"]["MAE_s"].mean())
    e11_prs_full_dyn = e11_prs[(e11_prs["subset_type"] == "full") & (e11_prs["model"] == "PhaseNet_dynamic")]
    if len(e11_prs_full_dyn) != 1:
        errors.append(f"E11_loso_overlapping_pairs missing full PhaseNet_dynamic row (n={len(e11_prs_full_dyn)})")
        max_e5_br_overlap_diff = float("inf")
    else:
        r_ov = e11_prs_full_dyn.iloc[0]
        max_e5_br_overlap_diff = max(
            abs(e5_ov_a - float(r_ov["drift_MAE_A_s"])),
            abs(e5_ov_b - float(r_ov["drift_MAE_B_s"])),
            abs((e5_ov_b - e5_ov_a) - float(r_ov["Delta_drift_s"])),
        )
        if max_e5_br_overlap_diff >= 1e-12:
            errors.append(f"E5 BR_overlap vs E11 PhaseNet_dynamic full BR_pairs diff={max_e5_br_overlap_diff:.3e}")

    # Verify PhaseNet_dynamic row counts across all 3 E11 LOSO tables (1 full + 13*2 LOSO = 27 rows each)
    for tname, tdf in [
        ("E11_loso_fixed_grid.csv", e11_fix),
        ("E11_loso_dense_shift.csv", e11_den),
        ("E11_loso_overlapping_pairs.csv", e11_prs),
    ]:
        cnt_dyn = int((tdf["model"] == "PhaseNet_dynamic").sum())
        if cnt_dyn != 27:
            errors.append(f"{tname}: expected 27 PhaseNet_dynamic rows (1 full + 26 LOSO), got {cnt_dyn}")

    fix_all_idx = e11_fix[e11_fix["subset_type"] == "loso"].set_index(["excluded_station", "weighting_mode", "model"])
    den_all_idx = e11_den[e11_den["subset_type"] == "loso"].set_index(["excluded_station", "weighting_mode", "model"])
    prs_all_idx = e11_prs[e11_prs["subset_type"] == "loso"].set_index(["excluded_station", "weighting_mode", "model"])

    max_raw_loso_diff = 0.0
    max_loso_wsum_diff = 0.0
    excluded_leakage_rows = 0

    w_den_full = indep_event_equal_weights(br_den_raw)
    for st in ("BR.ITTB", "BR.GUAJ"):
        # BR fixed: CZ40, PhaseNet_static, PhaseNet_dynamic — both recomputed & fixed_renormalized
        keep = br_fix_raw["station_id"].to_numpy() != st
        sub_f = br_fix_raw[keep].reset_index(drop=True)
        excluded_leakage_rows += int((sub_f["station_id"] == st).sum())
        w_rec = indep_event_equal_weights(sub_f)
        w_ren = w_fix_full[keep] / w_fix_full[keep].sum()
        max_loso_wsum_diff = max(max_loso_wsum_diff, abs(float(w_rec.sum()) - 1.0), abs(float(w_ren.sum()) - 1.0))
        seg_sub = indep_segments(sub_f, "BR")

        for mdl in ("CZ40", "PhaseNet_static", "PhaseNet_dynamic"):
            ea, eb = indep_load_errors(sub_f, "BR", mdl)
            d_s = (eb - ea).mean(axis=1) / SECOND
            for wmode, wv in [("recomputed", w_rec), ("fixed_renormalized", w_ren)]:
                mc = indep_metrics(ea, eb, wv)
                W_L, W_I, W_T = float(wv[seg_sub == 0].sum()), float(wv[seg_sub == 1].sum()), float(wv[seg_sub == 2].sum())
                mu_L = float(wv[seg_sub == 0] @ d_s[seg_sub == 0]) / W_L
                mu_I = float(wv[seg_sub == 1] @ d_s[seg_sub == 1]) / W_I
                mu_T = float(wv[seg_sub == 2] @ d_s[seg_sub == 2]) / W_T
                ps = indep_p_star(mu_L, mu_I, mu_T, W_L, W_I, W_T)
                ref = fix_all_idx.loc[(st, wmode, mdl)]
                for val, col in [
                    (mc["MAE_A_s"], "MAE_A_s"), (mc["MAE_B_s"], "MAE_B_s"), (mc["Delta_MAE_s"], "Delta_MAE_s"),
                    (mc["MedAE_A_s"], "MedAE_A_s"), (mc["MedAE_B_s"], "MedAE_B_s"),
                    (mc["Q95_A_s"], "Q95_A_s"), (mc["Q95_B_s"], "Q95_B_s"),
                    (W_L, "W_L"), (W_I, "W_I"), (W_T, "W_T"), (ps, "p_star"),
                ]:
                    d = abs(val - float(ref[col]))
                    max_raw_loso_diff = max(max_raw_loso_diff, d)
                    if d >= 1e-12:
                        errors.append(f"Raw LOSO BR_fixed/{st}/{wmode}/{mdl}/{col}: diff={d:.3e}")

        # BR dense: CZ40 & PhaseNet_dynamic — both recomputed & fixed_renormalized
        keep_d = br_den_raw["station_id"].to_numpy() != st
        sub_d = br_den_raw[keep_d].reset_index(drop=True)
        excluded_leakage_rows += int((sub_d["station_id"] == st).sum())
        w_d_rec = indep_event_equal_weights(sub_d)
        w_d_ren = w_den_full[keep_d] / w_den_full[keep_d].sum()
        max_loso_wsum_diff = max(max_loso_wsum_diff, abs(float(w_d_rec.sum()) - 1.0), abs(float(w_d_ren.sum()) - 1.0))
        seg_sub_d = indep_segments(sub_d, "BR_dense")
        for mdl in ("CZ40", "PhaseNet_dynamic"):
            ea_d, eb_d = indep_load_errors(sub_d, "BR_dense", mdl)
            d_sd = (eb_d - ea_d).mean(axis=1) / SECOND
            for wmode, wv in [("recomputed", w_d_rec), ("fixed_renormalized", w_d_ren)]:
                mc_d = indep_metrics(ea_d, eb_d, wv)
                W_L, W_I, W_T = float(wv[seg_sub_d == 0].sum()), float(wv[seg_sub_d == 1].sum()), float(wv[seg_sub_d == 2].sum())
                mu_L = float(wv[seg_sub_d == 0] @ d_sd[seg_sub_d == 0]) / W_L
                mu_I = float(wv[seg_sub_d == 1] @ d_sd[seg_sub_d == 1]) / W_I
                mu_T = float(wv[seg_sub_d == 2] @ d_sd[seg_sub_d == 2]) / W_T
                ps_d = indep_p_star(mu_L, mu_I, mu_T, W_L, W_I, W_T)
                ref_d = den_all_idx.loc[(st, wmode, mdl)]
                for val, col in [
                    (mc_d["MAE_A_s"], "MAE_A_s"), (mc_d["MAE_B_s"], "MAE_B_s"), (mc_d["Delta_MAE_s"], "Delta_MAE_s"),
                    (mc_d["MedAE_A_s"], "MedAE_A_s"), (mc_d["MedAE_B_s"], "MedAE_B_s"),
                    (mc_d["Q95_A_s"], "Q95_A_s"), (mc_d["Q95_B_s"], "Q95_B_s"),
                    (W_L, "W_L"), (W_I, "W_I"), (W_T, "W_T"), (ps_d, "p_star"),
                ]:
                    d = abs(val - float(ref_d[col]))
                    max_raw_loso_diff = max(max_raw_loso_diff, d)
                    if d >= 1e-12:
                        errors.append(f"Raw LOSO BR_dense/{st}/{wmode}/{mdl}/{col}: diff={d:.3e}")

        # BR pairs: PhaseNet_static & PhaseNet_dynamic — both weighting modes
        keep_p = br_prs_raw["station_id"].to_numpy() != st
        sub_p = br_prs_raw[keep_p].reset_index(drop=True)
        excluded_leakage_rows += int((sub_p["station_id"] == st).sum())
        w_p_rec = indep_pair_weights(sub_p)
        w_p_ren = w_prs_full[keep_p] / w_prs_full[keep_p].sum()
        max_loso_wsum_diff = max(max_loso_wsum_diff, abs(float(w_p_rec.sum()) - 1.0), abs(float(w_p_ren.sum()) - 1.0))
        for pn_mdl in ("PhaseNet_static", "PhaseNet_dynamic"):
            arr_A, arr_B = pn_pair_abs[pn_mdl]
            for wmode, wv in [("recomputed", w_p_rec), ("fixed_renormalized", w_p_ren)]:
                mc_p = indep_metrics(arr_A[keep_p], arr_B[keep_p], wv)
                ref_p = prs_all_idx.loc[(st, wmode, pn_mdl)]
                for m_k, c_k in [
                    ("MAE_A_s", "drift_MAE_A_s"), ("MAE_B_s", "drift_MAE_B_s"), ("Delta_MAE_s", "Delta_drift_s"),
                    ("MedAE_A_s", "drift_MedAE_A_s"), ("MedAE_B_s", "drift_MedAE_B_s"),
                    ("Q95_A_s", "drift_Q95_A_s"), ("Q95_B_s", "drift_Q95_B_s"),
                ]:
                    d = abs(mc_p[m_k] - float(ref_p[c_k]))
                    max_raw_loso_diff = max(max_raw_loso_diff, d)
                    if d >= 1e-12:
                        errors.append(f"Raw LOSO BR_pairs/{st}/{wmode}/{pn_mdl}/{c_k}: diff={d:.3e}")

    passed = (
        len(errors) == 0
        and n_rob_checked + n_complete19_checked == len(br_rob)
        and excluded_leakage_rows == 0
        and max(pair_formula_max_ns.values()) == 0
        and max(max_rob_diff, max_raw_loso_diff, max_e5_br_overlap_diff) < 1e-12
        and max_loso_wsum_diff < 1e-13
    )
    return {
        "pass": bool(passed),
        "br_robustness_total_rows": int(len(br_rob)),
        "br_robustness_loso_rows_matched": n_rob_checked,
        "br_robustness_complete19_rows_matched": n_complete19_checked,
        "max_br_robustness_abs_diff": max_rob_diff,
        "max_e5_br_overlap_phasenet_dynamic_diff": max_e5_br_overlap_diff,
        "excluded_station_leakage_rows": excluded_leakage_rows,
        "max_loso_weight_sum_diff": max_loso_wsum_diff,
        "max_raw_loso_recomp_diff": max_raw_loso_diff,
        "pair_drift_formula_max_diff_ns": pair_formula_max_ns,
        "errors": errors,
    }


# =============================================================================
# Check 10: E9 & E11 shared ranking-transition function exact agreement
# =============================================================================

def check_10_e9_e11_shared_transition_function() -> dict[str, Any]:
    e9_t = pd.read_csv(E9_DIR / "E9_ranking_transition_boundaries.csv")
    e9_t = e9_t[e9_t["scope"] == "pooled_3seed"].set_index(["dataset", "model"])
    e11_fix = pd.read_csv(E11_DIR / "E11_loso_fixed_grid.csv")
    e11_den = pd.read_csv(E11_DIR / "E11_loso_dense_shift.csv")

    num_cols = [
        "p_star", "delta_at_p_star_s", "mu_L_s", "mu_I_s", "mu_T_s", "mu_non_tail_s",
        "W_L", "W_I", "W_T", "r_L", "r_I", "margin_p_star_minus_WT",
        "min_L1_dist_to_boundary", "min_L2_dist_to_boundary",
    ]
    cat_cols = ["status_1d", "has_valid_transition_1d", "direction_1d", "has_ternary_boundary", "ternary_status"]

    max_diff = 0.0
    max_pstar_diff = 0.0
    max_tern_dist_diff = 0.0
    n_pairs = 0
    errors: list[str] = []

    checked_pairs: list[str] = []
    for ds, df_e11 in [("BR", e11_fix), ("BR_dense", e11_den)]:
        sub = df_e11[(df_e11["subset_type"] == "full") & (~df_e11["model"].str.startswith("E1_"))]
        for _, r11 in sub.iterrows():
            mdl = str(r11["model"])
            n_pairs += 1
            checked_pairs.append(f"{ds}/{mdl}")
            r9 = e9_t.loc[(ds, mdl)]
            for c in num_cols:
                d = abs(float(r11[c]) - float(r9[c]))
                max_diff = max(max_diff, d)
                if c == "p_star":
                    max_pstar_diff = max(max_pstar_diff, d)
                if c in ("min_L1_dist_to_boundary", "min_L2_dist_to_boundary"):
                    max_tern_dist_diff = max(max_tern_dist_diff, d)
                if d >= 1e-12:
                    errors.append(f"E9 vs E11 {ds}/{mdl}/{c}: diff={d:.3e}")
            for c in cat_cols:
                if str(r11[c]) != str(r9[c]):
                    errors.append(f"E9 vs E11 {ds}/{mdl}/{c}: E11={r11[c]} vs E9={r9[c]}")

    for req_pair in ("BR/PhaseNet_dynamic", "BR_dense/PhaseNet_dynamic"):
        if req_pair not in checked_pairs:
            errors.append(f"Missing required shared transition pair: {req_pair}")
    if max_pstar_diff != 0.0:
        errors.append(f"Shared p* transition diff != 0.0: {max_pstar_diff:.3e}")

    passed = len(errors) == 0 and n_pairs == 15 and max_diff < 1e-12 and max_pstar_diff == 0.0
    return {
        "pass": bool(passed),
        "n_overlapping_full_sample_models": n_pairs,
        "checked_pairs": sorted(checked_pairs),
        "max_abs_diff_all_transition_fields": max_diff,
        "max_abs_diff_p_star": max_pstar_diff,
        "max_abs_diff_ternary_boundary_dist": max_tern_dist_diff,
        "errors": errors,
    }


# =============================================================================
# Check 11: E11 individual-station within-station weights & BR.ITTB diagnostic
# =============================================================================

def check_11_e11_individual_station_and_ittb() -> dict[str, Any]:
    ind = pd.read_csv(E11_DIR / "E11_individual_station_performance.csv").set_index(["panel", "station_id", "model"])
    inv = pd.read_csv(E11_DIR / "E11_br_station_inventory.csv").set_index("station_id")
    ittb_csv = pd.read_csv(E11_DIR / "E11_ittb_diagnostic.csv")

    br_fix = get_raw_df("BR")
    br_den = get_raw_df("BR_dense")
    br_prs = get_raw_df("BR_pairs")
    br_rec = pd.read_parquet(RAW_PATHS["BR_records"])
    br_el = pd.read_parquet(RAW_PATHS["BR_fixed_eligibility"])

    errors: list[str] = []
    max_ind_diff = 0.0
    max_w_sum_diff = 0.0

    # Precompute PhaseNet_dynamic pair absolute drifts from raw parquet for within-station & ITTB checks
    wmap_fix = br_fix.set_index("window_id")
    c1_all = wmap_fix.loc[br_prs["window_id"], "core_start_ns"].to_numpy(np.int64)
    c2_all = wmap_fix.loc[br_prs["second_window_id"], "core_start_ns"].to_numpy(np.int64)
    pnd_br = pd.read_parquet(RAW_PATHS["PhaseNet_dynamic_BR"]).set_index("window_id")
    pnd1 = pnd_br.loc[br_prs["window_id"]]
    pnd2 = pnd_br.loc[br_prs["second_window_id"]]
    pnd_pair_abs_A = np.empty((len(br_prs), 3), dtype=np.int64)
    pnd_pair_abs_B = np.empty((len(br_prs), 3), dtype=np.int64)
    for k, s in enumerate(SEEDS):
        sa = (c2_all + pnd2[f"A_{s}_pick_sample"].to_numpy(np.int64) * 10_000_000) - (c1_all + pnd1[f"A_{s}_pick_sample"].to_numpy(np.int64) * 10_000_000)
        sb = (c2_all + pnd2[f"B_{s}_pick_sample"].to_numpy(np.int64) * 10_000_000) - (c1_all + pnd1[f"B_{s}_pick_sample"].to_numpy(np.int64) * 10_000_000)
        pnd_pair_abs_A[:, k] = np.abs(sa)
        pnd_pair_abs_B[:, k] = np.abs(sb)

    # (a) Independently recompute BR.ITTB and BR.GUAJ within-station metrics (incl. PhaseNet_dynamic on all 3 panels)
    w_fix_full = indep_event_equal_weights(br_fix)
    ittb_dyn_raw: dict[str, dict[str, float]] = {}
    for st in ("BR.ITTB", "BR.GUAJ"):
        sub_f = br_fix[br_fix["station_id"] == st].reset_index(drop=True)
        w_st = indep_event_equal_weights(sub_f)
        max_w_sum_diff = max(max_w_sum_diff, abs(float(w_st.sum()) - 1.0))
        seg_st = indep_segments(sub_f, "BR")
        w_share = float(w_fix_full[br_fix["station_id"].to_numpy() == st].sum())
        e1_15_mae = float(w_st @ (np.abs(15 * SECOND - sub_f["p_rel_ns"].to_numpy(np.int64)).astype(np.float64) / SECOND))

        for mdl in ("CZ40", "PhaseNet_static", "PhaseNet_dynamic"):
            ea, eb = indep_load_errors(sub_f, "BR", mdl)
            mc = indep_metrics(ea, eb, w_st)
            d_s = (eb - ea).mean(axis=1) / SECOND
            W_L, W_I, W_T = float(w_st[seg_st == 0].sum()), float(w_st[seg_st == 1].sum()), float(w_st[seg_st == 2].sum())
            mu_L = float(w_st[seg_st == 0] @ d_s[seg_st == 0]) / W_L
            mu_I = float(w_st[seg_st == 1] @ d_s[seg_st == 1]) / W_I
            mu_T = float(w_st[seg_st == 2] @ d_s[seg_st == 2]) / W_T
            ps = indep_p_star(mu_L, mu_I, mu_T, W_L, W_I, W_T)
            if st == "BR.ITTB" and mdl == "PhaseNet_dynamic":
                ittb_dyn_raw["BR_fixed"] = {"ind_Delta": mc["Delta_MAE_s"]}
            ref = ind.loc[("BR_fixed", st, mdl)]
            if (int(ref["events"]), int(ref["records"]), int(ref["windows_or_pairs"])) != (
                int(sub_f["event_id"].nunique()), int(sub_f["record_id"].nunique()), int(len(sub_f))
            ):
                errors.append(f"Individual counts mismatch BR_fixed/{st}/{mdl}")
            for val, col in [
                (w_share, "full_sample_weight_share"),
                (mc["MAE_A_s"], "A_s"), (mc["MAE_B_s"], "B_s"), (mc["Delta_MAE_s"], "Delta_s"),
                (mc["MedAE_A_s"], "MedAE_A_s"), (mc["MedAE_B_s"], "MedAE_B_s"),
                (mc["Q95_A_s"], "Q95_A_s"), (mc["Q95_B_s"], "Q95_B_s"),
                (W_L, "W_L"), (W_I, "W_I"), (W_T, "W_T"),
                (mu_L, "mu_L_s"), (mu_I, "mu_I_s"), (mu_T, "mu_T_s"),
                (e1_15_mae, "E1_fixed_center_15s_MAE_s"),
            ]:
                d = abs(val - float(ref[col]))
                max_ind_diff = max(max_ind_diff, d)
                if d >= 1e-12:
                    errors.append(f"Individual BR_fixed/{st}/{mdl}/{col}: diff={d:.3e}")
            if np.isfinite(ps):
                d = abs(ps - float(ref["p_star"]))
                max_ind_diff = max(max_ind_diff, d)
                if d >= 1e-12:
                    errors.append(f"Individual BR_fixed/{st}/{mdl}/p_star: diff={d:.3e}")
            else:
                if not pd.isna(ref["p_star"]):
                    errors.append(f"Individual BR_fixed/{st}/{mdl}/p_star expected NaN")

        # Also BR_dense CZ40 and PhaseNet_dynamic
        sub_d = br_den[br_den["station_id"] == st].reset_index(drop=True)
        w_d = indep_event_equal_weights(sub_d)
        max_w_sum_diff = max(max_w_sum_diff, abs(float(w_d.sum()) - 1.0))
        for mdl in ("CZ40", "PhaseNet_dynamic"):
            ea_d, eb_d = indep_load_errors(sub_d, "BR_dense", mdl)
            mc_d = indep_metrics(ea_d, eb_d, w_d)
            if st == "BR.ITTB" and mdl == "PhaseNet_dynamic":
                ittb_dyn_raw["BR_dense"] = {"ind_Delta": mc_d["Delta_MAE_s"]}
            ref_d = ind.loc[("BR_dense", st, mdl)]
            for m_k, c_k in [
                ("MAE_A_s", "A_s"), ("MAE_B_s", "B_s"), ("Delta_MAE_s", "Delta_s"),
                ("MedAE_A_s", "MedAE_A_s"), ("MedAE_B_s", "MedAE_B_s"),
                ("Q95_A_s", "Q95_A_s"), ("Q95_B_s", "Q95_B_s"),
            ]:
                d = abs(mc_d[m_k] - float(ref_d[c_k]))
                max_ind_diff = max(max_ind_diff, d)
                if d >= 1e-12:
                    errors.append(f"Individual BR_dense/{st}/{mdl}/{c_k}: diff={d:.3e}")

        # Also BR_pairs CZ40 and PhaseNet_dynamic
        mask_p = br_prs["station_id"].to_numpy() == st
        sub_p = br_prs[mask_p].reset_index(drop=True)
        w_p = indep_pair_weights(sub_p)
        max_w_sum_diff = max(max_w_sum_diff, abs(float(w_p.sum()) - 1.0))
        pair_models_check = [
            ("CZ40", np.column_stack([np.abs(sub_p[f"A_CZ_b40_s{s}"].to_numpy(np.int64)) for s in SEEDS]),
             np.column_stack([np.abs(sub_p[f"B_CZ_b40_s{s}"].to_numpy(np.int64)) for s in SEEDS])),
            ("PhaseNet_dynamic", pnd_pair_abs_A[mask_p], pnd_pair_abs_B[mask_p]),
        ]
        for mdl, abs_A_p, abs_B_p in pair_models_check:
            mc_p = indep_metrics(abs_A_p, abs_B_p, w_p)
            if st == "BR.ITTB" and mdl == "PhaseNet_dynamic":
                ittb_dyn_raw["BR_pairs"] = {"ind_Delta": mc_p["Delta_MAE_s"]}
            ref_p = ind.loc[("BR_pairs", st, mdl)]
            for m_k, c_k in [
                ("MAE_A_s", "A_s"), ("MAE_B_s", "B_s"), ("Delta_MAE_s", "Delta_s"),
                ("MedAE_A_s", "MedAE_A_s"), ("MedAE_B_s", "MedAE_B_s"),
                ("Q95_A_s", "Q95_A_s"), ("Q95_B_s", "Q95_B_s"),
            ]:
                d = abs(mc_p[m_k] - float(ref_p[c_k]))
                max_ind_diff = max(max_ind_diff, d)
                if d >= 1e-12:
                    errors.append(f"Individual BR_pairs/{st}/{mdl}/{c_k}: diff={d:.3e}")

    # (b) Independently verify BR.ITTB exclusion counts from BR_records.parquet & BR_fixed_eligibility.parquet
    ittb_rec = br_rec[br_rec["station_id"] == "BR.ITTB"]
    other12_rec = br_rec[(br_rec["station_id"] != "BR.ITTB") & (br_rec["station_id"] != "BR.SGC2")]
    sgc2_rec = br_rec[br_rec["station_id"] == "BR.SGC2"]

    rec_checks = {
        "ittb_raw_records": (int(len(ittb_rec)), int(inv.loc["BR.ITTB", "raw_records"])),
        "ittb_qc_pass": (int((ittb_rec["qc_status"] == "PASS").sum()), int(inv.loc["BR.ITTB", "qc_pass_records"])),
        "ittb_qc_fail": (int((ittb_rec["qc_status"] != "PASS").sum()), int(inv.loc["BR.ITTB", "qc_fail_records"])),
        "ittb_zero_var": (int((ittb_rec["exclusion_reason"] == "zero_variance_channel").sum()), int(inv.loc["BR.ITTB", "fail_zero_variance"])),
        "other12_zero_var": (int((other12_rec["exclusion_reason"] == "zero_variance_channel").sum()), 0),
        "sgc2_raw_records": (int(len(sgc2_rec)), int(inv.loc["BR.SGC2", "raw_records"])),
        "sgc2_qc_pass": (int((sgc2_rec["qc_status"] == "PASS").sum()), int(inv.loc["BR.SGC2", "qc_pass_records"])),
    }

    ittb_el = br_el[br_el["station"] == "ITTB"]
    other_el = br_el[br_el["station"] != "ITTB"]
    elig_checks = {
        "ittb_elig_candidates": (int(len(ittb_el)), int(inv.loc["BR.ITTB", "elig_candidate_windows"])),
        "ittb_elig_retained": (int((ittb_el["retained"] == True).sum()), int(inv.loc["BR.ITTB", "elig_retained_windows"])),  # noqa: E712
        "ittb_elig_excluded": (int((ittb_el["retained"] == False).sum()), int(inv.loc["BR.ITTB", "elig_excluded_windows"])),  # noqa: E712
        "other12_elig_candidates": (int(len(other_el)), 11473),
        "other12_elig_excluded": (int((other_el["retained"] == False).sum()), 0),  # noqa: E712
    }

    # Dense incomplete records check
    rec_sz = br_den.groupby(["station_id", "record_id"]).size()
    ittb_inc = int((rec_sz.loc["BR.ITTB"] < 19).sum())
    other_inc = int((rec_sz.drop("BR.ITTB", level=0) < 19).sum())
    dense_checks = {
        "ittb_incomplete_dense_records": (ittb_inc, int(inv.loc["BR.ITTB", "dense_incomplete_records"])),
        "other12_incomplete_dense_records": (other_inc, 0),
    }

    all_cnt_checks = {**rec_checks, **elig_checks, **dense_checks}
    for k, (obs, exp) in all_cnt_checks.items():
        if obs != exp:
            errors.append(f"ITTB count mismatch {k}: raw={obs} vs csv={exp}")

    # Cross-check key rows in E11_ittb_diagnostic.csv
    ittb_qc = ittb_csv[ittb_csv["diagnostic_section"] == "qc_and_eligibility"].set_index("metric_name")
    for m_name, raw_val in [
        ("raw_records", len(ittb_rec)),
        ("fail_zero_variance_records", int((ittb_rec["exclusion_reason"] == "zero_variance_channel").sum())),
        ("elig_candidate_windows", len(ittb_el)),
        ("elig_excluded_windows", int((ittb_el["retained"] == False).sum())),  # noqa: E712
        ("surviving_fixed_windows", int((ittb_el["retained"] == True).sum())),  # noqa: E712
        ("dense_incomplete_19_records", ittb_inc),
    ]:
        if abs(float(ittb_qc.loc[m_name, "value"]) - float(raw_val)) > 1e-12:
            errors.append(f"E11_ittb_diagnostic mismatch on {m_name}")

    # Cross-check PhaseNet_dynamic rows in E11_ittb_diagnostic.csv across BR_fixed, BR_dense, BR_pairs
    ittb_dyn_rows = ittb_csv[ittb_csv["model"] == "PhaseNet_dynamic"]
    if len(ittb_dyn_rows) != 10:
        errors.append(f"E11_ittb_diagnostic expected 10 PhaseNet_dynamic rows, got {len(ittb_dyn_rows)}")
    max_ittb_dyn_diff = 0.0
    for pnl, m_metric in [("BR_fixed", "Delta_MAE_s"), ("BR_dense", "Delta_MAE_s"), ("BR_pairs", "Delta_drift_s")]:
        row_ivf = ittb_dyn_rows[
            (ittb_dyn_rows["diagnostic_section"] == "ittb_individual_vs_full")
            & (ittb_dyn_rows["panel"] == pnl)
            & (ittb_dyn_rows["metric_name"] == m_metric)
        ]
        if len(row_ivf) != 1:
            errors.append(f"E11_ittb_diagnostic missing PhaseNet_dynamic ittb_individual_vs_full/{pnl}/{m_metric}")
            continue
        r0 = row_ivf.iloc[0]
        d_ivf = max(
            abs(float(r0["value"]) - ittb_dyn_raw[pnl]["ind_Delta"]),
            abs(float(r0["delta_value"]) - (float(r0["value"]) - float(r0["comparison_value"]))),
        )
        max_ittb_dyn_diff = max(max_ittb_dyn_diff, d_ivf)
        if d_ivf >= 1e-12:
            errors.append(f"E11_ittb_diagnostic PhaseNet_dynamic {pnl} diff={d_ivf:.3e}")

    passed = len(errors) == 0 and max(max_ind_diff, max_ittb_dyn_diff) < 1e-12 and max_w_sum_diff < 1e-13
    return {
        "pass": bool(passed),
        "max_within_station_weight_sum_diff": max_w_sum_diff,
        "max_individual_station_metric_diff": max_ind_diff,
        "max_ittb_phasenet_dynamic_diff": max_ittb_dyn_diff,
        "ittb_phasenet_dynamic_rows_checked": int(len(ittb_dyn_rows)),
        "ittb_raw_vs_csv_counts": {k: {"raw": v[0], "csv": v[1]} for k, v in all_cnt_checks.items()},
        "errors": errors,
    }


# =============================================================================
# Check 12: Deliverables completeness, PDF/font audit, NaN audit, frozen intact
# =============================================================================

def _audit_csv_unexpected_nans(path: Path) -> list[str]:
    """Verify ZERO unexpected NaNs in required columns across all 27 CSVs."""
    df = pd.read_csv(path)
    issues: list[str] = []
    if len(df) == 0:
        return [f"{path.name}: empty CSV (0 rows)"]
    name = path.name

    # Identify rows where specific NaNs are structurally mandated
    for col in df.columns:
        na_mask = df[col].isna()
        if not na_mask.any():
            continue
        allowed = np.zeros(len(df), dtype=bool)
        if name == "E9_segment_weights_and_contributions.csv" and col in {
            "mae_A_g_s", "mae_B_g_s", "mu_g_s", "cond_MAE_A_s", "cond_MAE_B_s", "cond_Delta_s", "mu_minus_cond_Delta_s"
        }:
            allowed = df["W_g"].to_numpy(np.float64) == 0.0
        elif name == "E9_predefined_weighting_scenarios.csv":
            allowed = (df["status"] == "not_applicable_no_edge_support").to_numpy()
        elif name == "E9_ranking_transition_boundaries.csv":
            if col in {"p_star", "delta_at_p_star_s", "margin_p_star_minus_WT"}:
                allowed = (df["has_valid_transition_1d"] == False).to_numpy()  # noqa: E712
            elif col in {"p_star_boot_ci_low", "p_star_boot_ci_high"}:
                allowed = (df["p_star_boot_valid_frac"] == 0.0).to_numpy()
            elif col in {"p_star_reest_ci_low", "p_star_reest_ci_high"}:
                allowed = (df["p_star_reest_valid_frac"] == 0.0).to_numpy()
            elif col in {"ternary_boundary_endpoints", "min_L1_dist_to_boundary", "min_L2_dist_to_boundary"}:
                allowed = (df["has_ternary_boundary"] == False).to_numpy()  # noqa: E712
        elif name == "E9_bootstrap_transition_intervals.csv":
            if col == "point_estimate":
                allowed = df["quantity"].isin(["p_star_fixed_r", "p_star_reest_r"]).to_numpy()
            elif col in {"boot_mean", "boot_sd", "ci_low", "ci_high", "prop_lt_0", "prop_gt_0"}:
                allowed = (df["valid_draws"] == 0).to_numpy()
        elif name == "E9_protocol_sensitivity_summary.csv":
            is_ca = (df["dataset"] == "CRLBD_A").to_numpy()
            no_1d = (df["status_1d"] != "valid_interior_transition").to_numpy()
            if col in {"p_star", "margin_p_star_minus_WT"}:
                allowed = is_ca | no_1d
            elif col in {"p_star_ci_low", "p_star_ci_high"}:
                allowed = is_ca | (df["p_star_valid_frac"].fillna(0.0) == 0.0).to_numpy()
            elif col in {
                "p_star_valid_frac", "Delta_S4_uniform_time_s", "Delta_S4b_fine_bins_s",
                "Delta_S3_equal_seg_s", "Delta_S6_trailing_only_s",
                "min_L1_dist_to_boundary", "min_L2_dist_to_boundary",
            }:
                allowed = is_ca
        elif name == "E11_br_station_inventory.csv":
            allowed = (df["in_analysis_panel"] == False).to_numpy()  # noqa: E712
        elif name in {"E11_loso_fixed_grid.csv", "E11_loso_dense_shift.csv"}:
            allowed = df["model"].str.startswith("E1_").to_numpy()
        elif name == "E11_individual_station_performance.csv":
            is_e1 = df["model"].str.startswith("E1_").to_numpy()
            is_pairs = (df["panel"] == "BR_pairs").to_numpy()
            if col in {"W_L", "W_I", "W_T", "mu_L_s", "mu_I_s", "mu_T_s", "status_1d", "A_minus_E1_center_s", "B_minus_E1_center_s", "A_minus_E1_oracle_s", "B_minus_E1_oracle_s"}:
                allowed = is_e1 | is_pairs
            elif col == "p_star":
                allowed = is_e1 | is_pairs | (df["status_1d"] == "no_transition_same_sign").to_numpy()
            elif col in {"E1_fixed_center_15s_MAE_s", "E1_train_B_event_15p06s_MAE_s", "E1_oracle_constant_MAE_s"}:
                allowed = is_pairs
            elif col.startswith("boot_"):
                allowed = is_e1
        elif name == "E11_robustness_summary.csv":
            allowed = (df["panel"] == "BR_pairs").to_numpy()
        elif name == "E11_station_influence_ranking.csv":
            if col == "Influence_p_star":
                allowed = (df["panel"] == "BR_pairs").to_numpy()

        unexpected = int((na_mask.to_numpy() & (~allowed)).sum())
        if unexpected > 0:
            issues.append(f"{name}.{col}: {unexpected} unexpected NaN(s)")
    return issues


def check_12_deliverables_completeness_and_integrity() -> tuple[dict[str, Any], dict[str, Any]]:
    csv_paths = (
        [E9_DIR / f for f in E9_CSVS]
        + [E10_DIR / f for f in E10_CSVS]
        + [E11_DIR / f for f in E11_CSVS]
    )
    pdf_paths = (
        [E9_DIR / f for f in E9_PDFS]
        + [E10_DIR / f for f in E10_PDFS]
        + [E11_DIR / f for f in E11_PDFS]
    )

    errors: list[str] = []
    inventory: dict[str, list[dict[str, Any]]] = {"csvs": [], "pdfs": [], "reports": [], "slurm_receipts": []}

    # 1. Check all 27 CSVs
    for p in csv_paths:
        if not p.exists():
            errors.append(f"Missing CSV: {p}")
            continue
        df = pd.read_csv(p)
        nan_issues = _audit_csv_unexpected_nans(p)
        errors.extend(nan_issues)
        inventory["csvs"].append({
            "path": str(p),
            "name": p.name,
            "experiment": p.parent.name,
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "rows": int(len(df)),
            "cols": int(len(df.columns)),
            "unexpected_nans": len(nan_issues),
        })

    # 2. Check all 10 PDFs (size > 10 KB, %PDF header, PyMuPDF 1 page, embedded fonts, no rendered NaN)
    pdf_diagnostics: list[dict[str, Any]] = []
    for p in pdf_paths:
        if not p.exists():
            errors.append(f"Missing PDF: {p}")
            continue
        size = int(p.stat().st_size)
        header = p.read_bytes()[:5]
        is_pdf_hdr = header == b"%PDF-"
        if size <= 10_240:
            errors.append(f"PDF <= 10 KB: {p.name} ({size} bytes)")
        if not is_pdf_hdr:
            errors.append(f"Invalid PDF header: {p.name}")

        doc = pymupdf.open(str(p))
        n_pages = len(doc)
        page = doc[0]
        fonts = page.get_fonts(full=True)
        font_names = sorted({f[3] for f in fonts if len(f) > 3})
        text = page.get_text("text")
        n_drawings = len(page.get_drawings())
        nan_hits = re.findall(r"\b(?:NaN|nan|-?inf)\b", text)
        doc.close()

        if n_pages != 1:
            errors.append(f"PDF page count != 1: {p.name} ({n_pages})")
        if len(fonts) == 0:
            errors.append(f"PDF has 0 embedded fonts: {p.name}")
        if len(nan_hits) > 0:
            errors.append(f"PDF contains rendered NaN/inf text: {p.name}: {nan_hits}")

        rec = {
            "path": str(p),
            "name": p.name,
            "experiment": p.parent.name,
            "bytes": size,
            "sha256": sha256_file(p),
            "valid_pdf_header": is_pdf_hdr,
            "page_count": n_pages,
            "font_count": len(fonts),
            "fonts": font_names,
            "vector_drawings_count": n_drawings,
            "rendered_nan_hits": nan_hits,
        }
        inventory["pdfs"].append(rec)
        pdf_diagnostics.append({k: rec[k] for k in ("name", "bytes", "page_count", "font_count", "vector_drawings_count", "rendered_nan_hits")})

    # 3. Check all 3 Markdown reports
    for p in REPORTS:
        if not p.exists():
            errors.append(f"Missing report: {p}")
            continue
        size = int(p.stat().st_size)
        if size < 2000:
            errors.append(f"Suspiciously small report: {p.name} ({size} bytes)")
        inventory["reports"].append({
            "path": str(p),
            "name": p.name,
            "experiment": p.parent.name,
            "bytes": size,
            "sha256": sha256_file(p),
        })

    # 4. Check all 3 SLURM receipts
    for p in SLURM_RECEIPTS:
        if not p.exists():
            errors.append(f"Missing SLURM receipt: {p}")
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        has_completed = ("COMPLETED" in txt) and ("0:0" in txt)
        if not has_completed:
            errors.append(f"SLURM receipt missing COMPLETED/0:0: {p}")
        inventory["slurm_receipts"].append({
            "path": str(p),
            "experiment": p.parent.name,
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
            "has_completed_exit_0": has_completed,
        })

    # 5. Verify frozen inputs & ESIN_Clean_EN.docx exist and are untouched
    # Compare mtime of frozen artifacts against start of E9-E11 work (or verify read-only integrity)
    frozen_audit: dict[str, dict[str, Any]] = {}
    e9_earliest_mtime = min(p.stat().st_mtime for p in csv_paths if p.exists())
    for k in (
        "ESIN_Clean_EN", "paired_ref", "BR_robustness_ref", "CRLBD_A", "CRLBD_B",
        "CEED", "PNSN", "BR", "BR_dense", "BR_pairs",
        "PhaseNet_CEED", "PhaseNet_PNSN", "E7_consistency",
        "E5_per_seed", "E5_verification",
    ):
        fp = RAW_PATHS[k]
        if not fp.exists():
            errors.append(f"Missing frozen input: {fp}")
            continue
        st = fp.stat()
        untouched = st.st_mtime < e9_earliest_mtime
        if not untouched:
            errors.append(f"Frozen input mtime >= E9-E11 output mtime: {fp}")
        entry: dict[str, Any] = {
            "path": str(fp),
            "bytes": int(st.st_size),
            "mtime_utc": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
            "predates_e9_e11_outputs": untouched,
        }
        # Hash key smaller frozen files (<25 MB)
        if st.st_size <= 25 * 1024 * 1024:
            entry["sha256"] = sha256_file(fp)
        frozen_audit[k] = entry

    # Also confirm E7_reference_consistency_check.json status is PASS & record E5_verification.json status
    e7_chk = json.loads(RAW_PATHS["E7_consistency"].read_text(encoding="utf-8"))
    if e7_chk.get("status") != "PASS":
        errors.append(f"E7_reference_consistency_check.json status={e7_chk.get('status')}")
    e5_chk = json.loads(RAW_PATHS["E5_verification"].read_text(encoding="utf-8"))

    passed = (
        len(errors) == 0
        and len(inventory["csvs"]) == 27
        and len(inventory["pdfs"]) == 10
        and len(inventory["reports"]) == 3
        and len(inventory["slurm_receipts"]) == 3
    )
    check_res = {
        "pass": bool(passed),
        "counts": {
            "csvs": len(inventory["csvs"]),
            "pdfs": len(inventory["pdfs"]),
            "reports": len(inventory["reports"]),
            "slurm_receipts": len(inventory["slurm_receipts"]),
        },
        "pdf_audit": pdf_diagnostics,
        "frozen_inputs_untouched_audit": frozen_audit,
        "e7_reference_consistency_status": e7_chk.get("status"),
        "e5_verification_status": e5_chk.get("status"),
        "e5_training_epoch1_bitwise": e5_chk.get("training_epoch1_bitwise"),
        "errors": errors,
    }
    return check_res, inventory


# =============================================================================
# Check 13: Statistical integrity audit of E9, E10, E11 Markdown reports & CSVs
# =============================================================================

def check_13_statistical_integrity_audit() -> dict[str, Any]:
    r9 = REPORTS[0].read_text(encoding="utf-8")
    r10 = REPORTS[1].read_text(encoding="utf-8")
    r11 = REPORTS[2].read_text(encoding="utf-8")

    errors: list[str] = []
    details: dict[str, Any] = {}

    # Forbidden claims (e.g., claiming Holm was re-run / expanded / adjusted to >126 tests)
    forbidden_patterns = [
        r"(?:re-?ran|updated|modified|altered|expanded)\s+the\s+(?:original\s+)?126-test\s+Holm",
        r"confirmatory\s+Holm\s+(?:re-?test|re-?run|p-?value\s+for\s+E(?:9|10|11))",
        r"new\s+confirmatory\s+hypothesis\s+test",
    ]

    for label, txt in [("E9", r9), ("E10", r10), ("E11", r11)]:
        # (a) Holm preservation (either word order)
        has_holm_preserve = bool(
            re.search(r"126-test\s+Holm.{0,120}(?:untouched|never\s+re-?run|not\s+alter|do\s+\*\*not\*\*\s+alter)", txt, re.IGNORECASE | re.DOTALL)
            or re.search(r"(?:do\s+\*\*not\*\*\s+alter|not\s+alter|untouched|never\s+re-?run).{0,120}126-test\s+Holm", txt, re.IGNORECASE | re.DOTALL)
        )
        forbidden_hits = [pat for pat in forbidden_patterns if re.search(pat, txt, re.IGNORECASE)]
        # (b) Exploratory descriptive bootstrap CIs
        has_exploratory_ci = bool(re.search(r"exploratory\s+descriptive", txt, re.IGNORECASE))
        # (c) E5 Dynamic PhaseNet integrated provenance & transparency disclosure
        has_e5_disclosure = bool(
            re.search(r"PhaseNet_dynamic", txt)
            and re.search(r"restricted_A", txt)
            and re.search(r"\[7,\s*2993\]", txt)
            and re.search(r"COMPLETE_WITH_TRAINING_REPLAY_DISCREPANCY", txt)
            and re.search(r"training_epoch1_bitwise\s*=\s*False", txt, re.IGNORECASE)
        )

        if not has_holm_preserve:
            errors.append(f"{label} report missing explicit 126-test Holm preservation statement")
        if forbidden_hits:
            errors.append(f"{label} report matched forbidden confirmatory Holm claim: {forbidden_hits}")
        if not has_exploratory_ci:
            errors.append(f"{label} report missing 'exploratory descriptive' CI labeling")
        if not has_e5_disclosure:
            errors.append(f"{label} report missing complete E5 PhaseNet_dynamic provenance/replay transparency disclosure")

        details[label] = {
            "holm_126_preservation_explicit": has_holm_preserve,
            "forbidden_holm_claims_found": forbidden_hits,
            "exploratory_descriptive_ci_labeled": has_exploratory_ci,
            "e5_dynamic_phasenet_provenance_disclosed": has_e5_disclosure,
        }

    # (d) Verify all 7 E9 questions, 4 E10 layers, 7 E11 questions explicitly answered
    e9_qs = {
        "Q1": bool(re.search(r"###\s+Q1\b", r9)),
        "Q2": bool(re.search(r"###\s+Q2\b", r9)),
        "Q3": bool(re.search(r"###\s+Q3\b", r9)),
        "Q4_Q5": bool(re.search(r"###\s+Q4\s*&\s*Q5\b", r9)),
        "Q6": bool(re.search(r"###\s+Q6\b", r9)),
        "Q7": bool(re.search(r"###\s+Q7\b", r9)),
    }
    e10_layers = {
        "Layer_1": bool(re.search(r"##\s+2\.\s+Layer\s+1\b", r10)),
        "Layer_2": bool(re.search(r"##\s+3\.\s+Layer\s+2\b", r10)),
        "Layer_3": bool(re.search(r"##\s+4\.\s+Layer\s+3\b", r10)),
        "Layer_4": bool(re.search(r"##\s+5\.\s+Layer\s+4\b", r10)),
    }
    e11_qs = {f"Q{k}": bool(re.search(rf"###\s+Q{k}\.", r11)) for k in range(1, 8)}

    for grp_name, mapping in [("E9_questions", e9_qs), ("E10_layers", e10_layers), ("E11_questions", e11_qs)]:
        details[grp_name] = mapping
        missing = [k for k, v in mapping.items() if not v]
        if missing:
            errors.append(f"Missing required sections in {grp_name}: {missing}")

    # (e) Check ci_type labels in E10 & E11 CSVs explicitly contain 'exploratory_descriptive'
    #     (with deterministic E1_* constant baselines allowed to be 'baseline_deterministic')
    ci_type_audit: dict[str, list[str]] = {}
    for p in [
        E10_DIR / "E10_all_subsets_summary.csv",
        E10_DIR / "E10_matched_interior_results.csv",
        E10_DIR / "E10_position_standardized_results.csv",
        E10_DIR / "E10_full_record_additive_decomposition.csv",
        E11_DIR / "E11_loso_fixed_grid.csv",
        E11_DIR / "E11_loso_dense_shift.csv",
        E11_DIR / "E11_loso_overlapping_pairs.csv",
        E11_DIR / "E11_individual_station_performance.csv",
    ]:
        df_c = pd.read_csv(p, usecols=["model", "ci_type"])
        vals = sorted(df_c["ci_type"].dropna().unique().tolist())
        ci_type_audit[p.name] = vals
        is_e1 = df_c["model"].astype(str).str.startswith("E1_")
        non_e1_vals = sorted(df_c.loc[~is_e1, "ci_type"].dropna().unique().tolist())
        e1_vals = sorted(df_c.loc[is_e1, "ci_type"].dropna().unique().tolist())
        for v in non_e1_vals:
            if "exploratory_descriptive" not in v:
                errors.append(f"{p.name}: non-baseline ci_type '{v}' missing 'exploratory_descriptive'")
        for v in e1_vals:
            if v != "baseline_deterministic":
                errors.append(f"{p.name}: E1 baseline ci_type '{v}' unexpected")
    details["csv_ci_type_labels"] = ci_type_audit

    # (f) Spot-check headline numbers in reports against CSVs
    e9_sum = pd.read_csv(E9_DIR / "E9_protocol_sensitivity_summary.csv").set_index(["dataset", "model"])
    e10_mod = pd.read_csv(E10_DIR / "E10_model_sensitivity_comparison.csv").set_index("model")
    e11_sum = pd.read_csv(E11_DIR / "E11_robustness_summary.csv")
    e11_sum = e11_sum[e11_sum["weighting_mode"] == "recomputed"].set_index(["panel", "model"])

    headline_checks = [
        ("E9", r9, f"{e9_sum.loc[('CEED', 'PhaseNet_static'), 'Delta_original_s']:.4f}"),
        ("E9", r9, f"{e9_sum.loc[('PNSN', 'PhaseNet_static'), 'Delta_original_s']:.4f}"),
        ("E9", r9, f"{e9_sum.loc[('BR', 'CZ40'), 'Delta_original_s']:+.4f}"),
        ("E9", r9, f"{e9_sum.loc[('BR', 'CZ40'), 'p_star'] * 100:.2f}%"),
        ("E9", r9, f"{e9_sum.loc[('BR', 'PhaseNet_dynamic'), 'Delta_original_s']:+.4f}"),
        ("E9", r9, f"{e9_sum.loc[('BR_dense', 'PhaseNet_dynamic'), 'Delta_original_s']:+.4f}"),
        ("E9", r9, f"{e9_sum.loc[('CEED', 'PhaseNet_dynamic'), 'Delta_original_s']:+.4f}"),
        ("E9", r9, f"{e9_sum.loc[('PNSN', 'PhaseNet_dynamic'), 'Delta_original_s']:+.4f}"),
        ("E10", r10, f"{e10_mod.loc['CZ40', 'I_all_s']:.4f}"),
        ("E10", r10, f"{e10_mod.loc['PhaseNet_static', 'I_all_s']:.4f}"),
        ("E10", r10, f"{e10_mod.loc['PhaseNet_dynamic', 'I_interior_s']:.4f}"),
        ("E10", r10, f"{e10_mod.loc['PhaseNet_dynamic', 'share_T'] * 100:.2f}%"),
        ("E10", r10, f"{e10_mod.loc['CZ40', 'share_T'] * 100:.2f}%"),
        ("E11", r11, f"{e11_sum.loc[('BR_fixed', 'CZ40'), 'full_Delta_s']:+.4f}"),
        ("E11", r11, f"{e11_sum.loc[('BR_fixed', 'PhaseNet_static'), 'full_Delta_s']:+.4f}"),
        ("E11", r11, f"{e11_sum.loc[('BR_fixed', 'PhaseNet_dynamic'), 'full_Delta_s']:+.4f}"),
        ("E11", r11, f"{e11_sum.loc[('BR_dense', 'PhaseNet_dynamic'), 'full_Delta_s']:+.4f}"),
        ("E11", r11, f"{e11_sum.loc[('BR_pairs', 'PhaseNet_static'), 'full_Delta_s']:+.4f}"),
        ("E11", r11, f"{e11_sum.loc[('BR_pairs', 'PhaseNet_dynamic'), 'full_Delta_s']:+.4f}"),
    ]
    headline_results = []
    for lbl, txt, token in headline_checks:
        found = (token in txt) or (token.replace("%", r"\%") in txt)
        headline_results.append({"report": lbl, "token": token, "found": found})
        if not found:
            errors.append(f"Headline CSV value '{token}' not found in {lbl} report")
    details["headline_number_fidelity"] = headline_results

    passed = len(errors) == 0
    return {
        "pass": bool(passed),
        "details": details,
        "errors": errors,
    }


# =============================================================================
# Main Orchestrator
# =============================================================================

def main() -> None:
    t0 = time.time()
    print("[VERIFY] Running 13 independent adversarial checks for ESIN E9, E10, E11...", flush=True)

    checks: dict[str, dict[str, Any]] = {}
    check_funcs = [
        ("check_01_segment_weight_sum", check_01_segment_weight_sum),
        ("check_02_br_fig4b_exact_reproduction", check_02_br_fig4b_exact_reproduction),
        ("check_03_zero_extrapolation_crlbd_a", check_03_zero_extrapolation_crlbd_a),
        ("check_04_e9_analytical_vs_grid_consistency", check_04_e9_analytical_vs_grid_consistency),
        ("check_05_e9_nonlinear_medae_q95", check_05_e9_nonlinear_medae_q95),
        ("check_06_e10_exact_record_pairing", check_06_e10_exact_record_pairing),
        ("check_07_e10_layer4_additive_identity", check_07_e10_layer4_additive_identity),
        ("check_08_e10_layer3_12bin_standardization", check_08_e10_layer3_12bin_standardization),
        ("check_09_e11_loso_zero_leakage_and_ref_match", check_09_e11_loso_zero_leakage_and_ref_match),
        ("check_10_e9_e11_shared_transition_function", check_10_e9_e11_shared_transition_function),
        ("check_11_e11_individual_station_and_ittb", check_11_e11_individual_station_and_ittb),
    ]

    for cname, fn in check_funcs:
        tc = time.time()
        res = fn()
        res["elapsed_s"] = round(time.time() - tc, 3)
        checks[cname] = res
        status = "PASS" if res["pass"] else "FAIL"
        print(f"  [{status}] {cname} ({res['elapsed_s']}s)", flush=True)
        if not res["pass"]:
            print(f"         ERRORS: {res.get('errors')}", flush=True)

    tc = time.time()
    c12, inventory = check_12_deliverables_completeness_and_integrity()
    c12["elapsed_s"] = round(time.time() - tc, 3)
    checks["check_12_deliverables_completeness_and_integrity"] = c12
    print(f"  [{'PASS' if c12['pass'] else 'FAIL'}] check_12_deliverables_completeness_and_integrity ({c12['elapsed_s']}s)", flush=True)
    if not c12["pass"]:
        print(f"         ERRORS: {c12.get('errors')}", flush=True)

    tc = time.time()
    c13 = check_13_statistical_integrity_audit()
    c13["elapsed_s"] = round(time.time() - tc, 3)
    checks["check_13_statistical_integrity_audit"] = c13
    print(f"  [{'PASS' if c13['pass'] else 'FAIL'}] check_13_statistical_integrity_audit ({c13['elapsed_s']}s)", flush=True)
    if not c13["pass"]:
        print(f"         ERRORS: {c13.get('errors')}", flush=True)

    failed = [k for k, v in checks.items() if not v["pass"]]
    passed_count = len(checks) - len(failed)
    overall_pass = len(failed) == 0

    report = {
        "schema_version": "1.0.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "verification_script": r"<ESIN_ROOT>\work\esin_e9_e11_20261220\verify_e9_e11.py",
        "overall_pass": overall_pass,
        "checks_passed": passed_count,
        "checks_total": len(checks),
        "failed_checks": failed,
        "elapsed_total_s": round(time.time() - t0, 3),
        "checks": checks,
        "file_inventory": inventory,
    }

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[VERIFY] Overall={'PASS' if overall_pass else 'FAIL'} ({passed_count}/{len(checks)}) in {report['elapsed_total_s']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
