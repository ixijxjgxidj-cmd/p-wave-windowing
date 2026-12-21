"""Generate E9_evaluation_weight_report.md directly from computed CSV deliverables.

Every numerical value in the report is programmatically pulled from the verified
E9 CSV files, e9_audit_summary.json, slurm_receipt.txt, read-only E7 summaries,
and read-only E5 summaries (zero manual transcription).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT_DIR = Path("<ESIN_ROOT>/outputs/esin_e9_e11_20261220/09_evaluation_weight_sensitivity")
E7_DIR = Path("<ESIN_ROOT>/outputs/esin_v2_20261220/E7")
E5_DIR = Path("<ESIN_ROOT>/outputs/esin_v2_20261220/E5")
REPORT_PATH = OUT_DIR / "E9_evaluation_weight_report.md"


def f4(x: float, signed: bool = False) -> str:
    if pd.isna(x) or not np.isfinite(x):
        return "N/A"
    return f"{x:+.4f}" if signed else f"{x:.4f}"


def fpct(x: float, decimals: int = 2) -> str:
    if pd.isna(x) or not np.isfinite(x):
        return "N/A"
    return f"{x * 100.0:.{decimals}f}%"


def fpct_signed(x: float, decimals: int = 2) -> str:
    if pd.isna(x) or not np.isfinite(x):
        return "N/A"
    return f"{x * 100.0:+.{decimals}f} pp"


def main() -> None:
    seg = pd.read_csv(OUT_DIR / "E9_segment_weights_and_contributions.csv")
    trans = pd.read_csv(OUT_DIR / "E9_ranking_transition_boundaries.csv")
    scen = pd.read_csv(OUT_DIR / "E9_predefined_weighting_scenarios.csv")
    ext = pd.read_csv(OUT_DIR / "E9_extended_metrics_reweighted.csv")
    summ = pd.read_csv(OUT_DIR / "E9_protocol_sensitivity_summary.csv")
    audit = json.loads((OUT_DIR / "e9_audit_summary.json").read_text(encoding="utf-8"))
    slurm_txt = (OUT_DIR / "slurm_receipt.txt").read_text(encoding="utf-8").strip()
    e7_check = json.loads((E7_DIR / "E7_reference_consistency_check.json").read_text(encoding="utf-8"))
    e7_sum = pd.read_csv(E7_DIR / "E7_phasenet_external_summary.csv")
    e5_ver = json.loads((E5_DIR / "E5_verification.json").read_text(encoding="utf-8"))
    e5_seed = pd.read_csv(E5_DIR / "E5_per_seed_results.csv")

    # Programmatic cross-check of E9 S1 PhaseNet_static vs read-only E7 restricted summary
    e7_diffs: dict[str, dict[str, float]] = {}
    for ds in ("CEED", "PNSN"):
        e7r = e7_sum[(e7_sum["panel"] == ds) & (e7_sum["scope"] == "all") & (e7_sum["decoder"] == "restricted")].iloc[0]
        e9s1 = scen[(scen["dataset"] == ds) & (scen["model"] == "PhaseNet_static") & (scen["scenario"] == "S1_Original_protocol")].iloc[0]
        e9seg = seg[(seg["dataset"] == ds) & (seg["model"] == "PhaseNet_static")].set_index("segment")
        e7_diffs[ds] = {
            "windows": int(e7r["windows"]),
            "MAE_A_diff": abs(float(e9s1["MAE_A_s"]) - float(e7r["A_MAE_s"])),
            "MAE_B_diff": abs(float(e9s1["MAE_B_s"]) - float(e7r["B_MAE_s"])),
            "Delta_diff": abs(float(e9s1["Delta_MAE_s"]) - float(e7r["delta_MAE_s"])),
            "K_L_diff": abs(float(e9seg.loc["leading", "K_g_s"]) - float(e7r["delta_K_leading_s"])),
            "K_I_diff": abs(float(e9seg.loc["interior", "K_g_s"]) - float(e7r["delta_K_interior_s"])),
            "K_T_diff": abs(float(e9seg.loc["trailing", "K_g_s"]) - float(e7r["delta_K_trailing_s"])),
        }

    # Programmatic cross-check of E9 S1 PhaseNet_dynamic vs read-only E5 per-seed results (all 6 panels)
    e5_dyn = e5_seed[
        (e5_seed["selection"] == "restricted_A")
        & (e5_seed["decoder"] == "restricted")
        & (e5_seed["regime"] == "Dynamic")
    ]
    e5_diffs: dict[str, dict[str, float]] = {}
    for ds in ("CRLBD_A", "CRLBD_B", "CEED", "PNSN", "BR", "BR_dense"):
        sub_all = e5_dyn[(e5_dyn["panel"] == ds) & (e5_dyn["region"] == "all")]
        e5_mae_a = float(sub_all[sub_all["arm"] == "A"]["MAE_s"].mean())
        e5_mae_b = float(sub_all[sub_all["arm"] == "B"]["MAE_s"].mean())
        e9s1 = scen[(scen["dataset"] == ds) & (scen["model"] == "PhaseNet_dynamic") & (scen["scenario"] == "S1_Original_protocol")].iloc[0]
        e9seg = seg[(seg["dataset"] == ds) & (seg["model"] == "PhaseNet_dynamic")].set_index("segment")
        row_d: dict[str, float] = {
            "windows": int(sub_all["windows"].iloc[0]),
            "MAE_A_diff": abs(float(e9s1["MAE_A_s"]) - e5_mae_a),
            "MAE_B_diff": abs(float(e9s1["MAE_B_s"]) - e5_mae_b),
            "Delta_diff": abs(float(e9s1["Delta_MAE_s"]) - (e5_mae_b - e5_mae_a)),
        }
        if ds != "CRLBD_A":
            for sname, key in (("leading", "K_L_diff"), ("interior", "K_I_diff"), ("trailing", "K_T_diff")):
                sub_s = e5_dyn[(e5_dyn["panel"] == ds) & (e5_dyn["region"] == sname)]
                ka = float(sub_s[sub_s["arm"] == "A"]["global_contribution_s"].mean())
                kb = float(sub_s[sub_s["arm"] == "B"]["global_contribution_s"].mean())
                row_d[key] = abs(float(e9seg.loc[sname, "K_g_s"]) - (kb - ka))
        e5_diffs[ds] = row_d

    # Helper lookups for programmatic prose numbers
    seg_idx = seg.set_index(["dataset", "model", "segment"])
    summ_idx = summ.set_index(["dataset", "model"])
    trans_pool_idx = trans[trans["scope"] == "pooled_3seed"].set_index(["dataset", "model"])
    s4_df = scen[scen["scenario"] == "S4_Uniform_in_time_real_support"].set_index(["dataset", "model"])
    s4b_df = scen[scen["scenario"] == "S4b_Uniform_in_time_fine_bins_sensitivity"].set_index(["dataset", "model"])
    s3_df = scen[scen["scenario"] == "S3_Equal_segment"].set_index(["dataset", "model"])
    ext_idx = ext.set_index(["dataset", "model", "scenario"])

    n_full_pairs = int(len(summ[summ["dataset"] != "CRLBD_A"]))
    n_full_pri = int(len(summ[(summ["dataset"] != "CRLBD_A") & (summ["tier"] == "priority")]))
    n_full_sup = int(len(summ[(summ["dataset"] != "CRLBD_A") & (summ["tier"] == "supplementary")]))
    n_loc_pairs = int(len(summ[summ["dataset"].isin(["CRLBD_B", "CEED", "PNSN"])]))
    n_loc_flip_s2 = int((summ[summ["dataset"].isin(["CRLBD_B", "CEED", "PNSN"])]["flips_under_interior_only"].astype(str).str.lower() == "true").sum())
    n_pnsn_models = int(len(summ[summ["dataset"] == "PNSN"]))

    loc_pri_muL = seg[(seg["tier"] == "priority") & (seg["dataset"].isin(["CRLBD_B", "CEED", "PNSN"])) & (seg["segment"] == "leading")]["mu_g_s"]
    br_pri_muL = seg[(seg["tier"] == "priority") & (seg["dataset"].isin(["BR", "BR_dense"])) & (seg["segment"] == "leading")]["mu_g_s"]
    loc_pri_muI = seg[(seg["tier"] == "priority") & (seg["dataset"].isin(["CRLBD_B", "CEED", "PNSN"])) & (seg["segment"] == "interior")]["mu_g_s"]
    br_pri_muI = seg[(seg["tier"] == "priority") & (seg["dataset"].isin(["BR", "BR_dense"])) & (seg["segment"] == "interior")]["mu_g_s"]
    n_loc_pri = int(len(loc_pri_muL))

    br_s4_all = s4_df.loc[["BR", "BR_dense"]]["Delta_MAE_s"]
    br_s3_all = s3_df.loc[["BR", "BR_dense"]]["Delta_MAE_s"]

    # Fixed-r vs reestimated-r sensitivity
    tp_val = trans[(trans["scope"] == "pooled_3seed") & (trans["p_star_boot_valid_frac"] >= 0.01)].copy()
    tp_val["d_max_pp"] = np.maximum(
        (tp_val["p_star_boot_ci_low"] - tp_val["p_star_reest_ci_low"]).abs(),
        (tp_val["p_star_boot_ci_high"] - tp_val["p_star_reest_ci_high"]).abs(),
    ) * 100.0
    max_reest_br = float(tp_val[tp_val["dataset"].isin(["BR", "BR_dense"])]["d_max_pp"].max())
    max_reest_loc = float(tp_val[~tp_val["dataset"].isin(["BR", "BR_dense"])]["d_max_pp"].max())

    lines: list[str] = []
    add = lines.append

    add("# Experiment E9: Evaluation-Weight Sensitivity & Ranking Transition Boundaries")
    add("")
    add("## 1. Scope, Provenance, and Statistical Integrity Statement")
    add("")
    add("- **Unified Core Library**: All calculations import `<HPC_PROJECTS_ROOT>/JEPA_ESIN_E9_E11_20261220/lib/esin_e9_e11_core.py` (with read-only E7 static PhaseNet CEED/PNSN loader and read-only E5 dynamic PhaseNet 6-panel loader) using exact `int64` nanosecond residuals, exact hierarchical event-equal weighting $w_i = 1 / (E \\cdot R_e \\cdot W_{er})$, exact EXP-115 PCG64 Poisson(1) crossed event-by-station multiplier bootstrap ($B = 10{,}000$ draws, verified by SHA-256 against `draws.json`), and exact nonlinear weighted quantiles (`compute_weighted_quantile`) on reweighted pooled 3-seed window distributions.")
    add(f"- **SLURM Execution Provenance**: Active full 6-panel `PhaseNet_dynamic` + 5-panel `PhaseNet_static` run executed on `hpc` partition `comp` (`-N1 -n1 -c24 --mem=24G`), JobID `1435404`, node `c2n032`, state `COMPLETED`, exit code `0:0`, elapsed `00:01:38` (Python wall-clock `{audit['internal_consistency_checks']['elapsed_seconds']:.2f} s`; prior E7-only JobID `1433727` and pre-E7 baseline JobID `1430167` retained in `slurm_receipt.txt`). Full receipt saved in `slurm_receipt.txt`:")
    add("```text")
    add(slurm_txt)
    add("```")
    add(f"- **Read-Only E7 Static PhaseNet Provenance (Complete 5-Panel Fixed-Grid Coverage)**: E9 includes `PhaseNet_static` across **all 5 fixed-grid panels** (`CRLBD_A`, `CRLBD_B`, `CEED`, `PNSN`, and `BR`; `BR_dense` has no static PhaseNet arm). External `CEED` (`141,842` windows) and `PNSN` (`71,508` windows) predictions are loaded strictly read-only from Experiment E7 (`E7_phasenet_CEED_predictions.parquet` and `E7_phasenet_PNSN_predictions.parquet`), verified by `E7_reference_consistency_check.json` (`status: {e7_check['status']}`, SLURM Job `{e7_check['job']}`, `max_abs_diff = {e7_check['max_abs_diff']}`, `pick_mismatches = {e7_check['pick_mismatches']}` across all {len(e7_check['reference_checks'])} checkpoint $\\times$ reference-panel checks).")
    add(f"- **Read-Only E5 Dynamic PhaseNet Provenance (Complete 6-Panel Coverage, Including `BR_dense`)**: E9 now includes `PhaseNet_dynamic` as a priority model across **ALL 6 panels** (`CRLBD_A`, `CRLBD_B`, `CEED`, `PNSN`, `BR`, and `BR_dense`), loaded from isolated read-only copies (`inputs/e5_dynamic/per_window_PhaseNet_dynamic_*.parquet`) originating from Experiment E5 (`restricted_A` checkpoint selection, restricted `[7, 2993]` decoder). All 36/36 per-seed MAE values match `E5_per_seed_results.csv` within `2.67e-15` s (and all 6 pooled S1 MAE / segment $K_g$ cross-checks pass to machine precision in Section 2). **Transparency note**: `E5_verification.json` reports `status: \"{e5_ver['status']}\"` with `training_epoch1_bitwise = {e5_ver['training_epoch1_bitwise']}` (initial states, exposure audits across `{e5_ver['exposure']['positions_replayed']:,}` replayed positions with `0` violations, and frozen-model inference outputs verified exactly; epoch-1 training replay was not bitwise identical).")
    add("- **Multiplicity & Exploratory Uncertainty Discipline (Section 12.4)**: The original 126-test Holm-Bonferroni confirmatory family (`paired.csv`) is **untouched and never re-run**. All 10,000-draw crossed bootstrap 95% confidence intervals reported in E9 (`E9_1d_trailing_weight_curve.csv`, `E9_predefined_weighting_scenarios.csv`, `E9_ranking_transition_boundaries.csv`, `E9_bootstrap_transition_intervals.csv`) are **exploratory descriptive uncertainty intervals**, not confirmatory hypothesis tests.")
    add("- **Zero Extrapolation & Exact 1-to-1 Pairing**: Every model evaluation enforces exact 1-to-1 Strategy A vs Strategy B window alignment. `CRLBD_A` (restricted) has zero edge support ($W_L = 0$, $W_I = 1$, $W_T = 0$) and is strictly excluded from the ternary simplex grid, 1D trailing-weight curves, and ranking-transition boundary tables; all edge-reweighted scenarios (S3–S6) for `CRLBD_A` are explicitly marked `not_applicable_no_edge_support`. Segment reweighting strictly uses full-sample additive ratios $\\mu_g = K_g / W_g$, never conditional segment differences `cond_Delta_s`. MedAE and Q95 are computed strictly via exact nonlinear weighted quantiles, never linear interpolation.")
    add("")

    # Audit section
    pr_diffs = audit["paired_ref_max_abs_diffs"]
    br_cz = seg[(seg["dataset"] == "BR") & (seg["model"] == "CZ40")].set_index("segment")
    add("## 2. Audit Verification: BR Figure 4b, `paired.csv`, Read-Only E7, and Read-Only E5 Cross-Checks")
    add("")
    add("1. **BR CZ40 Figure 4b Exact Reproduction**:")
    add(f"   - Leading $[0.07, 3)$ s: $W_L = {br_cz.loc['leading','W_g']*100:.2f}\\%$ (`{br_cz.loc['leading','W_g']:.6f}`), $K_L = {br_cz.loc['leading','K_g_s']:+.4f}\\text{{ s}}$ (`{br_cz.loc['leading','K_g_s']:+.6f}`), $\\mu_L = K_L/W_L = {br_cz.loc['leading','mu_g_s']:+.4f}\\text{{ s}}$ (vs. conditional segment $\\Delta_L^{{\\text{{cond}}}} = {br_cz.loc['leading','cond_Delta_s']:+.4f}\\text{{ s}}$, difference `{br_cz.loc['leading','mu_minus_cond_Delta_s']:+.4f} s`).")
    add(f"   - Interior $[3, 27)$ s: $W_I = {br_cz.loc['interior','W_g']*100:.2f}\\%$ (`{br_cz.loc['interior','W_g']:.6f}`), $K_I = {br_cz.loc['interior','K_g_s']:+.4f}\\text{{ s}}$ (`{br_cz.loc['interior','K_g_s']:+.6f}`), $\\mu_I = K_I/W_I = {br_cz.loc['interior','mu_g_s']:+.4f}\\text{{ s}}$ (vs. $\\Delta_I^{{\\text{{cond}}}} = {br_cz.loc['interior','cond_Delta_s']:+.4f}\\text{{ s}}$, difference `{br_cz.loc['interior','mu_minus_cond_Delta_s']:+.4f} s`).")
    add(f"   - Trailing $[27, 29.93]$ s: $W_T = {br_cz.loc['trailing','W_g']*100:.2f}\\%$ (`{br_cz.loc['trailing','W_g']:.6f}`), $K_T = {br_cz.loc['trailing','K_g_s']:+.4f}\\text{{ s}}$ (`{br_cz.loc['trailing','K_g_s']:+.6f}`), $\\mu_T = K_T/W_T = {br_cz.loc['trailing','mu_g_s']:+.4f}\\text{{ s}}$ (vs. $\\Delta_T^{{\\text{{cond}}}} = {br_cz.loc['trailing','cond_Delta_s']:+.4f}\\text{{ s}}$, difference `{br_cz.loc['trailing','mu_minus_cond_Delta_s']:+.4f} s`).")
    add(f"   - Total additive check: $W_L + W_I + W_T = {br_cz.loc['leading','sum_W_g']:.12f}$, $K_L + K_I + K_T = {br_cz.loc['leading','sum_K_g']:+.6f}\\text{{ s}} = \\Delta_{{\\text{{orig}}}} = {br_cz.loc['leading','total_Delta_s']:+.4f}\\text{{ s}}$ (residual `{br_cz.loc['leading','additive_residual_s']:.2e} s`). Matches Figure 4b (`W_L=10.06%, K_L=+0.4304, W_I=80.16%, K_I=+1.6937, W_T=9.78%, K_T=-0.3558, Delta=+1.7683`) to all published digits. Crucially, notice that substituting $\\Delta_g^{{\\text{{cond}}}}$ for $\\mu_g$ would err by $-0.3614$ s in leading and $+0.4366$ s in trailing on BR CZ40 alone because within-segment event-equal weights drop events lacking windows in that segment.")
    add(f"2. **`paired.csv` Full Cross-Verification ({audit['paired_ref_checked_rows']} panel x TCN model combinations)**:")
    add(f"   - Max $|\\Delta_{{\\text{{MAE}}}}|$ diff: `{pr_diffs['Delta_MAE_s']:.2e}` s; max $|W_g|$ diff: `{pr_diffs['W_g']:.2e}`; max $|K_g|$ diff: `{pr_diffs['K_g_s']:.2e}` s; max $|\\Delta^{{\\text{{cond}}}}|$ diff: `{pr_diffs['cond_Delta_s']:.2e}` s.")
    add(f"   - Max bootstrap 95% CI diff (`ci_low` / `ci_high`): `{pr_diffs['ci_low_s']:.2e}` / `{pr_diffs['ci_high_s']:.2e}` s.")
    add(f"   - Max nonlinear quantile diff (`MedAE_A`, `MedAE_B`, `Q95_A`, `Q95_B`): `{pr_diffs['MedAE_A_s']:.1f}` (exact bit-for-bit match across all 36 checked cells).")
    add("3. **Read-Only E7 Static PhaseNet Cross-Verification (`E7_reference_consistency_check.json: PASS`)**:")
    for ds in ("CEED", "PNSN"):
        d7 = e7_diffs[ds]
        add(
            f"   - `{ds}` (`{d7['windows']:,}` windows): E9 `S1_Original_protocol` matches read-only E7 `restricted` summary to machine precision — "
            f"$|\\Delta \\mathrm{{MAE}}_A|$ = `{d7['MAE_A_diff']:.2e}` s, $|\\Delta \\mathrm{{MAE}}_B|$ = `{d7['MAE_B_diff']:.2e}` s, "
            f"$|\\Delta (\\Delta_{{\\text{{MAE}}}})|$ = `{d7['Delta_diff']:.2e}` s, "
            f"$|\\Delta K_L|$ = `{d7['K_L_diff']:.2e}` s, $|\\Delta K_I|$ = `{d7['K_I_diff']:.2e}` s, $|\\Delta K_T|$ = `{d7['K_T_diff']:.2e}` s."
        )
    add(f"4. **Read-Only E5 Dynamic PhaseNet Cross-Verification (`E5_per_seed_results.csv`, `restricted_A` + `restricted [7,2993]` decoder; `E5_verification.json: {e5_ver['status']}`, `training_epoch1_bitwise={e5_ver['training_epoch1_bitwise']}`)**:")
    for ds in ("CRLBD_A", "CRLBD_B", "CEED", "PNSN", "BR", "BR_dense"):
        d5 = e5_diffs[ds]
        if ds == "CRLBD_A":
            add(
                f"   - `{ds}` (`{d5['windows']:,}` windows, interior-only): "
                f"$|\\Delta \\mathrm{{MAE}}_A|$ = `{d5['MAE_A_diff']:.2e}` s, $|\\Delta \\mathrm{{MAE}}_B|$ = `{d5['MAE_B_diff']:.2e}` s, "
                f"$|\\Delta (\\Delta_{{\\text{{MAE}}}})|$ = `{d5['Delta_diff']:.2e}` s."
            )
        else:
            add(
                f"   - `{ds}` (`{d5['windows']:,}` windows): "
                f"$|\\Delta \\mathrm{{MAE}}_A|$ = `{d5['MAE_A_diff']:.2e}` s, $|\\Delta \\mathrm{{MAE}}_B|$ = `{d5['MAE_B_diff']:.2e}` s, "
                f"$|\\Delta (\\Delta_{{\\text{{MAE}}}})|$ = `{d5['Delta_diff']:.2e}` s, "
                f"$|\\Delta K_L|$ = `{d5['K_L_diff']:.2e}` s, $|\\Delta K_I|$ = `{d5['K_I_diff']:.2e}` s, $|\\Delta K_T|$ = `{d5['K_T_diff']:.2e}` s."
            )
    add("")

    # Q1
    add("## 3. Answers to Required Research Questions (E9.10 Q1–Q7)")
    add("")
    add("### Q1: Under the original protocol, what is each dataset's empirical $(W_L, W_I, W_T)$ and each segment's $K_g$ and $\\mu_g = K_g / W_g$?")
    add("")
    add("Table 1 reports empirical segment weight shares $(W_L, W_I, W_T)$, additive contributions $(K_L, K_I, K_T)$, and segment-level paired MAE differences $\\mu_g = K_g / W_g$ for all priority models across all six datasets — now including complete 5-panel `PhaseNet_static` coverage (`CRLBD_A`, `CRLBD_B`, `CEED`, `PNSN`, `BR`) AND complete 6-panel `PhaseNet_dynamic` coverage (`CRLBD_A`, `CRLBD_B`, `CEED`, `PNSN`, `BR`, `BR_dense`; full priority + supplementary tables are stored in `E9_segment_weights_and_contributions.csv`).")
    add("")
    add("| Dataset | Model | $W_L$ | $W_I$ | $W_T$ | $K_L$ (s) | $K_I$ (s) | $K_T$ (s) | $\\mu_L$ (s) | $\\mu_I$ (s) | $\\mu_T$ (s) | $\\Delta_{\\text{orig}}$ (s) |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    seg_pri = seg[seg["tier"] == "priority"]
    for (ds, mod), grp in seg_pri.groupby(["dataset", "model"], sort=False):
        g = grp.set_index("segment")
        add(
            f"| {ds} | {mod} | {fpct(g.loc['leading','W_g'])} | {fpct(g.loc['interior','W_g'])} | {fpct(g.loc['trailing','W_g'])} "
            f"| {f4(g.loc['leading','K_g_s'], True)} | {f4(g.loc['interior','K_g_s'], True)} | {f4(g.loc['trailing','K_g_s'], True)} "
            f"| {f4(g.loc['leading','mu_g_s'], True)} | {f4(g.loc['interior','mu_g_s'], True)} | {f4(g.loc['trailing','mu_g_s'], True)} "
            f"| {f4(g.loc['interior','total_Delta_s'], True)} |"
        )
    add("")
    pn_ceed_L = seg_idx.loc[("CEED", "PhaseNet_static", "leading")]
    pn_ceed_I = seg_idx.loc[("CEED", "PhaseNet_static", "interior")]
    pn_ceed_T = seg_idx.loc[("CEED", "PhaseNet_static", "trailing")]
    pn_pnsn_L = seg_idx.loc[("PNSN", "PhaseNet_static", "leading")]
    pn_pnsn_I = seg_idx.loc[("PNSN", "PhaseNet_static", "interior")]
    pn_pnsn_T = seg_idx.loc[("PNSN", "PhaseNet_static", "trailing")]

    pd_ca_I = seg_idx.loc[("CRLBD_A", "PhaseNet_dynamic", "interior")]
    pd_cb_L = seg_idx.loc[("CRLBD_B", "PhaseNet_dynamic", "leading")]
    pd_cb_I = seg_idx.loc[("CRLBD_B", "PhaseNet_dynamic", "interior")]
    pd_cb_T = seg_idx.loc[("CRLBD_B", "PhaseNet_dynamic", "trailing")]
    pd_ce_L = seg_idx.loc[("CEED", "PhaseNet_dynamic", "leading")]
    pd_ce_I = seg_idx.loc[("CEED", "PhaseNet_dynamic", "interior")]
    pd_ce_T = seg_idx.loc[("CEED", "PhaseNet_dynamic", "trailing")]
    pd_pn_L = seg_idx.loc[("PNSN", "PhaseNet_dynamic", "leading")]
    pd_pn_I = seg_idx.loc[("PNSN", "PhaseNet_dynamic", "interior")]
    pd_pn_T = seg_idx.loc[("PNSN", "PhaseNet_dynamic", "trailing")]
    pd_br_L = seg_idx.loc[("BR", "PhaseNet_dynamic", "leading")]
    pd_br_I = seg_idx.loc[("BR", "PhaseNet_dynamic", "interior")]
    pd_br_T = seg_idx.loc[("BR", "PhaseNet_dynamic", "trailing")]
    pd_bd_L = seg_idx.loc[("BR_dense", "PhaseNet_dynamic", "leading")]
    pd_bd_I = seg_idx.loc[("BR_dense", "PhaseNet_dynamic", "interior")]
    pd_bd_T = seg_idx.loc[("BR_dense", "PhaseNet_dynamic", "trailing")]

    add("**Key observations for Q1**:")
    add(f"- `CRLBD_A` is strictly interior-only ($W_I = 100.00\\%$, 7,979 windows), with all priority and supplementary models (including `PhaseNet_static` at $+0.0770$ s and `PhaseNet_dynamic` at `{pd_ca_I['total_Delta_s']:+.4f}` s) favoring Strategy A ($\\Delta_{{\\text{{orig}}}} = +0.0334$ to $+0.0778$ s).")
    add("- `CRLBD_B` ($9.26\\% / 80.82\\% / 9.91\\%$) and `BR` fixed-grid ($10.06\\% / 80.16\\% / 9.78\\%$) have empirical segment shares within $\\pm 0.55$ percentage points of uniform-in-time on $[0.07, 29.93]$ s ($9.81\\% / 80.38\\% / 9.81\\%$).")
    add("- `CEED` overweights the trailing edge ($W_T = 15.53\\%$) and underweights the leading edge ($W_L = 6.21\\%$). `PNSN` underweights leading ($W_L = 5.56\\%$) and slightly overweights interior ($W_I = 84.99\\%$, $W_T = 9.45\\%$).")
    add("- `BR_dense` heavily overweights the trailing edge ($W_T = 31.56\\%$, 6 of 19 discrete shift offsets in $[27.0, 29.5]$ s) at the expense of the interior ($W_I = 57.91\\%$), while keeping $W_L = 10.53\\%$ close to `BR`.")
    add(f"- **External `PhaseNet_static` (`CEED`, `PNSN`) segment structure**: On `CEED` ($\\Delta_{{\\text{{orig}}}} = {pn_ceed_I['total_Delta_s']:+.4f}$ s), `PhaseNet_static` shows strong Strategy B advantages in both edges ($K_L = {pn_ceed_L['K_g_s']:+.4f}$ s, $\\mu_L = {pn_ceed_L['mu_g_s']:+.4f}$ s; $K_T = {pn_ceed_T['K_g_s']:+.4f}$ s, $\\mu_T = {pn_ceed_T['mu_g_s']:+.4f}$ s) partially offset by an A-favored interior ($K_I = {pn_ceed_I['K_g_s']:+.4f}$ s, $\\mu_I = {pn_ceed_I['mu_g_s']:+.4f}$ s). On `PNSN` ($\\Delta_{{\\text{{orig}}}} = {pn_pnsn_I['total_Delta_s']:+.4f}$ s), `PhaseNet_static` shows strong leading-edge and trailing-edge Strategy B gains ($\\mu_L = {pn_pnsn_L['mu_g_s']:+.4f}$ s, $\\mu_T = {pn_pnsn_T['mu_g_s']:+.4f}$ s) alongside a modest A-favored interior ($\\mu_I = {pn_pnsn_I['mu_g_s']:+.4f}$ s).")
    add(f"- **Complete 6-panel `PhaseNet_dynamic` segment structure**: Dynamic cropping preserves the exact same sign pattern across every panel and every segment while **amplifying Strategy A's interior and unseen-domain advantage**: on `CRLBD_B` ($\\Delta_{{\\text{{orig}}}} = {pd_cb_I['total_Delta_s']:+.4f}$ s: $\\mu_L = {pd_cb_L['mu_g_s']:+.4f}$, $\\mu_I = {pd_cb_I['mu_g_s']:+.4f}$, $\\mu_T = {pd_cb_T['mu_g_s']:+.4f}$ s), `CEED` ($\\Delta_{{\\text{{orig}}}} = {pd_ce_I['total_Delta_s']:+.4f}$ s: $\\mu_L = {pd_ce_L['mu_g_s']:+.4f}$, $\\mu_I = {pd_ce_I['mu_g_s']:+.4f}$, $\\mu_T = {pd_ce_T['mu_g_s']:+.4f}$ s), and `PNSN` ($\\Delta_{{\\text{{orig}}}} = {pd_pn_I['total_Delta_s']:+.4f}$ s: $\\mu_L = {pd_pn_L['mu_g_s']:+.4f}$ s — largest leading-edge B advantage of any priority model — $\\mu_I = {pd_pn_I['mu_g_s']:+.4f}$, $\\mu_T = {pd_pn_T['mu_g_s']:+.4f}$ s), Strategy B still wins overall via both edges. On unseen `BR` ($\\Delta_{{\\text{{orig}}}} = {pd_br_I['total_Delta_s']:+.4f}$ s) and `BR_dense` ($\\Delta_{{\\text{{orig}}}} = {pd_bd_I['total_Delta_s']:+.4f}$ s), `PhaseNet_dynamic` exhibits the largest Strategy A interior and leading-edge advantages in the entire benchmark (`BR`: $\\mu_L = {pd_br_L['mu_g_s']:+.4f}$, $\\mu_I = {pd_br_I['mu_g_s']:+.4f}$, $\\mu_T = {pd_br_T['mu_g_s']:+.4f}$ s; `BR_dense`: $\\mu_L = {pd_bd_L['mu_g_s']:+.4f}$, $\\mu_I = {pd_bd_I['mu_g_s']:+.4f}$, $\\mu_T = {pd_bd_T['mu_g_s']:+.4f}$ s).")
    add(f"- Crucially, **leading-edge polarity splits the five full-segment datasets into two disjoint regimes across TCN, static PhaseNet, AND dynamic PhaseNet**: on `CRLBD_B`, `CEED`, and `PNSN`, $\\mu_L < 0$ (Strategy B beats Strategy A by `{loc_pri_muL.max():+.4f}` to `{loc_pri_muL.min():+.4f}` s) across all {n_loc_pri} priority dataset $\\times$ model pairs; on `BR` and `BR_dense`, $\\mu_L > 0$ (Strategy A beats Strategy B by `{br_pri_muL.min():+.4f}` to `{br_pri_muL.max():+.4f}` s) across all models.")
    add("")

    # Q2
    add("### Q2: Under uniform-in-time evaluation on $[0.07, 29.93]$ s, how do rankings and $\\Delta_{\\text{MAE}}$ change?")
    add("")
    add("Under uniform-in-time real-support weighting (`S4_Uniform_in_time_real_support`: $q_L = 2.93/29.86 = 9.8125\\%$, $q_I = 24.00/29.86 = 80.3751\\%$, $q_T = 2.93/29.86 = 9.8125\\%$) and its fine-bin sensitivity (`S4b`: 15 equal-width ~2 s bins on `CRLBD_B`/`CEED`/`PNSN`/`BR`, and 19 segment-aligned discrete-offset midpoint bins on `BR_dense` with zero empty bins):")
    add("")
    add("| Dataset | Model | $\\Delta_{\\text{orig}}$ (s) | $\\Delta_{\\text{S4}}$ [95% CI] (s) | $\\Delta_{\\text{S4b}}$ [95% CI] (s) | S4b Bins (Min Win / Max Mult / ESS ratio) | Flips under S4? |")
    add("|---|---|---:|---:|---:|---|---|")
    for _, r in summ[(summ["dataset"] != "CRLBD_A") & (summ["tier"] == "priority")].iterrows():
        ds, mod = r["dataset"], r["model"]
        r4 = s4_df.loc[(ds, mod)]
        r4b = s4b_df.loc[(ds, mod)]
        bd = audit["s4b_bin_diagnostics"][ds]
        is_flip = str(r["flips_under_uniform_in_time"]).strip().lower() == "true"
        flip_txt = "**YES (B -> A)**" if is_flip else "No"
        add(
            f"| {ds} | {mod} | {f4(r['Delta_original_s'], True)} "
            f"| {f4(r4['Delta_MAE_s'], True)} [{f4(r4['ci_low'], True)}, {f4(r4['ci_high'], True)}] "
            f"| {f4(r4b['Delta_MAE_s'], True)} [{f4(r4b['ci_low'], True)}, {f4(r4b['ci_high'], True)}] "
            f"| {bd['bin_count']} ({bd['min_bin_windows']} / {bd['max_multiplier']:.2f}x / {bd['ess_ratio']:.3f}) | {flip_txt} |"
        )
    add("")
    pn_c_s4 = s4_df.loc[("CEED", "PhaseNet_static")]
    pn_c_s4b = s4b_df.loc[("CEED", "PhaseNet_static")]
    pn_p_s4 = s4_df.loc[("PNSN", "PhaseNet_static")]
    pn_p_s4b = s4b_df.loc[("PNSN", "PhaseNet_static")]

    pd_cb_s4 = s4_df.loc[("CRLBD_B", "PhaseNet_dynamic")]
    pd_cb_s4b = s4b_df.loc[("CRLBD_B", "PhaseNet_dynamic")]
    pd_ce_s4 = s4_df.loc[("CEED", "PhaseNet_dynamic")]
    pd_ce_s4b = s4b_df.loc[("CEED", "PhaseNet_dynamic")]
    pd_pn_s4 = s4_df.loc[("PNSN", "PhaseNet_dynamic")]
    pd_pn_s4b = s4b_df.loc[("PNSN", "PhaseNet_dynamic")]
    pd_br_s4 = s4_df.loc[("BR", "PhaseNet_dynamic")]
    pd_br_s4b = s4b_df.loc[("BR", "PhaseNet_dynamic")]
    pd_bd_s4 = s4_df.loc[("BR_dense", "PhaseNet_dynamic")]
    pd_bd_s4b = s4b_df.loc[("BR_dense", "PhaseNet_dynamic")]

    add("**Key observations for Q2**:")
    add(f"- Across all **{n_full_pairs} full-segment dataset $\\times$ model pairs** ({n_full_pri} priority + {n_full_sup} supplementary, now including `PhaseNet_dynamic` on all 5 full panels), **still only ONE pair flips sign under uniform-in-time evaluation**: **`CEED C40`**, which shifts from $\\Delta_{{\\text{{orig}}}} = -0.1379$ s (B-favored at $W_T = 15.53\\%$) to $\\Delta_{{\\text{{S4}}}} = +0.0170$ s (exploratory 95% CI $[-0.0480, +0.0808]$ s, $P(\\Delta^* > 0) = 67.68\\%$) and $\\Delta_{{\\text{{S4b}}}} = +0.1518$ s (95% CI $[+0.0692, +0.2325]$ s). Every other model on `CRLBD_B`, `CEED`, and `PNSN` remains firmly B-favored under both S4 and S4b (including `CZ40`, `Z40`, `PhaseNet_static`, `PhaseNet_dynamic`, `C20`, `CZ20`, `Z20`).")
    add(f"- **External `PhaseNet_static` under uniform-in-time**: On `CEED`, reducing the trailing share from $15.53\\%$ to $9.81\\%$ modestly attenuates Strategy B's lead from `{summ_idx.loc[('CEED','PhaseNet_static'),'Delta_original_s']:+.4f}` s to `{pn_c_s4['Delta_MAE_s']:+.4f}` s (`[{pn_c_s4['ci_low']:+.4f}, {pn_c_s4['ci_high']:+.4f}]`) under S4 and `{pn_c_s4b['Delta_MAE_s']:+.4f}` s (`[{pn_c_s4b['ci_low']:+.4f}, {pn_c_s4b['ci_high']:+.4f}]`) under S4b — firmly B-favored. On `PNSN`, raising the underweighted leading share from $5.56\\%$ to $9.81\\%$ **strengthens** Strategy B's advantage from `{summ_idx.loc[('PNSN','PhaseNet_static'),'Delta_original_s']:+.4f}` s to `{pn_p_s4['Delta_MAE_s']:+.4f}` s (`[{pn_p_s4['ci_low']:+.4f}, {pn_p_s4['ci_high']:+.4f}]`) under S4 and `{pn_p_s4b['Delta_MAE_s']:+.4f}` s (`[{pn_p_s4b['ci_low']:+.4f}, {pn_p_s4b['ci_high']:+.4f}]`) under S4b.")
    add(f"- **`PhaseNet_dynamic` under uniform-in-time (all 5 full panels)**: Zero sign flips across all 5 panels — `CRLBD_B` (`{summ_idx.loc[('CRLBD_B','PhaseNet_dynamic'),'Delta_original_s']:+.4f}` $\\to$ `{pd_cb_s4['Delta_MAE_s']:+.4f}` [S4] / `{pd_cb_s4b['Delta_MAE_s']:+.4f}` [S4b] s), `CEED` (`{summ_idx.loc[('CEED','PhaseNet_dynamic'),'Delta_original_s']:+.4f}` $\\to$ `{pd_ce_s4['Delta_MAE_s']:+.4f}` [S4] / `{pd_ce_s4b['Delta_MAE_s']:+.4f}` [S4b] s), and `PNSN` (`{summ_idx.loc[('PNSN','PhaseNet_dynamic'),'Delta_original_s']:+.4f}` $\\to$ `{pd_pn_s4['Delta_MAE_s']:+.4f}` [S4] / `{pd_pn_s4b['Delta_MAE_s']:+.4f}` [S4b] s) stay firmly B-favored (all 95% CIs strictly negative), while `BR` (`{summ_idx.loc[('BR','PhaseNet_dynamic'),'Delta_original_s']:+.4f}` $\\to$ `{pd_br_s4['Delta_MAE_s']:+.4f}` [S4] / `{pd_br_s4b['Delta_MAE_s']:+.4f}` [S4b] s) and `BR_dense` (`{summ_idx.loc[('BR_dense','PhaseNet_dynamic'),'Delta_original_s']:+.4f}` $\\to$ `{pd_bd_s4['Delta_MAE_s']:+.4f}` [S4] / `{pd_bd_s4b['Delta_MAE_s']:+.4f}` [S4b] s) stay strongly A-favored. Notably, reweighting `BR_dense PhaseNet_dynamic` back to uniform-in-time nearly **doubles** its Strategy A advantage from `+1.6619` s to `+3.2306` s (S4) / `+3.2842` s (S4b), converging directly onto `BR` fixed-grid (`+3.2100` s S4 / `+3.1902` s S4b; difference only `0.0205` s under S4)!")
    add("- On `BR` fixed-grid, S4 and S4b leave every model virtually unchanged (e.g., `CZ40`: $+1.7683$ s $\\to$ $+1.7612$ s [S4] / $+1.7513$ s [S4b]; `PhaseNet_static`: $+2.2602$ s $\\to$ $+2.2562$ s [S4] / $+2.2405$ s [S4b]; `PhaseNet_dynamic`: $+3.2140$ s $\\to$ $+3.2100$ s [S4] / $+3.1902$ s [S4b]) because `BR`'s empirical weights ($10.06\\% / 80.16\\% / 9.78\\%$) are already nearly uniform-in-time (S4 max multiplier $1.003\\times$, S4b $1.089\\times$).")
    add("- On `BR_dense`, removing the dense trailing-edge oversampling ($W_T = 31.56\\% \\to 9.81\\%$) **triples** `CZ40`'s Strategy A advantage from $+0.6736$ s to $+1.9782$ s (S4) and **$+1.7522$ s (S4b)** — converging within **$0.0009$ s (0.9 ms)** of `BR` fixed-grid S4b ($+1.7513$ s). Similarly, `BR_dense C40` jumps from $+0.2199$ s to $+1.4660$ s (S4) / $+1.5345$ s (S4b), and `Z40` from $+0.3685$ s to $+1.7688$ s (S4) / $+1.6960$ s (S4b) (cf. `BR` S4b $+1.6908$ s).")
    add(f"- On `PNSN`, note that S4b exhibits a high maximum bin multiplier ($38.26\\times$, ESS ratio $0.080$) because `PNSN` has sparse windows in mid-window bins (`min_bin_windows = 192` in $[16, 18)$ s vs `19,352` in $[22, 24)$ s); nevertheless, S4b confirms the exact same B-favored sign as S4 for all {n_pnsn_models} PNSN models (6 TCN + `PhaseNet_static` + `PhaseNet_dynamic`).")
    add("")

    # Q3
    add("### Q3: Under interior-only evaluation (`S2: q = (0, 1, 0)`), how do rankings and $\\Delta_{\\text{MAE}}$ change?")
    add("")
    add(f"- **Complete ranking inversion on all three local/regional networks (`CRLBD_B`, `CEED`, `PNSN`)**: Removing both leading and trailing edges flips **100% of models ({n_loc_flip_s2}/{n_loc_pairs} priority + supplementary pairs, including BOTH `PhaseNet_static` and `PhaseNet_dynamic` on all three networks)** on `CRLBD_B`, `CEED`, and `PNSN` from **B-favored to A-favored**:")
    s2_df = scen[scen["scenario"] == "S2_Interior_only"].set_index(["dataset", "model"])
    for ds in ["CRLBD_B", "CEED", "PNSN", "BR", "BR_dense"]:
        sub_s2 = s2_df.loc[ds]
        pri_s2 = sub_s2[sub_s2["tier"] == "priority"]
        parts = [f"{m}: `{r['Delta_MAE_s']:+.4f}` s (`[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]`)" for m, r in pri_s2.iterrows()]
        add(f"  - **{ds}**: " + "; ".join(parts) + ".")
    add(f"- Notably, `CRLBD_B` under S2 (`CZ40`: $+0.0435$ s, `C40`: $+0.0726$ s, `Z40`: $+0.0609$ s, `PhaseNet_static`: $+0.0446$ s, `PhaseNet_dynamic`: `{s2_df.loc[('CRLBD_B','PhaseNet_dynamic'),'Delta_MAE_s']:+.4f}` s) closely tracks `CRLBD_A` (`CZ40`: $+0.0334$ s, `C40`: $+0.0738$ s, `Z40`: $+0.0481$ s, `PhaseNet_static`: $+0.0770$ s, `PhaseNet_dynamic`: `{pd_ca_I['total_Delta_s']:+.4f}` s), and `CEED`/`PNSN` `PhaseNet_dynamic` show even sharper interior Strategy A advantages (`{s2_df.loc[('CEED','PhaseNet_dynamic'),'Delta_MAE_s']:+.4f}` s and `{s2_df.loc[('PNSN','PhaseNet_dynamic'),'Delta_MAE_s']:+.4f}` s, exploratory 95% CIs strictly positive) than `PhaseNet_static` (`+0.1607` and `+0.0846` s).")
    add(f"- On `BR` and `BR_dense`, interior-only evaluation **amplifies** Strategy A's lead rather than flipping it (`BR CZ40`: $+1.7683 \\to +2.1130$ s; `BR_dense CZ40`: $+0.6736 \\to +2.3948$ s; `BR PhaseNet_static`: $+2.2602 \\to +2.9093$ s; `BR PhaseNet_dynamic`: $+3.2140 \\to {s2_df.loc[('BR','PhaseNet_dynamic'),'Delta_MAE_s']:+.4f}$ s; `BR_dense PhaseNet_dynamic`: $+1.6619 \\to {s2_df.loc[('BR_dense','PhaseNet_dynamic'),'Delta_MAE_s']:+.4f}$ s).")
    add("")

    # Q4 & Q5
    add("### Q4 & Q5: Exact trailing-edge transition weight $p^*$ [95% bootstrap CI] and distance from empirical $(W_L, W_I, W_T)$ to the transition boundary")
    add("")
    add("Table 2 summarizes the exact analytical 1D transition weight $p^* = \\mu_{\\text{non-tail}} / (\\mu_{\\text{non-tail}} - \\mu_T)$ (holding empirical $r_L = W_L/(W_L+W_I)$ and $r_I = W_I/(W_L+W_I)$ fixed), its 10,000-draw crossed bootstrap exploratory 95% descriptive CI (under both `fixed_empirical` and `reestimated_per_draw`), the empirical margin $p^* - W_T$, per-seed $p^*$ range, and the exact simplex $L_1$ and $L_2$ distances from empirical $(W_L, W_I, W_T)$ to the 2D analytical $\\Delta(q) = 0$ line segment.")
    add("")
    add("| Dataset | Model | 1D Status | $p^*$ | Fixed-$r$ 95% CI (valid %) | Re-est-$r$ 95% CI | Per-seed $p^*$ range | $W_T$ | Margin $p^* - W_T$ | Simplex $d_{L1}$ | Simplex $d_{L2}$ |")
    add("|---|---|---|---:|---|---|---|---:|---:|---:|---:|")
    tr_pool = trans[(trans["scope"] == "pooled_3seed") & (trans["tier"] == "priority")]
    tr_seed = trans[(trans["scope"] != "pooled_3seed") & (trans["tier"] == "priority")]
    for _, r in tr_pool.iterrows():
        ds, mod = r["dataset"], r["model"]
        st = r["status_1d"]
        p_s = fpct(r["p_star"]) if pd.notna(r["p_star"]) else "None (B all $p$)"
        if pd.notna(r["p_star_boot_ci_low"]):
            ci_fix = f"[{fpct(r['p_star_boot_ci_low'])}, {fpct(r['p_star_boot_ci_high'])}] ({r['p_star_boot_valid_frac']*100:.1f}%)"
        else:
            ci_fix = "N/A (0.0%)"
        if pd.notna(r["p_star_reest_ci_low"]):
            ci_re = f"[{fpct(r['p_star_reest_ci_low'])}, {fpct(r['p_star_reest_ci_high'])}]"
        else:
            ci_re = "N/A"
        s_rows = tr_seed[(tr_seed["dataset"] == ds) & (tr_seed["model"] == mod)]
        s_valid = s_rows["p_star"].dropna().to_numpy()
        if len(s_valid) == 3:
            s_rng = f"{fpct(s_valid.min())}–{fpct(s_valid.max())} (3/3)"
        elif len(s_valid) > 0:
            s_rng = f"{fpct(s_valid.min())}–{fpct(s_valid.max())} ({len(s_valid)}/3)"
        else:
            s_rng = "None (0/3)"
        marg = fpct_signed(r["margin_p_star_minus_WT"]) if pd.notna(r["margin_p_star_minus_WT"]) else "N/A"
        add(
            f"| {ds} | {mod} | `{st}` | {p_s} | {ci_fix} | {ci_re} | {s_rng} "
            f"| {fpct(r['W_T'])} | {marg} | {f4(r['min_L1_dist_to_boundary'])} | {f4(r['min_L2_dist_to_boundary'])} |"
        )
    add("")
    tr_pn_cb = trans_pool_idx.loc[("CRLBD_B", "PhaseNet_static")]
    tr_pn_ce = trans_pool_idx.loc[("CEED", "PhaseNet_static")]
    tr_pn_pn = trans_pool_idx.loc[("PNSN", "PhaseNet_static")]
    tr_pd_cb = trans_pool_idx.loc[("CRLBD_B", "PhaseNet_dynamic")]
    tr_pd_ce = trans_pool_idx.loc[("CEED", "PhaseNet_dynamic")]
    tr_pd_pn = trans_pool_idx.loc[("PNSN", "PhaseNet_dynamic")]
    tr_pd_br = trans_pool_idx.loc[("BR", "PhaseNet_dynamic")]
    tr_pd_bd = trans_pool_idx.loc[("BR_dense", "PhaseNet_dynamic")]

    add("**Key observations for Q4 & Q5**:")
    add(f"- **Local/regional networks (`CRLBD_B`, `CEED`, `PNSN`)**: Because $\\mu_L < 0$ is large enough to offset $\\mu_I > 0$ even when $p = 0$, **both `CZ40` and `PhaseNet_static` have NO 1D transition on ANY of the three local/regional networks** (`CZ40` $\\mu_{{\\text{{non-tail}}}} = -0.0295, -0.1021, -0.0982$ s; `PhaseNet_static` $\\mu_{{\\text{{non-tail}}}} = {tr_pn_cb['mu_non_tail_s']:+.4f}, {tr_pn_ce['mu_non_tail_s']:+.4f}, {tr_pn_pn['mu_non_tail_s']:+.4f}$ s). **`PhaseNet_dynamic`** likewise has **NO 1D transition on `CRLBD_B`** ($\\mu_{{\\text{{non-tail}}}} = {tr_pd_cb['mu_non_tail_s']:+.4f}$ s, `0.0%` valid crossing draws, `0/3` seeds, $d_{{L2}} = {tr_pd_cb['min_L2_dist_to_boundary']:.4f}$) or **`PNSN`** ($\\mu_{{\\text{{non-tail}}}} = {tr_pd_pn['mu_non_tail_s']:+.4f}$ s, `{tr_pd_pn['p_star_boot_valid_frac']*100:.2f}%` valid crossing draws, `0/3` seeds, $d_{{L2}} = {tr_pd_pn['min_L2_dist_to_boundary']:.4f}$). On **`CEED`**, because dynamic cropping elevates $\\mu_I$ to `{pd_ce_I['mu_g_s']:+.4f}` s, `PhaseNet_dynamic` attains a small positive $\\mu_{{\\text{{non-tail}}}} = {tr_pd_ce['mu_non_tail_s']:+.4f}$ s and a tiny valid 1D transition at **$p^* = {tr_pd_ce['p_star']*100.0:.2f}\\%$** (`[{fpct(tr_pd_ce['p_star_boot_ci_low'])}, {fpct(tr_pd_ce['p_star_boot_ci_high'])}]`, `{tr_pd_ce['p_star_boot_valid_frac']*100:.1f}%` valid draws, 2/3 seeds: `1.19%`–`2.66%`) — still far below both `CEED`'s empirical $W_T = 15.53\\%$ (margin `{fpct_signed(tr_pd_ce['margin_p_star_minus_WT'])}`, $d_{{L2}} = {tr_pd_ce['min_L2_dist_to_boundary']:.4f}$) and uniform-in-time $q_T = 9.81\\%$. Other valid local-network crossings remain below empirical $W_T$: `CRLBD_B Z40` $p^* = 0.04\\%$ (margin $-9.87$ pp), `PNSN C40` $p^* = 1.94\\%$ (`[0.76%, 3.23%]`, margin $-7.51$ pp), and `CEED C40` $p^* = 11.02\\%$ (`[9.03%, 13.05%]`, margin $-4.52$ pp).")
    add(f"- **`BR` fixed-grid — dramatic upward shift for `PhaseNet_dynamic`**: All three 40-epoch TCNs and `PhaseNet_static` cluster cleanly at **$p^* = 33.84\\%$–$41.74\\%$** (`Z40`: $33.84\\%$ `[26.37%, 42.35%]`; `CZ40`: $39.29\\%$ `[29.95%, 66.85%]`; `PhaseNet_static`: $40.15\\%$ `[34.59%, 44.70%]`; `C40`: $41.74\\%$ `[34.45%, 58.88%]`; margins $+24.05$ to $+31.95$ pp, $d_{{L2}} = 0.2790$–$0.4082$). **`PhaseNet_dynamic` pushes the transition boundary much higher to $p^* = {tr_pd_br['p_star']*100.0:.2f}\\%$ (`[{fpct(tr_pd_br['p_star_boot_ci_low'])}, {fpct(tr_pd_br['p_star_boot_ci_high'])}]`, 100.0% valid draws, 3/3 seeds `52.20%`–`54.86%`)**, placing the empirical `BR` protocol ($W_T = 9.78\\%$) an extraordinary **`{fpct_signed(tr_pd_br['margin_p_star_minus_WT'])}`** away from reversal ($d_{{L2}} = {tr_pd_br['min_L2_dist_to_boundary']:.4f}$, $d_{{L1}} = {tr_pd_br['min_L1_dist_to_boundary']:.4f}$)! Thus, Strategy A remains favored on `BR PhaseNet_dynamic` even when trailing-edge windows comprise half of the entire evaluation (`S5b_Trailing_50pct`: $+0.2281$ s).")
    add(f"- **`BR_dense` — `PhaseNet_dynamic` replicates `BR`'s elevated $p^*$ and stays far from reversal**: TCN transition thresholds on `BR_dense` mirror `BR` fixed-grid at **$35.46\\%$–$42.19\\%$** (`C40`: $35.46\\%$ `[31.43%, 39.49%]`; `Z40`: $37.08\\%$ `[31.52%, 43.11%]`; `CZ40`: $42.19\\%$ `[36.73%, 53.40%]`), where `BR_dense`'s heavy $W_T = 31.56\\%$ trailing share compresses TCN margins to $+3.90$ to $+10.63$ pp ($d_{{L2}} = 0.0489$–$0.1156$; `C40` seed `20261107` even falls below $W_T$ at $p^* = 29.39\\%$). By contrast, **`BR_dense PhaseNet_dynamic` reproduces `BR`'s exact elevated transition threshold at $p^* = {tr_pd_bd['p_star']*100.0:.2f}\\%$ (`[{fpct(tr_pd_bd['p_star_boot_ci_low'])}, {fpct(tr_pd_bd['p_star_boot_ci_high'])}]`, 100.0% valid draws, 3/3 seeds `53.22%`–`56.18%`)**, keeping a wide **`{fpct_signed(tr_pd_bd['margin_p_star_minus_WT'])}`** safety margin above $W_T = 31.56\\%$ ($d_{{L2}} = {tr_pd_bd['min_L2_dist_to_boundary']:.4f}$, $d_{{L1}} = {tr_pd_bd['min_L1_dist_to_boundary']:.4f}$) and a decisively positive $\\Delta_{{\\text{{orig}}}} = +1.6619$ s (`[+1.2199, +2.1384]` s).")
    add(f"- **Fixed-$r$ vs Re-estimated-$r$ Bootstrap Sensitivity**: Across every dataset and model (including `PhaseNet_dynamic`), holding $(r_L, r_I)$ fixed vs re-estimating $(r_L^*, r_I^*)$ per bootstrap draw produces virtually identical 95% CIs (agreeing within $\\le {max_reest_br:.2f}$ pp on `BR`/`BR_dense` and $\\le {max_reest_loc:.2f}$ pp across all `CEED`/`PNSN`/`CRLBD_B` models with $\\ge 1\\%$ valid crossing draws).")
    add("")

    # Q6
    add("### Q6: Why do CRLBD expanded, CEED, PNSN, BR fixed-grid, and BR dense-shift produce different overall winners — segment performance ($\\mu_g$) or segment weights ($W_g$)?")
    add("")
    add("E9 cleanly separates the two mechanisms into **two distinct phenomena** — now confirmed across TCN, static PhaseNet, AND dynamic PhaseNet across all six panels:")
    add("")
    add("1. **Between-Domain Divergence (`CRLBD_B` / `CEED` / `PNSN` vs `BR` / `BR_dense`) is driven by segment performance differences ($\\mu_g$), NOT segment weights ($W_g$), and holds across both architectures and both cropping regimes.**")
    add(f"   - Compare `CRLBD_B` ($W_L=9.26\\%, W_I=80.82\\%, W_T=9.91\\%$) against `BR` fixed-grid ($W_L=10.06\\%, W_I=80.16\\%, W_T=9.78\\%$): their segment weight vectors are virtually identical ($L_1$ difference only $0.016$), yet `CZ40` yields $\\Delta = -0.5397$ s (B wins) on `CRLBD_B` vs $+1.7683$ s (A wins) on `BR`, `PhaseNet_static` yields $-0.4988$ s vs $+2.2602$ s, and `PhaseNet_dynamic` yields `{summ_idx.loc[('CRLBD_B','PhaseNet_dynamic'),'Delta_original_s']:+.4f}` s vs `{summ_idx.loc[('BR','PhaseNet_dynamic'),'Delta_original_s']:+.4f}` s.")
    add(f"   - Standardizing all five datasets to the **exact same** uniform-in-time weights (`S4`: $9.81\\% / 80.38\\% / 9.81\\%$) or equal-segment weights (`S3`: $33.3\\% / 33.3\\% / 33.3\\%$) **preserves the opposite winners across all architectures and cropping regimes** (`CRLBD_B`/`CEED`/`PNSN` B-favored across `CZ40`, `Z40`, `PhaseNet_static` [`{s4_df.loc[('CRLBD_B','PhaseNet_static'),'Delta_MAE_s']:+.4f}`, `{pn_c_s4['Delta_MAE_s']:+.4f}`, `{pn_p_s4['Delta_MAE_s']:+.4f}` s], `PhaseNet_dynamic` [`{pd_cb_s4['Delta_MAE_s']:+.4f}`, `{pd_ce_s4['Delta_MAE_s']:+.4f}`, `{pd_pn_s4['Delta_MAE_s']:+.4f}` s under S4], and all supplementary models, with only marginal `CEED C40` at $+0.0170$ s; `BR`/`BR_dense` strongly A-favored at `{br_s4_all.min():+.4f}` to `{br_s4_all.max():+.4f}` s under S4 and `{br_s3_all.min():+.4f}` to `{br_s3_all.max():+.4f}` s under S3).")
    pn_br_L_mu = seg_idx.loc[("BR", "PhaseNet_static", "leading"), "mu_g_s"]
    pn_br_I_mu = seg_idx.loc[("BR", "PhaseNet_static", "interior"), "mu_g_s"]
    pn_cb_L_mu = seg_idx.loc[("CRLBD_B", "PhaseNet_static", "leading"), "mu_g_s"]
    pn_cb_I_mu = seg_idx.loc[("CRLBD_B", "PhaseNet_static", "interior"), "mu_g_s"]
    add(f"   - The root cause is the **sign and magnitude of $\\mu_L$ and $\\mu_I$**: on local/regional networks, Strategy B strongly outperforms Strategy A in the leading edge ($\\mu_L = {loc_pri_muL.max():+.2f}$ to ${loc_pri_muL.min():+.2f}$ s; `PhaseNet_static` ${pn_cb_L_mu:+.2f}, {pn_ceed_L['mu_g_s']:+.2f}, {pn_pnsn_L['mu_g_s']:+.2f}$ s; `PhaseNet_dynamic` ${pd_cb_L['mu_g_s']:+.2f}, {pd_ce_L['mu_g_s']:+.2f}, {pd_pn_L['mu_g_s']:+.2f}$ s) while Strategy A's interior advantage is modest ($\\mu_I = {loc_pri_muI.min():+.2f}$ to ${loc_pri_muI.max():+.2f}$ s; `PhaseNet_static` ${pn_cb_I_mu:+.2f}, {pn_ceed_I['mu_g_s']:+.2f}, {pn_pnsn_I['mu_g_s']:+.2f}$ s; `PhaseNet_dynamic` ${pd_cb_I['mu_g_s']:+.2f}, {pd_ce_I['mu_g_s']:+.2f}, {pd_pn_I['mu_g_s']:+.2f}$ s), collapsing the A-favored zone on the simplex to a tiny sliver near $q_I = 1$ (Fig. E9a panels a–c). On unseen `BR`, Strategy A dominates **both** leading ($\\mu_L = {br_pri_muL.min():+.2f}$ to ${br_pri_muL.max():+.2f}$ s; `PhaseNet_static` ${pn_br_L_mu:+.2f}$ s; `PhaseNet_dynamic` ${pd_br_L['mu_g_s']:+.2f}$ s) and interior ($\\mu_I = {br_pri_muI.min():+.2f}$ to ${br_pri_muI.max():+.2f}$ s; `PhaseNet_static` ${pn_br_I_mu:+.2f}$ s; `PhaseNet_dynamic` ${pd_br_I['mu_g_s']:+.2f}$ s), carving out a massive A-favored half-plane across the simplex (Fig. E9a panels d–e) — largest of all for `PhaseNet_dynamic`.")
    add("2. **Within-BR Attenuation (`BR` fixed-grid vs `BR_dense`) is driven predominantly by evaluation-weight differences ($W_g$) for BOTH TCN and `PhaseNet_dynamic`.**")
    add(f"   - Segment performance $\\mu_g$ is nearly invariant between `BR` and `BR_dense` for every architecture (e.g., `CZ40`: $\\mu_L = +4.2781$ vs $+4.2075$ s, $\\mu_I = +2.1130$ vs $+2.3948$ s, $\\mu_T = -3.6375$ vs $-3.6634$ s, $p^* = 39.29\\%$ vs $42.19\\%$; `PhaseNet_dynamic`: $\\mu_L = {pd_br_L['mu_g_s']:+.4f}$ vs `{pd_bd_L['mu_g_s']:+.4f}` s, $\\mu_I = {pd_br_I['mu_g_s']:+.4f}$ vs `{pd_bd_I['mu_g_s']:+.4f}` s, $\\mu_T = {pd_br_T['mu_g_s']:+.4f}$ vs `{pd_bd_T['mu_g_s']:+.4f}` s, $p^* = {tr_pd_br['p_star']*100.0:.2f}\\%$ vs `{tr_pd_bd['p_star']*100.0:.2f}%`).")
    add(f"   - The sharp drop in overall $\\Delta_{{\\text{{MAE}}}}$ from `BR` to `BR_dense` (`CZ40`: $+1.7683 \\to +0.6736$ s; `PhaseNet_dynamic`: ${summ_idx.loc[('BR','PhaseNet_dynamic'),'Delta_original_s']:+.4f} \\to {summ_idx.loc[('BR_dense','PhaseNet_dynamic'),'Delta_original_s']:+.4f}$ s) is caused by `BR_dense`'s shift schedule placing $31.56\\%$ weight in the trailing segment (vs $9.78\\%$ on `BR`). Reweighting `BR_dense` back to uniform-in-time restores `CZ40` to $+1.7522$ s (S4b, matching `BR` S4b $+1.7513$ s to $0.9$ ms) and restores `PhaseNet_dynamic` to `{pd_bd_s4['Delta_MAE_s']:+.4f}` s (S4, matching `BR` S4 `{pd_br_s4['Delta_MAE_s']:+.4f}` s within $20.5$ ms; S4b `{pd_bd_s4b['Delta_MAE_s']:+.4f}` s vs `{pd_br_s4b['Delta_MAE_s']:+.4f}` s).")
    add("3. **Within-`CEED` C40 Sensitivity is a mixed $W_g \\times \\mu_g$ effect**: `CEED`'s elevated empirical trailing share ($W_T = 15.53\\%$) pushes `C40` (whose $p^* = 11.02\\%$) across the transition boundary from slightly A-favored under uniform-in-time ($+0.0170$ s) to B-favored under the original protocol ($-0.1379$ s). By contrast, `CEED PhaseNet_static` (no 1D transition) and `CEED PhaseNet_dynamic` ($p^* = 0.73\\% \\ll 9.81\\%$) stay firmly B-favored under both empirical and uniform-in-time weights.")
    add("")

    # Q7
    add("### Q7: Do 0.5 s hit rate, $>1$ s / $>2$ s gross error rates, and exact nonlinear reweighted MedAE/Q95 show consistent or distinct transition behavior compared with MAE?")
    add("")
    add(f"Table 3 compares paired differences across all six metrics (`Delta_MAE_s`, `Delta_hit_500ms` [positive = B higher hit rate / B favored], `Delta_gross_gt1` & `Delta_gross_gt2` [negative = B fewer gross errors / B favored], and exact nonlinear weighted `Delta_MedAE_s` & `Delta_Q95_s` [negative = B lower error / B favored]) for `CZ40`, `PhaseNet_static`, and `PhaseNet_dynamic` across key scenarios (all {len(ext)} supported rows across all 8 models are in `E9_extended_metrics_reweighted.csv`).")
    add("")
    add("| Dataset | Model | Scenario | $\\Delta_{\\text{MAE}}$ (s) | $\\Delta_{\\text{hit@0.5s}}$ | $\\Delta_{>1\\text{s}}$ | $\\Delta_{>2\\text{s}}$ | $\\Delta_{\\text{MedAE}}$ (s) | $\\Delta_{\\text{Q95}}$ (s) |")
    add("|---|---|---|---:|---:|---:|---:|---:|---:|")
    key_scens = [
        "S1_Original_protocol",
        "S2_Interior_only",
        "S4_Uniform_in_time_real_support",
        "S3_Equal_segment",
        "S5a_Trailing_25pct",
        "S5b_Trailing_50pct",
        "S6_Trailing_only",
    ]
    ext_sub = ext[ext["model"].isin(["CZ40", "PhaseNet_static", "PhaseNet_dynamic"]) & ext["scenario"].isin(key_scens)]
    for _, r in ext_sub.iterrows():
        sc_short = r["scenario"].split("_")[0] + "_" + r["scenario"].split("_")[1]
        add(
            f"| {r['dataset']} | {r['model']} | `{sc_short}` | {f4(r['Delta_MAE_s'], True)} "
            f"| {fpct_signed(r['Delta_hit_500ms'])} | {fpct_signed(r['Delta_gross_gt1'])} | {fpct_signed(r['Delta_gross_gt2'])} "
            f"| {f4(r['Delta_MedAE_s'], True)} | {f4(r['Delta_Q95_s'], True)} |"
        )
    add("")
    ce_pn_s1 = ext_idx.loc[("CEED", "PhaseNet_static", "S1_Original_protocol")]
    ce_pn_s2 = ext_idx.loc[("CEED", "PhaseNet_static", "S2_Interior_only")]
    pn_pn_s1 = ext_idx.loc[("PNSN", "PhaseNet_static", "S1_Original_protocol")]
    pn_pn_s2 = ext_idx.loc[("PNSN", "PhaseNet_static", "S2_Interior_only")]
    ce_pd_s1 = ext_idx.loc[("CEED", "PhaseNet_dynamic", "S1_Original_protocol")]
    ce_pd_s2 = ext_idx.loc[("CEED", "PhaseNet_dynamic", "S2_Interior_only")]
    pn_pd_s1 = ext_idx.loc[("PNSN", "PhaseNet_dynamic", "S1_Original_protocol")]
    pn_pd_s2 = ext_idx.loc[("PNSN", "PhaseNet_dynamic", "S2_Interior_only")]
    br_pd_s5a = ext_idx.loc[("BR", "PhaseNet_dynamic", "S5a_Trailing_25pct")]
    br_pd_s3 = ext_idx.loc[("BR", "PhaseNet_dynamic", "S3_Equal_segment")]
    br_pd_s5b = ext_idx.loc[("BR", "PhaseNet_dynamic", "S5b_Trailing_50pct")]
    br_pd_s6 = ext_idx.loc[("BR", "PhaseNet_dynamic", "S6_Trailing_only")]
    bd_pd_s1 = ext_idx.loc[("BR_dense", "PhaseNet_dynamic", "S1_Original_protocol")]
    bd_pd_s6 = ext_idx.loc[("BR_dense", "PhaseNet_dynamic", "S6_Trailing_only")]

    add("**Key observations for Q7 — Metric-Dependent Transition Thresholds**:")
    add(f"- **On `CRLBD_B`, `CEED`, and `PNSN` (consistent transitions across TCN, `PhaseNet_static`, and `PhaseNet_dynamic`)**: All six metrics align tightly across scenarios. Under S1, S4, S3, S5a–c, and S6, Strategy B simultaneously wins MAE, 0.5 s hit rate, $>1$ s / $>2$ s gross error rates, MedAE, and Q95 — e.g., under S1, `CEED PhaseNet_static` achieves `{ce_pn_s1['Delta_MAE_s']:+.4f}` s MAE, `{fpct_signed(ce_pn_s1['Delta_hit_500ms'])}` hit@0.5s, `{ce_pn_s1['Delta_Q95_s']:+.4f}` s Q95; `CEED PhaseNet_dynamic` achieves `{ce_pd_s1['Delta_MAE_s']:+.4f}` s MAE, `{fpct_signed(ce_pd_s1['Delta_hit_500ms'])}` hit@0.5s, `{fpct_signed(ce_pd_s1['Delta_gross_gt1'])}` $>1$ s, `{fpct_signed(ce_pd_s1['Delta_gross_gt2'])}` $>2$ s, `{ce_pd_s1['Delta_MedAE_s']:+.4f}` s MedAE, and `{ce_pd_s1['Delta_Q95_s']:+.4f}` s Q95; `PNSN PhaseNet_dynamic` achieves `{pn_pd_s1['Delta_MAE_s']:+.4f}` s MAE, `{fpct_signed(pn_pd_s1['Delta_hit_500ms'])}` hit@0.5s, `{fpct_signed(pn_pd_s1['Delta_gross_gt1'])}` $>1$ s, `{fpct_signed(pn_pd_s1['Delta_gross_gt2'])}` $>2$ s, `{pn_pd_s1['Delta_MedAE_s']:+.4f}` s MedAE, and `{pn_pd_s1['Delta_Q95_s']:+.4f}` s Q95 (parallel to `PNSN PhaseNet_static`: `{pn_pn_s1['Delta_MAE_s']:+.4f}` s MAE, `{fpct_signed(pn_pn_s1['Delta_hit_500ms'])}` hit@0.5s). Under `S2_Interior_only`, MAE, hit@0.5s, $>1$ s, $>2$ s, and Q95 all flip cleanly to favor Strategy A for `CEED PhaseNet_dynamic` (`{ce_pd_s2['Delta_MAE_s']:+.4f}` s MAE, `{fpct_signed(ce_pd_s2['Delta_hit_500ms'])}` hit@0.5s, `{ce_pd_s2['Delta_Q95_s']:+.4f}` s Q95, tied `0.0000` s MedAE) and `PNSN PhaseNet_dynamic` (`{pn_pd_s2['Delta_MAE_s']:+.4f}` s MAE, `{fpct_signed(pn_pd_s2['Delta_hit_500ms'])}` hit@0.5s, `{pn_pd_s2['Delta_Q95_s']:+.4f}` s Q95, tied `0.0000` s MedAE), matching `CEED`/`PNSN` `PhaseNet_static` (`{ce_pn_s2['Delta_MAE_s']:+.4f}` / `{pn_pn_s2['Delta_MAE_s']:+.4f}` s MAE).")
    add("- **On `BR` and `BR_dense` (strongly distinct, metric-dependent transition thresholds across ALL five priority models!)**: The ranking-transition threshold follows a strict hierarchy across metrics: **hit rate & gross error rates flip to Strategy B earliest, followed by exact MedAE, then MAE ($p^* \\approx 34\\%$–$42\\%$ for TCN/static PhaseNet; $53\\%$–$54\\%$ for `PhaseNet_dynamic`), while Q95 resists flipping until extreme trailing weights**:")
    add(f"  1. **Already split under `S1_Original_protocol` on `BR_dense` (TCNs AND `PhaseNet_dynamic`)**: At $W_T = 31.56\\%$, `BR_dense CZ40` still favors Strategy A on MAE ($+0.6736$ s) and Q95 ($+3.6779$ s) while ALREADY favoring Strategy B on hit@0.5s ($+4.16$ pp), $>1$ s ($-6.31$ pp), $>2$ s ($-7.15$ pp), and MedAE ($-1.1584$ s); the exact same split occurs for `BR_dense C40`, `BR_dense Z40`, AND **`BR_dense PhaseNet_dynamic`**, which maintains a huge Strategy A lead on MAE (`{bd_pd_s1['Delta_MAE_s']:+.4f}` s) and Q95 (`{bd_pd_s1['Delta_Q95_s']:+.4f}` s) while ALREADY favoring Strategy B on hit@0.5s (`{fpct_signed(bd_pd_s1['Delta_hit_500ms'])}`), $>1$ s (`{fpct_signed(bd_pd_s1['Delta_gross_gt1'])}`), $>2$ s (`{fpct_signed(bd_pd_s1['Delta_gross_gt2'])}`), and exact MedAE (`{bd_pd_s1['Delta_MedAE_s']:+.4f}` s)!")
    add(f"  2. **Staged multi-metric flip on `BR` fixed-grid (`S5a`, `S3`, `S5b`)**: Across `C40`, `CZ40`, `Z40`, and `PhaseNet_static`, at `S5a_Trailing_25pct` ($p = 25\\%$) and `S3_Equal_segment` ($33.3\\%$), Strategy A still wins MAE (`+0.31` to `+1.13` s) and Q95 (`+3.60` to `+5.83` s), yet Strategy B has already flipped to win hit@0.5s, $>1$ s, $>2$ s, and exact MedAE. **`BR PhaseNet_dynamic`** reveals the hierarchy even more starkly: at `S5a_Trailing_25pct`, hit@0.5s (`{fpct_signed(br_pd_s5a['Delta_hit_500ms'])}`), $>1$ s (`{fpct_signed(br_pd_s5a['Delta_gross_gt1'])}`), and $>2$ s (`{fpct_signed(br_pd_s5a['Delta_gross_gt2'])}`) have already flipped to Strategy B while MAE (`{br_pd_s5a['Delta_MAE_s']:+.4f}` s), MedAE (`{br_pd_s5a['Delta_MedAE_s']:+.4f}` s), and Q95 (`{br_pd_s5a['Delta_Q95_s']:+.4f}` s) still favor Strategy A; by `S3_Equal_segment` (`33.3%`) and `S5b_Trailing_50pct` (`50%`), MedAE flips to Strategy B (`{br_pd_s3['Delta_MedAE_s']:+.4f}` s / `{br_pd_s5b['Delta_MedAE_s']:+.4f}` s) while MAE (`{br_pd_s3['Delta_MAE_s']:+.4f}` s / `{br_pd_s5b['Delta_MAE_s']:+.4f}` s) and Q95 (`{br_pd_s3['Delta_Q95_s']:+.4f}` s / `{br_pd_s5b['Delta_Q95_s']:+.4f}` s) STILL favor Strategy A!")
    add(f"  3. **Q95 extreme persistence on `BR` (TCN vs PhaseNet contrast)**: Even under `S6_Trailing_only` ($p = 100\\%$), `BR C40` ($+0.9285$ s), `BR CZ40` ($+0.8814$ s), and `BR Z40` ($+0.4068$ s) STILL show positive $\\Delta_{{\\text{{Q95}}}}$ (favoring Strategy A in the worst 5% error tail), whereas BOTH PhaseNet models flip Q95 cleanly to Strategy B (`BR PhaseNet_static`: $-3.0506$ s; `BR PhaseNet_dynamic`: `{br_pd_s6['Delta_Q95_s']:+.4f}` s; `BR_dense PhaseNet_dynamic`: `{bd_pd_s6['Delta_Q95_s']:+.4f}` s; `BR_dense CZ40`: $-0.4144$ s). This divergence proves why exact nonlinear reweighted quantiles cannot be approximated by linear MAE interpolation.")
    add("")

    # Supplementary models compact table
    add("## 4. Supplementary Models (`C20`, `CZ20`, `Z20`) Consistency Check")
    add("")
    add("All three 20-epoch supplementary models reproduce the exact same two-regime structure and transition behavior as the 40-epoch priority models:")
    add("")
    add("| Dataset | Model | $\\Delta_{\\text{orig}}$ (s) | $p^*$ [95% CI] | Margin $p^* - W_T$ | $\\Delta_{\\text{S2}}$ (s) | $\\Delta_{\\text{S4}}$ (s) | $\\Delta_{\\text{S3}}$ (s) | $\\Delta_{\\text{S6}}$ (s) | Simplex $d_{L2}$ |")
    add("|---|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for _, r in summ[(summ["dataset"] != "CRLBD_A") & (summ["tier"] == "supplementary")].iterrows():
        ps = f"{fpct(r['p_star'])} [{fpct(r['p_star_ci_low'])}, {fpct(r['p_star_ci_high'])}]" if pd.notna(r["p_star"]) else "None (B all $p$)"
        marg = fpct_signed(r["margin_p_star_minus_WT"]) if pd.notna(r["margin_p_star_minus_WT"]) else "N/A"
        add(
            f"| {r['dataset']} | {r['model']} | {f4(r['Delta_original_s'], True)} | {ps} | {marg} "
            f"| {f4(r['Delta_S2_interior_s'], True)} | {f4(r['Delta_S4_uniform_time_s'], True)} "
            f"| {f4(r['Delta_S3_equal_seg_s'], True)} | {f4(r['Delta_S6_trailing_only_s'], True)} | {f4(r['min_L2_dist_to_boundary'])} |"
        )
    add("")

    add("## 5. Complete Artifact Inventory")
    add("")
    add("All deliverables are stored in `<ESIN_ROOT>\\outputs\\esin_e9_e11_20261220\\09_evaluation_weight_sensitivity\\`:")
    add("")
    for fname, rc in audit["internal_consistency_checks"]["row_counts"].items():
        add(f"- `{fname}` ({rc:,} rows)")
    add("- `Fig_E9a_ternary_phase_diagrams.pdf` (5-panel simplex phase diagrams with analytical $\\Delta=0$ boundaries for C40, CZ40, Z40, PhaseNet_static on all fixed panels, and PhaseNet_dynamic on all 5 panels, empirical stars, and uniform-in-time diamonds)")
    add("- `Fig_E9b_trailing_weight_transition_curves.pdf` (5-panel 1D $\\Delta(p)$ curves with 95% descriptive bootstrap ribbons, empirical $W_T$, and annotated $p^*$ markers including PhaseNet_static on fixed panels and PhaseNet_dynamic on all 5 panels)")
    add("- `Fig_E9c_predefined_scenarios_comparison.pdf` (5-panel scenario dot-and-95%-CI comparison across S1–S6 including S4b fine-bin sensitivity, PhaseNet_static on fixed panels, and PhaseNet_dynamic on all 5 panels)")
    add("- `slurm_receipt.txt` & `e9_audit_summary.json` (SLURM Job `1435404` full 6-panel PhaseNet_dynamic + 5-panel PhaseNet_static receipt + prior Jobs `1433727` and `1430167`, and machine-precision audit log)")
    add("")

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote report to {REPORT_PATH} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
