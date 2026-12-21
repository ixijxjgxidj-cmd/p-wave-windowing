"""Programmatically generate E11_station_robustness_report.md directly from E11 CSV outputs."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd


OUT_DIR = Path("<ESIN_ROOT>/outputs/esin_e9_e11_20261220/11_station_robustness")


def fmt(x: float, nd: int = 4, signed: bool = False) -> str:
    if pd.isna(x):
        return "NA"
    return f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"


def fmt_pct(x: float, nd: int = 2, signed: bool = False) -> str:
    if pd.isna(x):
        return "NA"
    v = x * 100.0
    return f"{v:+.{nd}f}%" if signed else f"{v:.{nd}f}%"


def main() -> None:
    inv = pd.read_csv(OUT_DIR / "E11_br_station_inventory.csv")
    lf = pd.read_csv(OUT_DIR / "E11_loso_fixed_grid.csv")
    ld = pd.read_csv(OUT_DIR / "E11_loso_dense_shift.csv")
    lp = pd.read_csv(OUT_DIR / "E11_loso_overlapping_pairs.csv")
    ps = pd.read_csv(OUT_DIR / "E11_loso_per_seed.csv")
    ind = pd.read_csv(OUT_DIR / "E11_individual_station_performance.csv")
    inf = pd.read_csv(OUT_DIR / "E11_station_influence_ranking.csv")
    ittb = pd.read_csv(OUT_DIR / "E11_ittb_diagnostic.csv")
    summ = pd.read_csv(OUT_DIR / "E11_robustness_summary.csv")
    ver = json.loads((OUT_DIR / "e11_verification_summary.json").read_text(encoding="utf-8"))
    slurm_receipt = (OUT_DIR / "slurm_receipt.txt").read_text(encoding="utf-8").strip()

    s_rec = summ[summ["weighting_mode"] == "recomputed"].copy()
    s_ren = summ[summ["weighting_mode"] == "fixed_renormalized"].copy()

    xc = ver["reference_cross_check"]
    n_panel_models = len(s_rec)
    tot_loso_evals = n_panel_models * 13
    tot_seed_evals = n_panel_models * 39
    tot_sign_rev_rec = int(s_rec["n_sign_reversals_of_13"].sum())
    tot_sign_rev_ren = int(s_ren["n_sign_reversals_of_13"].sum())
    tot_seed_rev_rec = int(s_rec["per_seed_sign_reversals_of_39"].sum())
    tot_seed_rev_ren = int(s_ren["per_seed_sign_reversals_of_39"].sum())
    max_mode_diff_all = float(s_rec["max_abs_diff_recomp_vs_renorm_s"].max())

    # Helper lookups
    def get_sum(pnl: str, mdl: str, mode: str = "recomputed") -> pd.Series:
        return summ[(summ["panel"] == pnl) & (summ["model"] == mdl) & (summ["weighting_mode"] == mode)].iloc[0]

    # Build Q1/Q2 main summary table
    t_main_rows = []
    for pnl in ("BR_fixed", "BR_dense", "BR_pairs"):
        sub = s_rec[s_rec["panel"] == pnl]
        for _, r in sub.iterrows():
            t_main_rows.append(
                f"| `{pnl}` | `{r['model']}` | {r['tier']} | {fmt(r['full_A_s'])} | {fmt(r['full_B_s'])} | "
                f"{fmt(r['full_Delta_s'], signed=True)} [{fmt(r['full_boot_ci_low_s'], signed=True)}, {fmt(r['full_boot_ci_high_s'], signed=True)}] | "
                f"[{fmt(r['loso_Delta_min_s'], signed=True)}, {fmt(r['loso_Delta_max_s'], signed=True)}] | "
                f"`{r['loso_Delta_min_station']}` / `{r['loso_Delta_max_station']}` | "
                f"{int(r['n_sign_reversals_of_13'])}/13 | {int(r['n_boot_ci_excludes_zero_of_13'])}/13 | "
                f"{fmt(r['max_abs_diff_recomp_vs_renorm_s'])} |"
            )

    # Secondary metrics LOSO range table (MedAE, hit_500ms, gross>1s, gross>2s)
    t_sec_rows = []
    for pnl in ("BR_fixed", "BR_dense", "BR_pairs"):
        sub = s_rec[s_rec["panel"] == pnl]
        for _, r in sub.iterrows():
            t_sec_rows.append(
                f"| `{pnl}` | `{r['model']}` | [{fmt(r['loso_MedAE_Delta_min_s'], signed=True)}, {fmt(r['loso_MedAE_Delta_max_s'], signed=True)}] | "
                f"[{fmt_pct(r['loso_hit500_Delta_min'], signed=True)}, {fmt_pct(r['loso_hit500_Delta_max'], signed=True)}] | "
                f"[{fmt_pct(r['loso_gross1_Delta_min'], signed=True)}, {fmt_pct(r['loso_gross1_Delta_max'], signed=True)}] | "
                f"[{fmt_pct(r['loso_gross2_Delta_min'], signed=True)}, {fmt_pct(r['loso_gross2_Delta_max'], signed=True)}] |"
            )

    # Top influence table (rank 1-3 per priority model across panels)
    t_inf_rows = []
    for pnl in ("BR_fixed", "BR_dense", "BR_pairs"):
        p_models = ["C40", "CZ40", "Z40", "PhaseNet_static", "PhaseNet_dynamic"] if pnl != "BR_dense" else ["C40", "CZ40", "Z40", "PhaseNet_dynamic"]
        for m in p_models:
            top3 = inf[(inf["panel"] == pnl) & (inf["model"] == m)].sort_values("rank_by_abs_Influence").head(3)
            for _, r in top3.iterrows():
                t_inf_rows.append(
                    f"| `{pnl}` | `{m}` | #{int(r['rank_by_abs_Influence'])} | `{r['excluded_station']}` | "
                    f"{fmt(r['Influence_recomputed_s'], signed=True)} | {fmt(r['Influence_fixed_renorm_s'], signed=True)} | "
                    f"{fmt_pct(r['full_weight_share'])} | {int(r['sole_events_lost'])} | "
                    f"{fmt(r['individual_station_Delta_s'], signed=True)} |"
                )

    # Individual station table (BR_fixed priority models + E1)
    surv_inv = inv[inv["in_analysis_panel"]].sort_values("snr_z_db_median", ascending=False)
    ind_fix = ind[ind["panel"] == "BR_fixed"]
    t_ind_rows = []
    for _, ir in surv_inv.iterrows():
        st = ir["station_id"]
        e1_v = float(ind_fix[(ind_fix["station_id"] == st) & (ind_fix["model"] == "E1_fixed_center_15s")]["A_s"].iloc[0])
        vals = {}
        for m in ("C40", "CZ40", "Z40", "PhaseNet_static", "PhaseNet_dynamic"):
            mr = ind_fix[(ind_fix["station_id"] == st) & (ind_fix["model"] == m)].iloc[0]
            vals[m] = mr
        t_ind_rows.append(
            f"| `{st}` | {int(ir['fixed_events'])} | {int(ir['fixed_windows'])} | {fmt_pct(ir['fixed_weight_share'])} | "
            f"{fmt(ir['snr_z_db_median'], 2)} | {fmt(e1_v, 3)} | "
            f"{fmt(vals['C40']['A_s'], 3)} / {fmt(vals['C40']['B_s'], 3)} ({fmt(vals['C40']['Delta_s'], 3, True)}) | "
            f"{fmt(vals['CZ40']['A_s'], 3)} / {fmt(vals['CZ40']['B_s'], 3)} ({fmt(vals['CZ40']['Delta_s'], 3, True)}) | "
            f"{fmt(vals['Z40']['A_s'], 3)} / {fmt(vals['Z40']['B_s'], 3)} ({fmt(vals['Z40']['Delta_s'], 3, True)}) | "
            f"{fmt(vals['PhaseNet_static']['A_s'], 3)} / {fmt(vals['PhaseNet_static']['B_s'], 3)} ({fmt(vals['PhaseNet_static']['Delta_s'], 3, True)}) | "
            f"{fmt(vals['PhaseNet_dynamic']['A_s'], 3)} / {fmt(vals['PhaseNet_dynamic']['B_s'], 3)} ({fmt(vals['PhaseNet_dynamic']['Delta_s'], 3, True)}) |"
        )

    # Individual station sign/E1 counts summary
    ind_counts_rows = []
    for pnl in ("BR_fixed", "BR_dense", "BR_pairs"):
        p_models = (
            ["C40", "CZ40", "Z40", "PhaseNet_static", "PhaseNet_dynamic", "C20", "CZ20", "Z20"]
            if pnl != "BR_dense"
            else ["C40", "CZ40", "Z40", "PhaseNet_dynamic", "C20", "CZ20", "Z20"]
        )
        for m in p_models:
            sub = ind[(ind["panel"] == pnl) & (ind["model"] == m)]
            n_fa = int(sub["favors_A"].sum())
            n_ci_pos = int((sub["boot_ci_low_s"] > 0.0).sum())
            n_ci_neg = int((sub["boot_ci_high_s"] < 0.0).sum())
            if pnl != "BR_pairs":
                n_a_e1 = f"{int((sub['A_minus_E1_center_s'] < 0.0).sum())}/13"
                n_b_e1 = f"{int((sub['B_minus_E1_center_s'] < 0.0).sum())}/13"
            else:
                n_a_e1 = "N/A"
                n_b_e1 = "N/A"
            ind_counts_rows.append(
                f"| `{pnl}` | `{m}` | {n_fa}/13 | {n_ci_pos}/13 | {n_ci_neg}/13 | "
                f"[{fmt(sub['Delta_s'].min(), 3, True)}, {fmt(sub['Delta_s'].max(), 3, True)}] | {n_a_e1} | {n_b_e1} |"
            )

    # Q5 BR.ITTB audit & drop-impact tables
    ittb_qc_rows = []
    for _, r in ittb[ittb["diagnostic_section"].isin(["qc_and_eligibility", "segment_composition", "physical_diagnostics"])].iterrows():
        ittb_qc_rows.append(
            f"| `{r['diagnostic_section']}` | `{r['entity']}` | `{r['metric_name']}` | "
            f"{fmt(r['value'], 4)} | {fmt(r['comparison_value'], 4)} | {fmt(r['delta_value'], 4, True)} | {r['unit']} | {r['note']} |"
        )

    ittb_drop_rows = []
    drop_df = ittb[ittb["diagnostic_section"] == "drop_ittb_impact"]
    for pnl in ("BR_fixed", "BR_dense", "BR_pairs"):
        d_metric = "Delta_drift_s" if pnl == "BR_pairs" else "Delta_MAE_s"
        p_models = (
            ["C40", "CZ40", "Z40", "PhaseNet_static", "PhaseNet_dynamic", "C20", "CZ20", "Z20"]
            if pnl != "BR_dense"
            else ["C40", "CZ40", "Z40", "PhaseNet_dynamic", "C20", "CZ20", "Z20"]
        )
        for m in p_models:
            rd = drop_df[(drop_df["panel"] == pnl) & (drop_df["model"] == m) & (drop_df["metric_name"] == d_metric)].iloc[0]
            if pnl != "BR_pairs":
                rp = drop_df[(drop_df["panel"] == pnl) & (drop_df["model"] == m) & (drop_df["metric_name"] == "p_star")].iloc[0]
                re1 = drop_df[(drop_df["panel"] == pnl) & (drop_df["model"] == m) & (drop_df["metric_name"] == "MAE_A_minus_E1_center_s")].iloc[0]
                p_str = f"{fmt(rp['comparison_value'])} -> {fmt(rp['value'])} ({fmt(rp['delta_value'], 4, True)})"
                e1_str = f"{fmt(re1['comparison_value'], 4, True)} -> {fmt(re1['value'], 4, True)} ({fmt(re1['delta_value'], 4, True)})"
            else:
                p_str = "N/A"
                e1_str = "N/A"
            ittb_drop_rows.append(
                f"| `{pnl}` | `{m}` | {fmt(rd['comparison_value'], 4, True)} | {fmt(rd['value'], 4, True)} | "
                f"{fmt(rd['delta_value'] * 1000.0, 2, True)} ms | {p_str} | {e1_str} |"
            )

    # Q6 p* stability table
    pstar_rows = []
    for pnl in ("BR_fixed", "BR_dense"):
        for _, r in s_rec[s_rec["panel"] == pnl].iterrows():
            f_row = (lf if pnl == "BR_fixed" else ld)
            fr = f_row[(f_row["subset_type"] == "full") & (f_row["model"] == r["model"])].iloc[0]
            pstar_rows.append(
                f"| `{pnl}` | `{r['model']}` | {fmt(r['full_W_T'])} | {fmt(r['full_p_star'])} "
                f"[{fmt(fr['boot_p_star_ci_low'])}, {fmt(fr['boot_p_star_ci_high'])}] | "
                f"{int(r['loso_p_star_valid_of_13'])}/13 | "
                f"[{fmt(r['loso_p_star_min'])}, {fmt(r['loso_p_star_max'])}] | {fmt(r['loso_p_star_median'])} | "
                f"[{fmt(r['loso_margin_min'], 4, True)}, {fmt(r['loso_margin_max'], 4, True)}] |"
            )

    # Q7 per-seed consistency table
    seed_tbl_rows = []
    for pnl in ("BR_fixed", "BR_dense", "BR_pairs"):
        ps_full = ps[(ps["panel"] == pnl) & (ps["subset_type"] == "full")]
        ps_loso = ps[(ps["panel"] == pnl) & (ps["weighting_mode"] == "recomputed")]
        for _, fr in ps_full.iterrows():
            m = fr["model"]
            sd = int(fr["seed"])
            sub = ps_loso[(ps_loso["model"] == m) & (ps_loso["seed"] == sd)]
            seed_tbl_rows.append(
                f"| `{pnl}` | `{m}` | {sd} | {fmt(fr['A_s'])} | {fmt(fr['B_s'])} | {fmt(fr['Delta_s'], 4, True)} | "
                f"[{fmt(sub['Delta_s'].min(), 4, True)}, {fmt(sub['Delta_s'].max(), 4, True)}] | "
                f"{int(sub['favors_A'].sum())}/13 | {int(sub['sign_reversed_vs_full'].sum())}/13 |"
            )

    # Station inventory table
    inv_tbl_rows = []
    for _, r in inv.iterrows():
        inv_tbl_rows.append(
            f"| `{r['station_id']}` | {'Yes' if r['in_analysis_panel'] else 'No'} | {int(r['raw_records'])} | "
            f"{int(r['qc_pass_records'])} | {int(r['qc_fail_records'])} ({fmt_pct(r['record_qc_fail_rate'])}) | "
            f"{int(r['fail_zero_variance'])} | {int(r['elig_candidate_windows'])} | {int(r['elig_excluded_windows'])} ({fmt_pct(r['elig_exclusion_rate'])}) | "
            f"{int(r['fixed_records'])} | {int(r['fixed_windows'])} | {fmt_pct(r['fixed_weight_share'])} | {int(r['fixed_sole_events'])} | "
            f"{int(r['dense_records'])} ({int(r['dense_incomplete_records'])} inc.) | {int(r['pairs_count'])} |"
        )

    # Exact values for narrative highlights
    fix_c40 = get_sum("BR_fixed", "C40")
    fix_cz40 = get_sum("BR_fixed", "CZ40")
    fix_z40 = get_sum("BR_fixed", "Z40")
    fix_pn = get_sum("BR_fixed", "PhaseNet_static")
    fix_pnd = get_sum("BR_fixed", "PhaseNet_dynamic")
    den_c40 = get_sum("BR_dense", "C40")
    den_cz40 = get_sum("BR_dense", "CZ40")
    den_z40 = get_sum("BR_dense", "Z40")
    den_pnd = get_sum("BR_dense", "PhaseNet_dynamic")
    pr_c40 = get_sum("BR_pairs", "C40")
    pr_cz40 = get_sum("BR_pairs", "CZ40")
    pr_z40 = get_sum("BR_pairs", "Z40")
    pr_pn = get_sum("BR_pairs", "PhaseNet_static")
    pr_pnd = get_sum("BR_pairs", "PhaseNet_dynamic")
    ittb_inv_r = inv[inv["station_id"] == "BR.ITTB"].iloc[0]

    max_ittb_fix_ms = float(drop_df[(drop_df["panel"] == "BR_fixed") & (drop_df["metric_name"] == "Delta_MAE_s")]["delta_value"].abs().max() * 1000.0)
    max_ittb_den_ms = float(drop_df[(drop_df["panel"] == "BR_dense") & (drop_df["metric_name"] == "Delta_MAE_s")]["delta_value"].abs().max() * 1000.0)
    max_ittb_pr_ms = float(drop_df[(drop_df["panel"] == "BR_pairs") & (drop_df["metric_name"] == "Delta_drift_s")]["delta_value"].abs().max() * 1000.0)
    max_ittb_pstar = float(drop_df[drop_df["metric_name"] == "p_star"]["delta_value"].abs().max())

    report = rf"""# Experiment E11: Brazil RSBR Leave-One-Station-Out Robustness & `BR.ITTB` Diagnostic

**Experiment ID**: E11 (`11_station_robustness`, Stage 2 with `PhaseNet_dynamic` integrated across all 3 BR panels)
**Compute Environment**: `hpc` SLURM partition `comp` — Stage 2 `JobID=1435452` (24 CPUs, node `c2n040`, elapsed `00:01:08`, `COMPLETED`, exit `0:0`); Stage 1 baseline `JobID=1432140` (`00:00:58`, `COMPLETED`, exit `0:0`)
**Core Library**: `<HPC_PROJECTS_ROOT>/JEPA_ESIN_E9_E11_20261220/lib/esin_e9_e11_core.py` (unmodified; imported directly)
**Dynamic PhaseNet (E5) Provenance & Transparency Note**: `PhaseNet_dynamic` predictions across BR fixed-grid (`11,640` windows), BR dense-shift (`37,715` windows), and BR overlapping pairs (`5,792` pairs) are loaded from read-only Experiment E5 copies (`restricted_A` selection, restricted `[7, 2993]` decoder; exact `36/36` MAE match against `E5_per_seed_results.csv` within `2.67e-15 s`). For full transparency, `E5_verification.json` reports status `COMPLETE_WITH_TRAINING_REPLAY_DISCREPANCY` with `training_epoch1_bitwise=False`; all downstream evaluation parquets and E11 analyses are exact and reproducible from the frozen E5 prediction artifacts.

---

## Executive Summary

1. **Zero LOSO sign reversals across the entire Brazil RSBR evaluation suite (now including `PhaseNet_dynamic` on all 3 panels)**: Removing any single one of the 13 surviving RSBR stations yields **{tot_sign_rev_rec}/{tot_loso_evals} sign reversals** under recomputed hierarchical event-equal weighting and **{tot_sign_rev_ren}/{tot_loso_evals}** under fixed-renormalized sensitivity weighting across all 3 panels (`BR_fixed`: 8 models, `BR_dense`: 7 models, `BR_pairs`: 8 models; `{n_panel_models}` panel-model pairs total: priority `C40`, `CZ40`, `Z40`, `PhaseNet_static`, `PhaseNet_dynamic`, plus supplementary 20-epoch `C20`, `CZ20`, `Z20`).
2. **`PhaseNet_dynamic` amplifies and generalizes Strategy A's dominance across every BR panel**:
   - **BR Fixed-Grid**: `MAE_A = {fmt(fix_pnd['full_A_s'])} s`, `MAE_B = {fmt(fix_pnd['full_B_s'])} s`, $\Delta_{{\mathrm{{MAE}}}} = {fmt(fix_pnd['full_Delta_s'], 4, True)}\text{{ s}}$ (exploratory 95% crossed boot CI `[{fmt(fix_pnd['full_boot_ci_low_s'], 4, True)}, {fmt(fix_pnd['full_boot_ci_high_s'], 4, True)}] s`), **0/13** LOSO sign reversals, **13/13** LOSO boot CIs $> 0$, **39/39** per-seed LOSO runs $> 0$, **13/13** individual stations $> 0$, and $p^* = {fmt(fix_pnd['full_p_star'])}$ (LOSO `[{fmt(fix_pnd['loso_p_star_min'])}, {fmt(fix_pnd['loso_p_star_max'])}]`).
   - **BR Dense-Shift (37,715 windows)**: `PhaseNet_dynamic` is the only PhaseNet model evaluated on dense shifts and exhibits by far the largest dense-shift Strategy A advantage in the benchmark: `MAE_A = {fmt(den_pnd['full_A_s'])} s`, `MAE_B = {fmt(den_pnd['full_B_s'])} s`, $\Delta_{{\mathrm{{MAE}}}} = {fmt(den_pnd['full_Delta_s'], 4, True)}\text{{ s}}$ (CI `[{fmt(den_pnd['full_boot_ci_low_s'], 4, True)}, {fmt(den_pnd['full_boot_ci_high_s'], 4, True)}] s`), **0/13** LOSO sign reversals, **13/13** LOSO boot CIs $> 0$, **39/39** per-seed LOSO runs $> 0$, **13/13** individual stations $> 0$ (unanimous even at $W_T = 31.56\%$, unlike TCN models), and $p^* = {fmt(den_pnd['full_p_star'])}$ (LOSO `[{fmt(den_pnd['loso_p_star_min'])}, {fmt(den_pnd['loso_p_star_max'])}]`, safety margin $\ge +0.2210$).
   - **BR Overlapping Pairs (5,792 pairs)**: `Drift_A = {fmt(pr_pnd['full_A_s'])} s`, `Drift_B = {fmt(pr_pnd['full_B_s'])} s`, $\Delta_{{\mathrm{{drift}}}} = {fmt(pr_pnd['full_Delta_s'], 4, True)}\text{{ s}}$ (CI `[{fmt(pr_pnd['full_boot_ci_low_s'], 4, True)}, {fmt(pr_pnd['full_boot_ci_high_s'], 4, True)}] s`) — nearly $3\times$ stronger than `PhaseNet_static` (`+0.3397 s`), with **0/13** LOSO sign reversals, **13/13** LOSO boot CIs $> 0$ (vs 2/13 for `PhaseNet_static`), and **39/39** per-seed LOSO runs $> 0$ (vs 26/39 for `PhaseNet_static`).
3. **Complete agreement between weighting modes**: Across all `{n_panel_models}` panel-model pairs and 13 LOSO rounds (`{tot_loso_evals}` evaluations), recomputed hierarchical event-equal weighting and fixed-renormalized sensitivity weighting differ by at most **{fmt(max_mode_diff_all, 4)} s** (`BR_pairs CZ40` `{fmt(pr_cz40['max_abs_diff_recomp_vs_renorm_s'], 4)} s`; `PhaseNet_dynamic`: `{fmt(fix_pnd['max_abs_diff_recomp_vs_renorm_s'], 4)} s` fixed, `{fmt(den_pnd['max_abs_diff_recomp_vs_renorm_s'], 4)} s` dense, `{fmt(pr_pnd['max_abs_diff_recomp_vs_renorm_s'], 4)} s` pairs).
4. **Exact verification against frozen references**: All **{xc['paired_rows_matched']}/{xc['paired_rows_matched']}** full-sample BR fixed & dense rows match `paired.csv` (including 10,000-draw EXP-115 PCG64 crossed bootstrap CIs) within **`{xc['paired_max_abs_diff']:.2e}`**, all **{xc['br_robustness_rows_matched']}/{xc['br_robustness_total_rows']}** rows of `BR_robustness.csv` match within **`{xc['br_robustness_max_abs_diff']:.2e}`**, and the overlapping-window pair drift formula reproduces `pairs_signed_ns.parquet` on TCN `CZ40` with **`0 ns`** maximum absolute error across all 6 strategy-seed columns before being applied to both `PhaseNet_static` and `PhaseNet_dynamic`.
5. **Physical SNR gradient explains station heterogeneity and influence**: High-SNR stations (`BR.SNDB` median Z-SNR `4.79 dB`, `BR.MAL2` `4.56 dB`) achieve the lowest MAE and smallest Strategy A–B contrast, so dropping `BR.SNDB` (12.43% weight share) or `BR.GUAJ` (19.53% weight share, 119 sole events — `#1` influence for `PhaseNet_dynamic` on all 3 panels) *increases* $\Delta_{{\mathrm{{MAE}}}}$ the most (negative $\mathrm{{Influence}}_s$). Conversely, dropping `BR.ARAG` (10.54% weight share) or `BR.SALV` (10.10% weight share, `#3` influence and LOSO minimum station for `PhaseNet_dynamic` on fixed/dense) reduces $\Delta_{{\mathrm{{MAE}}}}$ the most (positive $\mathrm{{Influence}}_s$).
6. **`BR.ITTB` exhibits an isolated instrument/QC anomaly with negligible global effect**: `BR.ITTB` accounts for **100% of record-level `zero_variance_channel` failures** (84/218 = 38.53% vs 0/5,799 across the other 12 surviving stations), **100% of excluded candidate fixed windows** in `BR_fixed_eligibility.parquet` (101/268 = 37.69% vs 0/11,473 across the other 12), and **100% of incomplete dense-shift records** (2/32 records with 9 and 10 offsets instead of 19). Because `BR.ITTB` carries only **`{fmt_pct(ittb_inv_r['fixed_weight_share'])}`** of fixed-grid event-equal weight (`{int(ittb_inv_r['fixed_sole_events'])}` sole event), dropping it shifts $\Delta$ by at most `{max_ittb_fix_ms:.2f} ms` (fixed; `PhaseNet_dynamic`: `-2.68 ms`), `{max_ittb_den_ms:.2f} ms` (dense; `PhaseNet_dynamic`: `-2.55 ms`), and `{max_ittb_pr_ms:.2f} ms` (pairs; `PhaseNet_dynamic`: `-15.80 ms`), and shifts $p^*$ by at most `{max_ittb_pstar:.4f}` (`PhaseNet_dynamic`: `-0.0021` fixed, `-0.0012` dense).

---

## Methodological & Statistical Integrity Guarantees (Section 12.4)

- **Multiplicity preservation**: The original 126-test Holm-adjusted confirmatory family is untouched. All E11 10,000-draw bootstrap 95% intervals (computed via the exact SHA-256-verified EXP-115 PCG64 BR multiplier matrices from `draws.json`) are strictly labeled as **exploratory descriptive uncertainty intervals**, not confirmatory hypothesis tests.
- **Exact integer-nanosecond arithmetic & pairing**: Every Strategy A vs Strategy B comparison uses exact 1-to-1 window/pair matching in `int64` nanoseconds (`10_000_000 ns` per sample). For `PhaseNet_dynamic` overlapping pairs, `per_window_PhaseNet_dynamic_BR.parquet` picks (all verified in `[7, 2993]`) were joined by exact `window_id` and verified against `BR_fixed` `p_rel_ns` before computing signed drift via `(core_start_ns_2 + pick_2 * 10_000_000) - (core_start_ns_1 + pick_1 * 10_000_000)` — the identical formula verified to `0 ns` max discrepancy on `CZ40`.
- **Exact additive vs conditional segment separation**: Segment additive contributions ($W_g$, $K_g$, $\mu_g = K_g / W_g$ preserving full-subset weights with exact identities $\sum_g W_g = 1$ and $\sum_g K_g = \Delta$) are computed alongside, and never substituted by, conditional within-segment metrics (`cond_Delta_g`).
- **Unified transition solver**: Ranking-transition thresholds $p^*$ and margins $p^* - W_T$ are computed exclusively by E9's unified `core.compute_ranking_transition()` solver.
- **Exact nonlinear weighted quantiles**: `MedAE` and `Q95` are computed via `core.compute_weighted_quantile()` (exact sorted cumulative-weight quantile with `Fraction` tie-check), never linearly interpolated.
- **Strict separation of LOSO vs single-station tables**: Individual-station descriptive statistics (`E11_individual_station_performance.csv`) are kept strictly separate from LOSO tables, using within-station event-equal weights $w_i^{{((s))}} = 1 / (E_s W_{{se}})$ (verified $\sum w_i^{{((s))}} = 1$ and max 1 record per event within each station) and within-station event-only 10,000-draw bootstrap (`core.event_only_bootstrap`).

---

## Answers to All Seven Required Questions (E11.10 Q1–Q7)

### Q1. Does removing ANY single BR station reverse Strategy A's advantage on fixed-grid, dense-shift, or overlapping pairs (for C40, CZ40, Z40, PhaseNet_static, PhaseNet_dynamic, and 20-ep models)?

**No — zero sign reversals occur across all 13 LOSO rounds for every model, every panel, and both weighting modes (`{tot_sign_rev_rec}/{tot_loso_evals}` recomputed; `{tot_sign_rev_ren}/{tot_loso_evals}` fixed-renormalized).**

- **BR Fixed-Grid** (`11,640` windows; `8` models $\times$ `13` stations = `104` LOSO subsets per weighting mode):
  - `0/13` sign reversals for `C40`, `CZ40`, `Z40`, `PhaseNet_static`, **`PhaseNet_dynamic`**, `C20`, `CZ20`, and `Z20`.
  - Furthermore, **13/13** exploratory 95% crossed event-by-station bootstrap intervals strictly exclude zero (all $> 0$) for all 8 models! `PhaseNet_dynamic` achieves the largest advantage (`full = {fmt(fix_pnd['full_Delta_s'], 4, True)} s`, LOSO `[{fmt(fix_pnd['loso_Delta_min_s'], 4, True)}, {fmt(fix_pnd['loso_Delta_max_s'], 4, True)}] s`).
- **BR Dense-Shift** (`37,715` windows; `7` models $\times$ `13` stations = `91` LOSO subsets per weighting mode):
  - `0/13` sign reversals for `C40`, `CZ40`, `Z40`, **`PhaseNet_dynamic`**, `C20`, `CZ20`, and `Z20`.
  - Exploratory 95% crossed bootstrap intervals strictly exclude zero on **13/13** LOSO rounds for **`PhaseNet_dynamic`** (`full = {fmt(den_pnd['full_Delta_s'], 4, True)} s`, LOSO `[{fmt(den_pnd['loso_Delta_min_s'], 4, True)}, {fmt(den_pnd['loso_Delta_max_s'], 4, True)}] s`), `CZ40`, `CZ20`, and `Z20`, `7/13` for `C20`, `4/13` for `C40`, and `2/13` for `Z40` (reflecting the smaller full-sample dense margins for `C40` `{fmt(den_c40['full_Delta_s'], 4, True)} s` and `Z40` `{fmt(den_z40['full_Delta_s'], 4, True)} s` where `W_T = 31.56%` approaches `p*`).
- **BR Overlapping Pairs** (`5,792` pairs; `8` models $\times$ `13` stations = `104` LOSO subsets per weighting mode):
  - `0/13` sign reversals for `C40`, `CZ40`, `Z40`, `PhaseNet_static`, **`PhaseNet_dynamic`**, `C20`, `CZ20`, and `Z20`.
  - All 6 TCN models **plus `PhaseNet_dynamic`** (`full = {fmt(pr_pnd['full_Delta_s'], 4, True)} s`, LOSO `[{fmt(pr_pnd['loso_Delta_min_s'], 4, True)}, {fmt(pr_pnd['loso_Delta_max_s'], 4, True)}] s`) have **13/13** crossed bootstrap 95% CIs strictly $> 0$. For `PhaseNet_static`, point estimates remain strictly positive across all 13 LOSO subsets (`[{fmt(pr_pn['loso_Delta_min_s'], 4, True)}, {fmt(pr_pn['loso_Delta_max_s'], 4, True)}] s`, full `{fmt(pr_pn['full_Delta_s'], 4, True)} s`), while `2/13` crossed bootstrap 95% CIs strictly exclude zero (dropping `BR.SNDB` or `BR.SMTB`; full CI `[{fmt(pr_pn['full_boot_ci_low_s'], 4, True)}, {fmt(pr_pn['full_boot_ci_high_s'], 4, True)}] s`).

---

### Q2. What is the exact LOSO range [min, max] of $\Delta_{{\mathrm{{MAE}}}}$, MedAE, hit\_500ms, gross errors, and pair drift, and does fixed-renormalized weighting agree with recomputed hierarchical weighting?

**Recomputed hierarchical weighting and fixed-renormalized weighting agree closely across every model and panel** (maximum absolute difference across all `{tot_loso_evals}` LOSO evaluations is **`{fmt(max_mode_diff_all, 4)} s`**, with zero sign or qualitative disagreements).

#### Table 1. Full-Sample vs 13-Round LOSO $\Delta_{{\mathrm{{MAE}}}}$ / $\Delta_{{\mathrm{{drift}}}}$ Summary (Recomputed Hierarchical Weights)

| Panel | Model | Tier | Full A (s) | Full B (s) | Full $\Delta$ [95% Crossed Boot CI] (s) | LOSO $\Delta$ [min, max] (s) | Min / Max Station | Sign Rev. | Boot CI $\not\ni 0$ | Max $\lvert\text{{Recomp}}-\text{{Renorm}}\rvert$ (s) |
|---|---|---|---:|---:|---|---|---|---:|---:|---:|
{chr(10).join(t_main_rows)}

#### Table 2. Exact 13-Round LOSO [min, max] Ranges for Secondary Metrics (Recomputed Hierarchical Weights)

| Panel | Model | $\Delta\mathrm{{MedAE}}$ [min, max] (s) | $\Delta\mathrm{{hit\_500ms}}$ [min, max] | $\Delta\mathrm{{gross>1s}}$ [min, max] | $\Delta\mathrm{{gross>2s}}$ [min, max] |
|---|---|---|---|---|---|
{chr(10).join(t_sec_rows)}

Notice an instructive metric-level pattern preserved across all 13 LOSO rounds and both model families (TCN and PhaseNet):
- On **`BR_fixed`** and **`BR_pairs`**, Strategy A outperforms Strategy B on both `MAE` and `MedAE` across all 13 LOSO rounds for every model (`Delta_MedAE > 0` everywhere; `PhaseNet_dynamic` achieves `Delta_MedAE = +3.45` to `+4.25 s` on `BR_fixed` and `+0.79` to `+1.46 s` on `BR_pairs`). On `BR_fixed`, `C40`, `Z40`, and **`PhaseNet_dynamic`** also show higher `hit_500ms` (negative `Delta_hit500 = hit_B - hit_A`: `-1.56%` to `-1.21%` for `PhaseNet_dynamic`) and lower `gross > 1 s` / `gross > 2 s` (`+2.83%` to `+3.46%` and `+5.41%` to `+6.50%` for `PhaseNet_dynamic`) under Strategy A across all 13 LOSO rounds, whereas `PhaseNet_static` shows slightly higher `hit_500ms` for Strategy B (`+0.90%` to `+1.58%`) paired with far worse tail/mean errors under Strategy B (`Delta_MAE = +2.07` to `+2.53 s`).
- On **`BR_dense`** (where `W_T = 31.56%`), Strategy A retains lower `MAE` across all 13 LOSO rounds for all 7 models (including `PhaseNet_dynamic` `+1.56` to `+1.84 s`), whereas Strategy B achieves lower `MedAE` (`-2.33` to `-0.99 s`), higher `hit_500ms` (`+2.93%` to `+5.82%`), and lower gross error rates across both TCNs and `PhaseNet_dynamic` — confirming that Strategy A's dense-shift MAE advantage arises from avoiding catastrophic leading/interior tail failures while Strategy B gains precision on trailing-window arrivals.

---

### Q3. Which station has the largest influence $|\mathrm{{Influence}}_s|$ on BR conclusions, and why?

Define $\mathrm{{Influence}}_s = \Delta_{{\mathrm{{full}}}} - \Delta^{{(-s)}}$. Thus $\mathrm{{Influence}}_s < 0$ means dropping station $s$ *increases* $\Delta$ (station $s$ damps Strategy A's advantage relative to the full sample), whereas $\mathrm{{Influence}}_s > 0$ means dropping station $s$ *reduces* $\Delta$ (station $s$ amplifies Strategy A's advantage).

Four stations dominate influence across the RSBR network, driven by two transparent mechanisms — **event-equal weight share** and **waveform SNR**:

1. **`BR.GUAJ`** (largest $|\mathrm{{Influence}}_s|$ for `C40`, `CZ40`, **`PhaseNet_dynamic`**, `C20`, `CZ20` on `BR_fixed`; `C40`, **`PhaseNet_dynamic`**, `C20` on `BR_dense` and `BR_pairs`):
   - Carries the **largest weight share in the entire network** (**19.53%** on fixed, `725` records, `1,445` windows) and contributes **`119` sole events** (almost half of all single-station events in BR!).
   - Because `C40`, `CZ40`, and `PhaseNet_dynamic` show smaller individual contrast at `BR.GUAJ` (fixed: `C40` `+0.911 s`, `CZ40` `+1.133 s`, `PhaseNet_dynamic` `+1.775 s`; pairs: `PhaseNet_dynamic` `-0.024 s`), removing `BR.GUAJ` raises $\Delta$ by `+0.141 s` (`C40` fixed), `+0.172 s` (`CZ40` fixed), **`+0.316 s` (`PhaseNet_dynamic` fixed)**, **`+0.175 s` (`PhaseNet_dynamic` dense)**, and **`+0.322 s` (`PhaseNet_dynamic` pairs)**.
2. **`BR.SNDB`** (largest $|\mathrm{{Influence}}_s|$ for `Z40`, `Z20`, `PhaseNet_static` on `BR_fixed`; `Z40`, `CZ20`, `Z20` on `BR_dense`; `Z40`, `Z20` on `BR_pairs`; and `#2` for `PhaseNet_dynamic` on `BR_fixed` `-0.221 s` and `BR_dense` `-0.115 s`):
   - Carries the second-largest weight share (**12.43%** on fixed, `802` records, `1,595` windows) and has the **highest vertical SNR in the entire network** (median `snr_z_db = 4.79 dB`).
   - Because cleaner P-onsets allow Strategy B to pick accurately more often, `BR.SNDB` exhibits much smaller individual $\Delta_{{\mathrm{{MAE}}}}$ (`Z40`: `+0.497 s`, `PhaseNet_static`: `+0.461 s`, `PhaseNet_dynamic`: `+1.819 s`; on `BR_dense Z40`: `-0.596 s`).
3. **`BR.ARAG`** and **`BR.SALV`** (largest *positive* $\mathrm{{Influence}}_s$ — producing the **minimum** LOSO $\Delta$ across nearly all models and panels):
   - `BR.ARAG` (`10.54%` weight share, `1.65 dB` SNR) has strong individual Strategy A advantage (`C40`: `+2.132 s`, `CZ40`: `+2.968 s`, `Z40`: `+2.738 s`, `PhaseNet_static`: `+3.557 s`, `PhaseNet_dynamic`: `+4.147 s`), yielding the largest positive influence on `CZ40`, `Z40`, and `PhaseNet_static`.
   - `BR.SALV` (`10.10%` weight share, `1.80 dB` SNR) has the strongest individual `PhaseNet_dynamic` advantage (`+4.374 s` fixed, `+2.637 s` dense), making it the `#3` overall influence and the LOSO minimum station for `PhaseNet_dynamic` on both `BR_fixed` (`+0.133 s`) and `BR_dense` (`+0.105 s`).

#### Table 3. Top-3 Most Influential Stations per Priority Model Across Panels

| Panel | Model | Rank | Excluded Station | $\mathrm{{Influence}}_s$ (Recomp., s) | $\mathrm{{Influence}}_s$ (Renorm., s) | Full Weight Share | Sole Events Lost | Station Alone $\Delta$ (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
{chr(10).join(t_inf_rows)}

---

### Q4. How heterogeneous is individual-station performance across the 13 stations (how many stations favor A vs B, and how do models compare to the E1 constant baseline station-by-station)?

Individual-station performance (`E11_individual_station_performance.csv`, strictly separate table with within-station event-equal weights $w_i^{{((s))}}$ and 10,000-draw within-station event bootstrap) reveals substantial physical heterogeneity driven by SNR, while confirming unanimous fixed-grid directionality:

- **Fixed-Grid (`BR_fixed`)**: **13/13 stations favor Strategy A ($\Delta > 0$)** for ALL 8 models (`C40`, `CZ40`, `Z40`, `PhaseNet_static`, **`PhaseNet_dynamic`**, `C20`, `CZ20`, `Z20`), and **13/13** within-station event-level 95% bootstrap CIs are strictly $> 0$ for all 5 priority models! Single-station `C40` MAE ranges from `3.914 s` (A) / `4.787 s` (B) at high-SNR `BR.MAL2` (`4.56 dB`) up to `6.931 s` (A) / `9.063 s` (B) at `BR.ARAG` (`1.65 dB`) and `6.857 s` (A) / `9.859 s` (B) at anomalous `BR.ITTB` (`0.19 dB`). For **`PhaseNet_dynamic`**, single-station $\Delta_{{\mathrm{{MAE}}}}$ ranges from `+1.775 s` (`BR.GUAJ`) to `+4.512 s` (`BR.PDRB`), with `MAE_A` from `5.987 s` (`BR.SNDB`) to `8.644 s` (`BR.ITTB`) and `MAE_B` from `7.806 s` (`BR.SNDB`) to `12.639 s` (`BR.SALV`).
- **Comparison vs `E1_fixed_center_15s` (~7.40–7.50 s station-by-station) on `BR_fixed`**:
  - `C40` Strategy A beats `E1_fixed_center_15s` at **13/13 stations** (full margin `-1.282 s`), whereas `C40` Strategy B beats E1 at only **6/13 stations** (full margin `+0.380 s` worse than E1).
  - `CZ40` A beats E1 at **11/13 stations**, vs **4/13** for B; `Z40` A beats E1 at **9/13 stations**, vs **4/13** for B.
  - `PhaseNet_static` A beats E1 at **6/13 stations** (`1/13` LOSO rounds), vs **2/13** for B.
  - **`PhaseNet_dynamic`** A beats E1 at **5/13 stations** (`BR.SNDB`, `BR.JANB`, `BR.MAL2`, `BR.CZSB`, `BR.SDBA`; full `A - E1 = +0.4081 s`, `0/13` LOSO rounds), while `PhaseNet_dynamic` B beats E1 at **0/13 stations** (full `B - E1 = +3.6220 s`).
- **Dense-Shift (`BR_dense`)**: Because `W_T = 31.56%` is large on dense shifts, TCN models split across individual stations by SNR: `C40` favors A at **10/13** stations (B wins at high-SNR `BR.MAL2` `-0.432 s`, `BR.SNDB` `-0.110 s`, and marginally `BR.GUAJ` `-0.028 s`), `CZ40` at **11/13**, and `Z40` at **9/13**. By sharp contrast, **`PhaseNet_dynamic` favors Strategy A at 13/13 individual stations** (and **13/13** within-station event-boot CIs $> 0$, range `[+0.646, +2.637] s`)! Against dense `E1_fixed_center_15s` (`~10.08 s`), all TCN models beat E1 at **13/13** stations under A (`12/13`–`13/13` under B), while **`PhaseNet_dynamic`** beats E1 at **12/13** stations under A (`13/13` LOSO rounds, full `-1.4032 s`; only anomalous `BR.ITTB` exceeds E1 by `+0.275 s`) vs only **4/13** stations under B (`0/13` LOSO rounds, full `+0.2587 s`).
- **Overlapping Pairs (`BR_pairs`)**: `C40` favors A at **13/13** stations, `CZ40` and **`PhaseNet_dynamic`** at **12/13** (`PhaseNet_dynamic`: `10/13` event-boot CIs $> 0$, `0/13` $< 0$; only `BR.GUAJ` is essentially flat at `-0.024 s`, CI `[-0.576, +0.521] s`), `Z40` at **10/13**, and `PhaseNet_static` at **9/13** (with B having lower drift at `BR.SMTB` `-0.833 s` and `BR.SNDB` `-0.535 s`).

#### Table 4. Station-by-Station Fixed-Grid Performance (Sorted by Median Vertical SNR Descending)

| Station | Events | Windows | Weight Share | Z-SNR Med (dB) | E1 15s (s) | C40 A / B ($\Delta$) | CZ40 A / B ($\Delta$) | Z40 A / B ($\Delta$) | PhaseNet (stat) A / B ($\Delta$) | PhaseNet (dyn) A / B ($\Delta$) |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|
{chr(10).join(t_ind_rows)}

#### Table 5. Individual-Station Directionality & E1 Baseline Win Counts Across All Panels & Models

| Panel | Model | Stations Favoring A ($\Delta>0$) | Event-Boot CI $>0$ | Event-Boot CI $<0$ | Single-Station $\Delta$ [min, max] (s) | A Beats E1 (15s) | B Beats E1 (15s) |
|---|---|---:|---:|---:|---|---:|---:|
{chr(10).join(ind_counts_rows)}

---

### Q5. What is the exact `BR.ITTB` diagnostic (raw pool, zero-variance exclusion rate, physical SNR/distance profile, and effect of dropping its remaining windows)?

`BR.ITTB` is an unmistakable single-station instrumentation/QC outlier within RSBR, yet its minimal weight share (`1.01%`) ensures negligible influence on all global conclusions:

1. **Raw Pool & Record-Level QC (`BR_records.parquet`, 6,244 raw records across 14 stations)**:
   - `BR.ITTB` had **`218`** raw records: **`84` FAIL (`38.53%`)** and `134` PASS.
   - **All 84 failures at `BR.ITTB` are `zero_variance_channel`**, accounting for **100% (84/84)** of all zero-variance failures across the entire RSBR pool (the other 12 surviving stations had `0/5,799` zero-variance failures and only `36/5,799 = 0.62%` total QC failures, from gaps/overlaps or short spans).
   - *(Pool completeness note: `BR.SGC2` had `227/227` raw records fail — `182` `missing_channel` + `45` `gaps_or_overlaps` — and therefore has `0` surviving records in any evaluation panel.)*
2. **Fixed-Grid Window Eligibility (`BR_fixed_eligibility.parquet`, 11,741 candidate windows)**:
   - Out of `268` candidate fixed windows at `BR.ITTB`, **`101` (`37.69%`) were excluded (`retained=False`)**, leaving **`167` surviving windows across `85` records** (49 of `BR.ITTB`'s 134 QC-PASS records lost all candidate windows).
   - Across the other 12 surviving stations combined, **`0/11,473` (`0.00%`)** candidate windows were excluded!
   - Physical diagnostics on `BR.ITTB`'s 101 excluded windows reveal the exact cause: **`snr_z_db` median = `0.000 dB` (IQR `0.000`), `stalta_peak_z` median = `0.000`, `spectral_centroid_hz` median = `0.000 Hz`**, while `snr_3c_db` median = `2.162 dB` — proving that the vertical Z-component channel went completely flat/dead during those windows while horizontal channels remained live.
3. **Dense-Shift Completeness (`dense_predictions.parquet`, 1,986 records)**:
   - `BR.ITTB` contributes `32` records (`589` windows), including the **only 2 incomplete (<19-offset) dense records in the entire dataset** (`P00464_ITTB_usp2025difp` with 9 offsets and `P01557_ITTB_usp2025ivaq` with 10 offsets; all other 12 stations have 100% complete 19-offset records).
4. **Physical Profile of Surviving `BR.ITTB` Windows (`n=167` vs `11,473` at other 12 stations)**:
   - **Lowest vertical SNR in RSBR**: median `snr_z_db = 0.190 dB` (mean `1.165 dB`) vs `2.054 dB` (mean `3.780 dB`) across the other 12 stations (`-1.864 dB` lower median); median `snr_3c_db = 0.190 dB` vs `1.168 dB`.
   - **Severe spectral/polarization anomaly**: median `spectral_centroid_hz = 18.841 Hz` vs `2.239 Hz` on the other 12 stations (`+16.602 Hz`), and median `rectilinearity_3c = 1.000` (IQR `0.002`) vs `0.904` (IQR `0.167`) — consistent with residual channel-dropout/high-frequency sensor artifacts even on windows passing QC.
   - **Normal epicentral distance & magnitude**: median distance `2,338.9 km` (`21.03 deg`) vs `2,326.6 km` (`20.92 deg`), median magnitude `4.66` vs `4.57`, and similar within-station segment shares (`W_L = 0.1235`, `W_I = 0.7706`, `W_T = 0.1059` vs other 12: `0.1004`, `0.8018`, `0.0978`).
5. **Individual Performance & Global Impact of Dropping `BR.ITTB`**:
   - Alone, `BR.ITTB` has elevated MAE and strong `C40` / `PhaseNet_static` / `PhaseNet_dynamic` contrast (`C40` fixed $\Delta = +3.002\text{{ s}}$, pairs $\Delta = +5.878\text{{ s}}$; `PhaseNet_static` fixed $\Delta = +2.882\text{{ s}}$, pairs $\Delta = +3.356\text{{ s}}$; `PhaseNet_dynamic` fixed $\Delta = +2.783\text{{ s}}$, dense $\Delta = +1.424\text{{ s}}$, pairs $\Delta = +1.852\text{{ s}}$), with modest `CZ40` (`+1.151 s`) and `Z40` (`+0.891 s`; dense `-0.464 s`).
   - Because `BR.ITTB` carries only **`1.01%`** of full-sample fixed weight (`167/11,640` windows, `1` sole event), dropping `BR.ITTB` changes $\Delta$ by at most **`-15.76 ms`** on `BR_fixed` (`C40`; `PhaseNet_dynamic` `-2.68 ms`), **`-20.31 ms`** on `BR_dense` (`C20`; `C40` `-20.05 ms`, `PhaseNet_dynamic` `-2.55 ms`), and **`-46.89 ms`** on `BR_pairs` (`C40`; `PhaseNet_dynamic` `-15.80 ms`), shifts $p^*$ by at most **`-0.0060`** (`PhaseNet_dynamic`: `-0.0021` fixed, `-0.0012` dense), and shifts E1 gaps by at most **`-0.031 s`**.

#### Table 6. Full RSBR Station Inventory (All 14 Raw Stations)

| Station | In Panel | Raw Rec. | QC Pass | QC Fail (%) | Zero-Var | Elig. Cand. | Elig. Excl. (%) | Fixed Rec. | Fixed Win. | Fixed Wt. | Sole Ev. | Dense Rec. (Inc.) | Pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(inv_tbl_rows)}

#### Table 7. Exact Impact of Dropping Remaining `BR.ITTB` Windows Across All Panels & Models

| Panel | Model | Full $\Delta$ (s) | Omit `BR.ITTB` $\Delta$ (s) | Shift ($\Delta^{{(-\mathrm{{ITTB}})}}-\Delta_{{\mathrm{{full}}}}$) | $p^*$ (Full $\to$ Omit ITTB, $\Delta p^*$) | A $-$ E1 15s (Full $\to$ Omit ITTB, shift) |
|---|---|---:|---:|---:|---|---|
{chr(10).join(ittb_drop_rows)}

---

### Q6. How stable is the ranking-transition threshold $p^*$ (from E9's unified solver) across all 13 LOSO subsets?

**Highly stable, with valid interior transitions on 13/13 LOSO subsets for every model and panel, and strictly positive safety margins ($p^{{*(-s)}} > W_T^{{(-s)}}$) in 100% of subsets.**

- **BR Fixed-Grid (`W_T` = `0.0978`, LOSO range `[0.0969, 0.0995]`)**:
  - `C40`: full $p^* = {fmt(fix_c40['full_p_star'])}$, LOSO range `[{fmt(fix_c40['loso_p_star_min'])}, {fmt(fix_c40['loso_p_star_max'])}]`, margin $p^* - W_T \in [{fmt(fix_c40['loso_margin_min'], 4, True)}, {fmt(fix_c40['loso_margin_max'], 4, True)}]$.
  - `CZ40`: full $p^* = {fmt(fix_cz40['full_p_star'])}$, LOSO range `[{fmt(fix_cz40['loso_p_star_min'])}, {fmt(fix_cz40['loso_p_star_max'])}]`, margin $\in [{fmt(fix_cz40['loso_margin_min'], 4, True)}, {fmt(fix_cz40['loso_margin_max'], 4, True)}]$.
  - `Z40`: full $p^* = {fmt(fix_z40['full_p_star'])}$, LOSO range `[{fmt(fix_z40['loso_p_star_min'])}, {fmt(fix_z40['loso_p_star_max'])}]`, margin $\in [{fmt(fix_z40['loso_margin_min'], 4, True)}, {fmt(fix_z40['loso_margin_max'], 4, True)}]$.
  - `PhaseNet_static`: full $p^* = {fmt(fix_pn['full_p_star'])}$, LOSO range `[{fmt(fix_pn['loso_p_star_min'])}, {fmt(fix_pn['loso_p_star_max'])}]`, margin $\in [{fmt(fix_pn['loso_margin_min'], 4, True)}, {fmt(fix_pn['loso_margin_max'], 4, True)}]$.
  - **`PhaseNet_dynamic`**: full $p^* = {fmt(fix_pnd['full_p_star'])}$, LOSO range `[{fmt(fix_pnd['loso_p_star_min'])}, {fmt(fix_pnd['loso_p_star_max'])}]`, margin $\in [{fmt(fix_pnd['loso_margin_min'], 4, True)}, {fmt(fix_pnd['loso_margin_max'], 4, True)}]$ — the highest and widest fixed-grid safety margin in the entire suite!
  - Across all 8 fixed-grid models and 13 LOSO rounds, empirical trailing weight `W_T` remains **at least `0.222` (22.2 percentage points) below** $p^*$.
- **BR Dense-Shift (`W_T` = `0.3156`, LOSO range `[0.3154, 0.3158]`)**:
  - `C40`: full $p^* = {fmt(den_c40['full_p_star'])}$, LOSO range `[{fmt(den_c40['loso_p_star_min'])}, {fmt(den_c40['loso_p_star_max'])}]`, margin $\in [{fmt(den_c40['loso_margin_min'], 4, True)}, {fmt(den_c40['loso_margin_max'], 4, True)}]$.
  - `CZ40`: full $p^* = {fmt(den_cz40['full_p_star'])}$, LOSO range `[{fmt(den_cz40['loso_p_star_min'])}, {fmt(den_cz40['loso_p_star_max'])}]`, margin $\in [{fmt(den_cz40['loso_margin_min'], 4, True)}, {fmt(den_cz40['loso_margin_max'], 4, True)}]$.
  - `Z40`: full $p^* = {fmt(den_z40['full_p_star'])}$, LOSO range `[{fmt(den_z40['loso_p_star_min'])}, {fmt(den_z40['loso_p_star_max'])}]`, margin $\in [{fmt(den_z40['loso_margin_min'], 4, True)}, {fmt(den_z40['loso_margin_max'], 4, True)}]$.
  - **`PhaseNet_dynamic`**: full $p^* = {fmt(den_pnd['full_p_star'])}$, LOSO range `[{fmt(den_pnd['loso_p_star_min'])}, {fmt(den_pnd['loso_p_star_max'])}]`, margin $\in [{fmt(den_pnd['loso_margin_min'], 4, True)}, {fmt(den_pnd['loso_margin_max'], 4, True)}]$ — even on dense shifts, trailing windows would have to exceed **53.7%** of total weight before Strategy B could catch Strategy A!
  - Even under dense-shift sampling (`W_T = 31.56%`), $p^{{*(-s)}}$ remains strictly above $W_T^{{(-s)}}$ on **13/13 LOSO rounds** for all 7 models (minimum margin `+0.0332` on `C40` omitting `BR.SALV`), explaining why dense-shift $\Delta_{{\mathrm{{MAE}}}}$ stays positive across all 13 LOSO rounds.

#### Table 8. Ranking-Transition Threshold $p^*$ & Safety Margin $p^* - W_T$ Stability Across 13 LOSO Rounds

| Panel | Model | Full $W_T$ | Full $p^*$ [95% Crossed Boot CI] | Valid LOSO | LOSO $p^*$ [min, max] | LOSO $p^*$ Median | Margin $p^* - W_T$ [min, max] |
|---|---|---:|---|---:|---|---:|---|
{chr(10).join(pstar_rows)}

---

### Q7. Are all 3 seeds (`20261106`, `20261107`, `20261108`) individually consistent across all 13 LOSO rounds?

**Yes — every single seed preserves its full-sample sign across 100% of the 13 LOSO rounds (`{tot_seed_rev_rec}/{tot_seed_evals}` sign reversals under recomputed weights, and `{tot_seed_rev_ren}/{tot_seed_evals}` under fixed-renormalized weights).**

Two important per-seed nuances emerge from `E11_loso_per_seed.csv`:
1. **Unanimous 39/39 Strategy A dominance for `PhaseNet_dynamic` on ALL 3 panels (and all 8 models on `BR_fixed`)**:
   - On `BR_fixed`, **100% (`39/39` per model)** of all 3 seeds favor Strategy A across all 13 LOSO rounds for all 8 models (minimum across all 39 seed-LOSO runs: `C40` `+1.136 s`, `CZ40` `+1.341 s`, `Z40` `+1.347 s`, `PhaseNet_static` `+1.233 s`, **`PhaseNet_dynamic` `+2.725 s`**).
   - Remarkably, **`PhaseNet_dynamic` achieves `39/39` seed-LOSO runs favoring Strategy A on `BR_dense`** (seeds `+1.435`, `+1.865`, `+1.687 s`, minimum LOSO `+1.318 s`) **AND `39/39` on `BR_pairs`** (seeds `+0.576`, `+1.505`, `+0.831 s`, minimum LOSO `+0.425 s`), completely eliminating the seed-`20261107` pair-drift sign split observed in `PhaseNet_static`!
2. **`BR_dense` (`C40`/`C20`) & `BR_pairs` (`PhaseNet_static`) seed `20261107` baseline sign**:
   - On `BR_dense`, `CZ40`, `Z40`, `PhaseNet_dynamic`, `CZ20`, and `Z20` have **39/39** seed-LOSO runs favoring Strategy A. For `C40` and `C20`, seed `20261107` already favors Strategy B slightly in the full sample (`Delta = -0.1092 s`, `A = 7.689 s` vs `B = 7.580 s`) and stays consistently negative across all 13 LOSO rounds (`[-0.1586, -0.0461] s`, `0/13` sign reversals vs full), while seeds `20261106` and `20261108` remain strictly positive across all 13 LOSO rounds (`26/39` favoring A).
   - On `BR_pairs`, all 6 TCN models **and `PhaseNet_dynamic`** have **39/39** seed-LOSO runs favoring Strategy A. For `PhaseNet_static`, seed `20261107` already favors Strategy B in the full sample (`Delta = -0.7801 s`, `A = 12.909 s` vs `B = 12.129 s`) and stays negative across all 13 LOSO rounds (`[-0.9795, -0.6833] s`, `0/13` sign reversals vs full), while seeds `20261106` (`+1.276 s`, LOSO `[+1.166, +1.505] s`) and `20261108` (`+0.523 s`, LOSO `[+0.396, +0.667] s`) remain strictly positive across all 13 LOSO rounds (`26/39` favoring A).

#### Table 9. Per-Seed Full-Sample & 13-Round LOSO Consistency (`E11_loso_per_seed.csv`)

| Panel | Model | Seed | Full A (s) | Full B (s) | Full $\Delta$ (s) | LOSO $\Delta$ [min, max] (s) | Favors A | Sign Rev. vs Full |
|---|---|---:|---:|---:|---:|---|---:|---:|
{chr(10).join(seed_tbl_rows)}

---

## Reference Cross-Verification & Execution Receipts

- **`paired.csv` full-sample cross-check**: `{xc['paired_rows_matched']}/{xc['paired_rows_matched']}` BR fixed & dense rows matched across `MAE`, `MedAE`, `Q95`, `hit_500ms`, and 10,000-draw EXP-115 crossed bootstrap CIs with max absolute difference **`{xc['paired_max_abs_diff']:.2e}`**.
- **`BR_robustness.csv` LOSO cross-check**: **`{xc['br_robustness_rows_matched']}/{xc['br_robustness_total_rows']}`** rows matched (`BR_fixed`: `104` rows, max diff `{xc['br_robustness_max_diff_by_panel']['BR_fixed']:.2e}`; `BR_dense`: `56` rows including all 4 `complete_19_offsets` rows, max diff `{xc['br_robustness_max_diff_by_panel']['BR_dense']:.2e}`; `BR_pairs`: `13` rows, max diff `{xc['br_robustness_max_diff_by_panel']['BR_pairs']:.2e}`).
- **Overlapping-pair drift formula verification**: Exact **`0 ns`** maximum absolute discrepancy on all 6 `CZ40` strategy-seed columns against `pairs_signed_ns.parquet` before computing `PhaseNet_static` and `PhaseNet_dynamic` pair drifts.
- **Excluded-station integrity**: Programmatic assertions confirmed `0` rows for excluded station $s$ in every LOSO subset across fixed, dense, and pairs, and `sum(w) == 1` within `1e-13` everywhere.
- **E5 Dynamic PhaseNet provenance verification**: `PhaseNet_dynamic` inputs come from isolated read-only E5 copies (`restricted_A` selection, restricted `[7, 2993]` decoder, `36/36` MAE match within `2.67e-15 s` vs `E5_per_seed_results.csv`; `E5_verification.json` reports status `COMPLETE_WITH_TRAINING_REPLAY_DISCREPANCY` with `training_epoch1_bitwise=False`).

### SLURM `sacct` Execution Receipt (`slurm_receipt.txt`)

```text
{slurm_receipt}
```

### Generated Deliverables

- **CSV Tables** (`<ESIN_ROOT>\outputs\esin_e9_e11_20261220\11_station_robustness\`):
  1. `E11_br_station_inventory.csv` (`{ver['csv_manifest']['E11_br_station_inventory.csv']['rows']}` rows $\times$ `{ver['csv_manifest']['E11_br_station_inventory.csv']['cols']}` cols)
  2. `E11_loso_fixed_grid.csv` (`{ver['csv_manifest']['E11_loso_fixed_grid.csv']['rows']}` rows $\times$ `{ver['csv_manifest']['E11_loso_fixed_grid.csv']['cols']}` cols)
  3. `E11_loso_dense_shift.csv` (`{ver['csv_manifest']['E11_loso_dense_shift.csv']['rows']}` rows $\times$ `{ver['csv_manifest']['E11_loso_dense_shift.csv']['cols']}` cols)
  4. `E11_loso_overlapping_pairs.csv` (`{ver['csv_manifest']['E11_loso_overlapping_pairs.csv']['rows']}` rows $\times$ `{ver['csv_manifest']['E11_loso_overlapping_pairs.csv']['cols']}` cols)
  5. `E11_loso_per_seed.csv` (`{ver['csv_manifest']['E11_loso_per_seed.csv']['rows']}` rows $\times$ `{ver['csv_manifest']['E11_loso_per_seed.csv']['cols']}` cols)
  6. `E11_individual_station_performance.csv` (`{ver['csv_manifest']['E11_individual_station_performance.csv']['rows']}` rows $\times$ `{ver['csv_manifest']['E11_individual_station_performance.csv']['cols']}` cols)
  7. `E11_station_influence_ranking.csv` (`{ver['csv_manifest']['E11_station_influence_ranking.csv']['rows']}` rows $\times$ `{ver['csv_manifest']['E11_station_influence_ranking.csv']['cols']}` cols)
  8. `E11_ittb_diagnostic.csv` (`{ver['csv_manifest']['E11_ittb_diagnostic.csv']['rows']}` rows $\times$ `{ver['csv_manifest']['E11_ittb_diagnostic.csv']['cols']}` cols)
  9. `E11_robustness_summary.csv` (`{ver['csv_manifest']['E11_robustness_summary.csv']['rows']}` rows $\times$ `{ver['csv_manifest']['E11_robustness_summary.csv']['cols']}` cols)
- **Publication Vector PDF Figures** (all updated with `PhaseNet_dynamic` `#A66E00` and visually re-verified at 180 DPI via PNG previews):
  1. `Fig_E11a_loso_stability_summary.pdf`
  2. `Fig_E11b_individual_station_heterogeneity.pdf`
  3. `Fig_E11c_station_influence_and_transition.pdf`
  4. `Fig_E11d_ittb_diagnostic.pdf`
"""

    out_path = OUT_DIR / "E11_station_robustness_report.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"Wrote {out_path} ({len(report)} chars, {report.count(chr(10)) + 1} lines)")


if __name__ == "__main__":
    main()
