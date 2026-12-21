"""Unified 10,000-draw crossed event x station bootstrap scoring & verification
for the single-session 40-epoch symmetric TCN extended-validation rerun.

Reuses esin_e9_e11_core.py for exact integer-nanosecond error arithmetic,
hierarchical event-equal weights, and SHA-verified EXP-115 PCG64 Poisson(1)
crossed bootstrap draws across all 5 panels (CRLBD_A, CRLBD_B, BR, PNSN, CEED)
and paired CRLBD_swap interaction I = Delta_E - Delta_R.

Also checks:
  - Exact trajectory parity of CZ_A/CZ_B against archived JEPA_ESIN_T3_20261217
    tcn/cpu/science/CZ_match_A_* and CZ_static_B_*.
  - Direct within-trajectory comparison of restricted_A vs legacy two_budget_expanded_B
    vs symmetric 40-epoch expanded_B across all 18 runs (C, Z, CZ x A, B x 3 seeds).
  - Exact additive decomposition closures (|K_L + K_I + K_T - Delta| < 1e-12 and
    |H_L + H_I + H_T - I| < 1e-12).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Import unified core library (works on both hpc and local Windows)
for _cand in (
    Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_E9_E11_20261220/lib"),
    Path("<ESIN_ROOT>/work/esin_e9_e11_20261220/lib"),
):
    if _cand.exists() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))
import esin_e9_e11_core as core  # noqa: E402

VARIANTS = ("C", "Z", "CZ")
ARMS = ("A", "B")
SEEDS = core.SEEDS
SELECTION_RULES = ("restricted_A", "expanded_B", "two_budget_expanded_B")
PANELS = ("CRLBD_A", "CRLBD_B", "BR", "PNSN", "CEED")
PANEL_TO_DOMAIN = {
    "CRLBD_A": "CRLBD",
    "CRLBD_B": "CRLBD",
    "BR": "BR",
    "PNSN": "PNSN",
    "CEED": "CEED",
}
T3_SCIENCE = Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_T3_20261217/tcn/cpu/science")


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_bytes())


def save_json(path: Path, data: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def load_predictions(out_root: Path, variant: str, arm: str, seed: int, rule: str, panel: str) -> np.ndarray:
    p = out_root / "predictions" / variant / f"{variant}_{arm}_{seed}__{rule}.npz"
    with np.load(p, allow_pickle=False) as z:
        arr = np.array(z[panel], dtype=np.int64, copy=True)
    core.require(bool(np.isin(arr, core.GRID_250).all()), f"Invalid picks in {p} [{panel}]")
    return arr


def build_variant_errors(out_root: Path, variant: str, rule: str, panel: str, p_rel_ns: np.ndarray) -> dict:
    n = len(p_rel_ns)
    err_a = np.empty((n, 3), dtype=np.int64)
    err_b = np.empty((n, 3), dtype=np.int64)
    for s_idx, seed in enumerate(SEEDS):
        pa = load_predictions(out_root, variant, "A", seed, rule, panel)
        pb = load_predictions(out_root, variant, "B", seed, rule, panel)
        core.require(len(pa) == n and len(pb) == n, f"Length mismatch {variant} {rule} {panel}")
        err_a[:, s_idx] = np.abs(pa * 10_000_000 - p_rel_ns)
        err_b[:, s_idx] = np.abs(pb * 10_000_000 - p_rel_ns)
    diff = err_b - err_a
    return dict(
        err_A_ns=err_a,
        err_B_ns=err_b,
        diff_ns=diff,
        pooled_A_s=err_a.mean(axis=1) / core.SECOND,
        pooled_B_s=err_b.mean(axis=1) / core.SECOND,
        pooled_diff_s=diff.mean(axis=1) / core.SECOND,
    )


def verify_cz_parity(out_root: Path) -> dict:
    """Compare new 40-epoch CZ_A and CZ_B trajectories against archived T3 science trajectories."""
    if not T3_SCIENCE.exists():
        return {"checked": False, "reason": "T3_SCIENCE directory not present locally"}
    checks = []
    max_ce_diff = 0.0
    max_val_a_diff = 0.0
    all_order_exact = True
    all_epoch_a_exact = True
    for arm, legacy_prefix in (("A", "CZ_match_A"), ("B", "CZ_static_B")):
        for seed in SEEDS:
            new_h = read_json(out_root / "science" / f"CZ_{arm}_{seed}" / "history.json")
            old_path = T3_SCIENCE / f"{legacy_prefix}_{seed}" / "history.json"
            if not old_path.exists():
                checks.append({"run": f"CZ_{arm}_{seed}", "legacy": str(old_path), "exists": False})
                continue
            old_h = read_json(old_path)
            core.require(len(new_h) == 40 and len(old_h) == 40, f"Epoch count mismatch for CZ_{arm}_{seed}")
            ce_diffs = [abs(new_h[i]["train_ce"] - old_h[i]["train_ce"]) for i in range(40)]
            val_diffs = [abs(new_h[i]["val_restricted_A_mae_s"] - old_h[i]["select_event_equal_mae_s"]) for i in range(40)]
            order_exact = all(new_h[i]["order_sha256"] == old_h[i]["order_sha256"] for i in range(40))
            new_best_a = int(np.argmin([r["val_restricted_A_mae_s"] for r in new_h])) + 1
            old_best_a = int(np.argmin([r["select_event_equal_mae_s"] for r in old_h])) + 1
            max_ce_diff = max(max_ce_diff, max(ce_diffs))
            max_val_a_diff = max(max_val_a_diff, max(val_diffs))
            all_order_exact = all_order_exact and order_exact
            all_epoch_a_exact = all_epoch_a_exact and (new_best_a == old_best_a)
            checks.append(dict(
                run=f"CZ_{arm}_{seed}",
                legacy=f"{legacy_prefix}_{seed}",
                exists=True,
                order_exact=order_exact,
                max_train_ce_abs_diff=max(ce_diffs),
                max_val_A_abs_diff=max(val_diffs),
                new_best_epoch_A=new_best_a,
                old_best_epoch_A=old_best_a,
                best_epoch_A_exact=(new_best_a == old_best_a),
                bit_identical=(max(ce_diffs) == 0.0 and max(val_diffs) == 0.0),
            ))
    return dict(
        checked=True,
        all_order_exact=all_order_exact,
        all_best_epoch_A_exact=all_epoch_a_exact,
        max_train_ce_abs_diff=max_ce_diff,
        max_val_A_abs_diff=max_val_a_diff,
        all_bit_identical=(max_ce_diff == 0.0 and max_val_a_diff == 0.0),
        runs=checks,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--mode", choices=["auto", "hpc", "local"], default="auto")
    args = parser.parse_args()

    t0 = time.time()
    out_root = args.out_root
    tables_dir = out_root / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    paths = core.resolve_paths(args.mode)

    # 1. Selection table (18 rows) + full 720-row validation curves table
    sel_rows = []
    curve_rows = []
    for variant in VARIANTS:
        for arm in ARMS:
            for seed in SEEDS:
                run_name = f"{variant}_{arm}_{seed}"
                sel_doc = read_json(out_root / "science" / run_name / "selection.json")
                hist = read_json(out_root / "science" / run_name / "history.json")
                core.require(len(hist) == 40, f"{run_name}: expected 40 epochs, got {len(hist)}")
                tb = sel_doc["two_budget_diagnostic"]
                ep_r = int(sel_doc["restricted_A"]["best_epoch"])
                ep_e = int(sel_doc["expanded_B"]["best_epoch"])
                ep_tb = int(tb["two_budget_expanded_B_epoch"])
                sel_rows.append(dict(
                    variant=variant,
                    arm=arm,
                    seed=seed,
                    params=sel_doc["context"]["params"],
                    restricted_A_epoch=ep_r,
                    restricted_A_val_A_mae_s=sel_doc["restricted_A"]["val_restricted_A_mae_s"],
                    restricted_A_val_B_mae_s=sel_doc["restricted_A"]["val_expanded_B_mae_s"],
                    expanded_B_epoch=ep_e,
                    expanded_B_val_A_mae_s=sel_doc["expanded_B"]["val_restricted_A_mae_s"],
                    expanded_B_val_B_mae_s=sel_doc["expanded_B"]["val_expanded_B_mae_s"],
                    epoch_changed=bool(ep_r != ep_e),
                    epoch_shift=ep_e - ep_r,
                    val_B_gain_s=sel_doc["expanded_B"]["val_expanded_B_mae_s"] - sel_doc["restricted_A"]["val_expanded_B_mae_s"],
                    budget20_restricted_A_epoch=int(tb["budget20_restricted_A_epoch"]),
                    two_budget_candidate_count=int(tb["candidate_count"]),
                    two_budget_expanded_B_epoch=ep_tb,
                    two_budget_expanded_B_val_B_mae_s=float(tb["two_budget_expanded_B_val_B_mae_s"]),
                    two_budget_changed_vs_restricted=bool(tb["two_budget_changed"]),
                    full40_differs_from_two_budget=bool(ep_e != ep_tb),
                    replay_exact=bool(sel_doc["restricted_A"]["replay_exact"] and sel_doc["expanded_B"]["replay_exact"]),
                ))
                for r in hist:
                    curve_rows.append(dict(
                        variant=variant,
                        arm=arm,
                        seed=seed,
                        epoch=int(r["epoch"]),
                        train_ce=float(r["train_ce"]),
                        val_restricted_A_mae_s=float(r["val_restricted_A_mae_s"]),
                        val_expanded_B_mae_s=float(r["val_expanded_B_mae_s"]),
                        seconds=float(r["seconds"]),
                        audit_accessed=int(r["audit_accessed"]),
                    ))

    sel_df = pd.DataFrame(sel_rows)
    curve_df = pd.DataFrame(curve_rows)
    sel_df.to_csv(tables_dir / "TCN_40ep_checkpoint_selection.csv", index=False)
    curve_df.to_csv(tables_dir / "TCN_40ep_validation_curves.csv", index=False)
    print(f"Saved selection ({len(sel_df)} rows) and curves ({len(curve_df)} rows)", flush=True)

    # 2. Load panels and resampling matrices (caching CRLBD matrix once for both A and B)
    panel_dfs: dict[str, pd.DataFrame] = {}
    panel_segs: dict[str, np.ndarray] = {}
    panel_weights: dict[str, np.ndarray] = {}
    domain_resamp: dict[str, tuple] = {}

    for panel in PANELS:
        df = core.load_panel_dataframe(panel, paths)
        panel_dfs[panel] = df
        panel_segs[panel] = core.assign_segments(df, panel)
        panel_weights[panel] = df["weight"].to_numpy(dtype=np.float64)
        dom = PANEL_TO_DOMAIN[panel]
        if dom not in domain_resamp:
            print(f"Loading resampling matrices for {dom}...", flush=True)
            domain_resamp[dom] = core.load_resampling_matrices(dom, df, paths)

    # 3. Compute all panel metrics + 10,000-draw crossed bootstrap CIs
    panel_rows = []
    seed_rows = []
    decomposition_max_err = 0.0

    # Cache errors for CRLBD_A and CRLBD_B so we can compute paired CRLBD_swap right after
    crlbd_cache: dict[tuple[str, str, str], dict] = {}

    for panel in PANELS:
        df = panel_dfs[panel]
        w = panel_weights[panel]
        seg = panel_segs[panel]
        p_rel = df["p_rel_ns"].to_numpy(dtype=np.int64)
        dom = PANEL_TO_DOMAIN[panel]
        mats, (ev_lu, st_lu) = domain_resamp[dom]
        ev_idx = ev_lu.loc[df["event_id"]].to_numpy(dtype=np.int64)
        st_idx = st_lu.loc[df["station_id"]].to_numpy(dtype=np.int64)

        # Build matrix of all scalar columns to bootstrap in ONE vectorized pass per panel!
        # Columns: for each (variant, rule):
        #   MAE_A, MAE_B, Delta, K_leading, K_interior, K_trailing, K_edge, gross_gt1_A, gross_gt1_B, Delta_gross_gt1, gross_gt2_A, gross_gt2_B, Delta_gross_gt2
        # PLUS paired shifts (expanded_B - restricted_A) and (expanded_B - two_budget_expanded_B) on Delta, MAE_A, MAE_B, K_edge!
        err_map: dict[tuple[str, str], dict] = {}
        for variant in VARIANTS:
            for rule in SELECTION_RULES:
                e = build_variant_errors(out_root, variant, rule, panel, p_rel)
                err_map[(variant, rule)] = e
                if panel in ("CRLBD_A", "CRLBD_B"):
                    crlbd_cache[(panel, variant, rule)] = e

        m_lead = (seg == 0).astype(np.float64)
        m_int = (seg == 1).astype(np.float64)
        m_trail = (seg == 2).astype(np.float64)
        m_edge = m_lead + m_trail

        col_names: list[tuple] = []
        col_arrays: list[np.ndarray] = []

        for variant in VARIANTS:
            for rule in SELECTION_RULES:
                e = err_map[(variant, rule)]
                pa = e["pooled_A_s"]
                pb = e["pooled_B_s"]
                pd_ = e["pooled_diff_s"]
                g1_a = (e["err_A_ns"] > core.SECOND).mean(axis=1)
                g1_b = (e["err_B_ns"] > core.SECOND).mean(axis=1)
                g2_a = (e["err_A_ns"] > 2 * core.SECOND).mean(axis=1)
                g2_b = (e["err_B_ns"] > 2 * core.SECOND).mean(axis=1)
                h500_a = (e["err_A_ns"] <= core.SECOND // 2).mean(axis=1)
                h500_b = (e["err_B_ns"] <= core.SECOND // 2).mean(axis=1)

                for stat_name, arr in (
                    ("MAE_A_s", pa),
                    ("MAE_B_s", pb),
                    ("Delta_MAE_s", pd_),
                    ("K_leading_s", pd_ * m_lead),
                    ("K_interior_s", pd_ * m_int),
                    ("K_trailing_s", pd_ * m_trail),
                    ("K_edge_s", pd_ * m_edge),
                    ("Delta_hit_500ms", h500_b - h500_a),
                    ("Delta_gross_gt1", g1_b - g1_a),
                    ("Delta_gross_gt2", g2_b - g2_a),
                ):
                    col_names.append(("level", variant, rule, stat_name))
                    col_arrays.append(arr)

            # Paired within-trajectory shifts vs restricted_A and vs two_budget_expanded_B
            for comp_name, r_hi, r_lo in (
                ("expanded_B_minus_restricted_A", "expanded_B", "restricted_A"),
                ("two_budget_minus_restricted_A", "two_budget_expanded_B", "restricted_A"),
                ("expanded_B_minus_two_budget", "expanded_B", "two_budget_expanded_B"),
            ):
                e_hi = err_map[(variant, r_hi)]
                e_lo = err_map[(variant, r_lo)]
                d_shift = e_hi["pooled_diff_s"] - e_lo["pooled_diff_s"]
                a_shift = e_hi["pooled_A_s"] - e_lo["pooled_A_s"]
                b_shift = e_hi["pooled_B_s"] - e_lo["pooled_B_s"]
                for stat_name, arr in (
                    ("MAE_A_s", a_shift),
                    ("MAE_B_s", b_shift),
                    ("Delta_MAE_s", d_shift),
                    ("K_leading_s", d_shift * m_lead),
                    ("K_interior_s", d_shift * m_int),
                    ("K_trailing_s", d_shift * m_trail),
                    ("K_edge_s", d_shift * m_edge),
                ):
                    col_names.append(("shift", variant, comp_name, stat_name))
                    col_arrays.append(arr)

        val_mat = np.column_stack(col_arrays)
        t_b = time.time()
        boot = core.crossed_event_station_bootstrap(ev_idx, st_idx, mats, w, val_mat, workers=args.workers)
        print(f"Bootstrap {panel} ({len(col_names)} cols x 10,000 draws) done in {time.time() - t_b:.1f}s", flush=True)

        ci_lookup: dict[tuple, dict] = {}
        for idx, key in enumerate(col_names):
            ci_lookup[key] = core.summarize_bootstrap_draws(boot[:, idx])

        # Populate panel_rows & seed_rows
        for variant in VARIANTS:
            for rule in SELECTION_RULES:
                e = err_map[(variant, rule)]
                wm = core.compute_weighted_metrics(e["err_A_ns"], e["err_B_ns"], w, include_quantiles=True)
                seg_m = core.compute_segment_weighted_means(e["pooled_A_s"], e["pooled_B_s"], w, seg)
                k_sum_err = abs((seg_m["leading"]["K_g_s"] + seg_m["interior"]["K_g_s"] + seg_m["trailing"]["K_g_s"]) - wm["Delta_MAE_s"])
                core.require(k_sum_err < 1e-12, f"Additive K closure failed on {panel} {variant} {rule}: {k_sum_err}")
                decomposition_max_err = max(decomposition_max_err, k_sum_err)

                k_edge = seg_m["leading"]["K_g_s"] + seg_m["trailing"]["K_g_s"]
                row = dict(
                    panel=panel,
                    row_type="level",
                    variant=variant,
                    selection_rule=rule,
                    windows=len(df),
                    events=int(df["event_id"].nunique()),
                    stations=int(df["station_id"].nunique()),
                    MAE_A_s=wm["MAE_A_s"],
                    MAE_A_ci_low=ci_lookup[("level", variant, rule, "MAE_A_s")]["ci_low"],
                    MAE_A_ci_high=ci_lookup[("level", variant, rule, "MAE_A_s")]["ci_high"],
                    MAE_B_s=wm["MAE_B_s"],
                    MAE_B_ci_low=ci_lookup[("level", variant, rule, "MAE_B_s")]["ci_low"],
                    MAE_B_ci_high=ci_lookup[("level", variant, rule, "MAE_B_s")]["ci_high"],
                    Delta_MAE_s=wm["Delta_MAE_s"],
                    Delta_ci_low=ci_lookup[("level", variant, rule, "Delta_MAE_s")]["ci_low"],
                    Delta_ci_high=ci_lookup[("level", variant, rule, "Delta_MAE_s")]["ci_high"],
                    Delta_prop_lt_0=ci_lookup[("level", variant, rule, "Delta_MAE_s")]["prop_lt_0"],
                    K_leading_s=seg_m["leading"]["K_g_s"],
                    K_leading_ci_low=ci_lookup[("level", variant, rule, "K_leading_s")]["ci_low"],
                    K_leading_ci_high=ci_lookup[("level", variant, rule, "K_leading_s")]["ci_high"],
                    K_interior_s=seg_m["interior"]["K_g_s"],
                    K_interior_ci_low=ci_lookup[("level", variant, rule, "K_interior_s")]["ci_low"],
                    K_interior_ci_high=ci_lookup[("level", variant, rule, "K_interior_s")]["ci_high"],
                    K_trailing_s=seg_m["trailing"]["K_g_s"],
                    K_trailing_ci_low=ci_lookup[("level", variant, rule, "K_trailing_s")]["ci_low"],
                    K_trailing_ci_high=ci_lookup[("level", variant, rule, "K_trailing_s")]["ci_high"],
                    K_edge_s=k_edge,
                    K_edge_ci_low=ci_lookup[("level", variant, rule, "K_edge_s")]["ci_low"],
                    K_edge_ci_high=ci_lookup[("level", variant, rule, "K_edge_s")]["ci_high"],
                    MedAE_A_s=wm["MedAE_A_s"],
                    MedAE_B_s=wm["MedAE_B_s"],
                    Delta_MedAE_s=wm["Delta_MedAE_s"],
                    Q95_A_s=wm["Q95_A_s"],
                    Q95_B_s=wm["Q95_B_s"],
                    Delta_Q95_s=wm["Delta_Q95_s"],
                    hit_500ms_A=wm["hit_500ms_A"],
                    hit_500ms_B=wm["hit_500ms_B"],
                    Delta_hit_500ms=wm["Delta_hit_500ms"],
                    Delta_hit_500ms_ci_low=ci_lookup[("level", variant, rule, "Delta_hit_500ms")]["ci_low"],
                    Delta_hit_500ms_ci_high=ci_lookup[("level", variant, rule, "Delta_hit_500ms")]["ci_high"],
                    gross_gt1_A=wm["gross_gt1_A"],
                    gross_gt1_B=wm["gross_gt1_B"],
                    Delta_gross_gt1=wm["Delta_gross_gt1"],
                    Delta_gross_gt1_ci_low=ci_lookup[("level", variant, rule, "Delta_gross_gt1")]["ci_low"],
                    Delta_gross_gt1_ci_high=ci_lookup[("level", variant, rule, "Delta_gross_gt1")]["ci_high"],
                    gross_gt2_A=wm["gross_gt2_A"],
                    gross_gt2_B=wm["gross_gt2_B"],
                    Delta_gross_gt2=wm["Delta_gross_gt2"],
                    Delta_gross_gt2_ci_low=ci_lookup[("level", variant, rule, "Delta_gross_gt2")]["ci_low"],
                    Delta_gross_gt2_ci_high=ci_lookup[("level", variant, rule, "Delta_gross_gt2")]["ci_high"],
                )
                panel_rows.append(row)

                for ps in wm["per_seed"]:
                    seed_rows.append(dict(
                        panel=panel,
                        variant=variant,
                        selection_rule=rule,
                        **ps,
                    ))

            for comp_name, r_hi, r_lo in (
                ("expanded_B_minus_restricted_A", "expanded_B", "restricted_A"),
                ("two_budget_minus_restricted_A", "two_budget_expanded_B", "restricted_A"),
                ("expanded_B_minus_two_budget", "expanded_B", "two_budget_expanded_B"),
            ):
                e_hi = err_map[(variant, r_hi)]
                e_lo = err_map[(variant, r_lo)]
                d_shift = e_hi["pooled_diff_s"] - e_lo["pooled_diff_s"]
                a_shift = e_hi["pooled_A_s"] - e_lo["pooled_A_s"]
                b_shift = e_hi["pooled_B_s"] - e_lo["pooled_B_s"]
                panel_rows.append(dict(
                    panel=panel,
                    row_type="shift",
                    variant=variant,
                    selection_rule=comp_name,
                    windows=len(df),
                    events=int(df["event_id"].nunique()),
                    stations=int(df["station_id"].nunique()),
                    MAE_A_s=float(w @ a_shift),
                    MAE_A_ci_low=ci_lookup[("shift", variant, comp_name, "MAE_A_s")]["ci_low"],
                    MAE_A_ci_high=ci_lookup[("shift", variant, comp_name, "MAE_A_s")]["ci_high"],
                    MAE_B_s=float(w @ b_shift),
                    MAE_B_ci_low=ci_lookup[("shift", variant, comp_name, "MAE_B_s")]["ci_low"],
                    MAE_B_ci_high=ci_lookup[("shift", variant, comp_name, "MAE_B_s")]["ci_high"],
                    Delta_MAE_s=float(w @ d_shift),
                    Delta_ci_low=ci_lookup[("shift", variant, comp_name, "Delta_MAE_s")]["ci_low"],
                    Delta_ci_high=ci_lookup[("shift", variant, comp_name, "Delta_MAE_s")]["ci_high"],
                    Delta_prop_lt_0=ci_lookup[("shift", variant, comp_name, "Delta_MAE_s")]["prop_lt_0"],
                    K_leading_s=float(w @ (d_shift * m_lead)),
                    K_leading_ci_low=ci_lookup[("shift", variant, comp_name, "K_leading_s")]["ci_low"],
                    K_leading_ci_high=ci_lookup[("shift", variant, comp_name, "K_leading_s")]["ci_high"],
                    K_interior_s=float(w @ (d_shift * m_int)),
                    K_interior_ci_low=ci_lookup[("shift", variant, comp_name, "K_interior_s")]["ci_low"],
                    K_interior_ci_high=ci_lookup[("shift", variant, comp_name, "K_interior_s")]["ci_high"],
                    K_trailing_s=float(w @ (d_shift * m_trail)),
                    K_trailing_ci_low=ci_lookup[("shift", variant, comp_name, "K_trailing_s")]["ci_low"],
                    K_trailing_ci_high=ci_lookup[("shift", variant, comp_name, "K_trailing_s")]["ci_high"],
                    K_edge_s=float(w @ (d_shift * m_edge)),
                    K_edge_ci_low=ci_lookup[("shift", variant, comp_name, "K_edge_s")]["ci_low"],
                    K_edge_ci_high=ci_lookup[("shift", variant, comp_name, "K_edge_s")]["ci_high"],
                ))

    # 4. Paired CRLBD_swap interaction I = Delta_E - Delta_R with H_L, H_I, H_T, H_edge
    df_r = panel_dfs["CRLBD_A"]
    df_e = panel_dfs["CRLBD_B"]
    for col in ("record_id", "event_id", "station_id", "reference_P_ns"):
        np.testing.assert_array_equal(df_r[col].to_numpy(), df_e[col].to_numpy())
    w_crlbd = panel_weights["CRLBD_A"]
    np.testing.assert_allclose(w_crlbd, panel_weights["CRLBD_B"], atol=1e-14, rtol=0)
    seg_e = panel_segs["CRLBD_B"]
    m_lead_e = (seg_e == 0).astype(np.float64)
    m_int_e = (seg_e == 1).astype(np.float64)
    m_trail_e = (seg_e == 2).astype(np.float64)
    m_edge_e = m_lead_e + m_trail_e

    mats_c, (ev_lu_c, st_lu_c) = domain_resamp["CRLBD"]
    ev_c = ev_lu_c.loc[df_r["event_id"]].to_numpy(dtype=np.int64)
    st_c = st_lu_c.loc[df_r["station_id"]].to_numpy(dtype=np.int64)

    swap_cols: list[tuple] = []
    swap_arrays: list[np.ndarray] = []
    for variant in VARIANTS:
        for rule in SELECTION_RULES:
            dr = crlbd_cache[("CRLBD_A", variant, rule)]["pooled_diff_s"]
            de = crlbd_cache[("CRLBD_B", variant, rule)]["pooled_diff_s"]
            inter = de - dr
            for nm, arr in (
                ("Delta_R", dr),
                ("Delta_E", de),
                ("I", inter),
                ("H_leading", inter * m_lead_e),
                ("H_interior", inter * m_int_e),
                ("H_trailing", inter * m_trail_e),
                ("H_edge", inter * m_edge_e),
                ("K_E_leading", de * m_lead_e),
                ("K_E_interior", de * m_int_e),
                ("K_E_trailing", de * m_trail_e),
                ("K_E_edge", de * m_edge_e),
            ):
                swap_cols.append(("level", variant, rule, nm))
                swap_arrays.append(arr)

        for comp_name, r_hi, r_lo in (
            ("expanded_B_minus_restricted_A", "expanded_B", "restricted_A"),
            ("two_budget_minus_restricted_A", "two_budget_expanded_B", "restricted_A"),
            ("expanded_B_minus_two_budget", "expanded_B", "two_budget_expanded_B"),
        ):
            dr_hi = crlbd_cache[("CRLBD_A", variant, r_hi)]["pooled_diff_s"]
            de_hi = crlbd_cache[("CRLBD_B", variant, r_hi)]["pooled_diff_s"]
            dr_lo = crlbd_cache[("CRLBD_A", variant, r_lo)]["pooled_diff_s"]
            de_lo = crlbd_cache[("CRLBD_B", variant, r_lo)]["pooled_diff_s"]
            i_shift = (de_hi - dr_hi) - (de_lo - dr_lo)
            for nm, arr in (
                ("Delta_R", dr_hi - dr_lo),
                ("Delta_E", de_hi - de_lo),
                ("I", i_shift),
                ("H_leading", i_shift * m_lead_e),
                ("H_interior", i_shift * m_int_e),
                ("H_trailing", i_shift * m_trail_e),
                ("H_edge", i_shift * m_edge_e),
            ):
                swap_cols.append(("shift", variant, comp_name, nm))
                swap_arrays.append(arr)

    boot_swap = core.crossed_event_station_bootstrap(ev_c, st_c, mats_c, w_crlbd, np.column_stack(swap_arrays), workers=args.workers)
    swap_rows = []
    interaction_max_err = 0.0
    for idx, (row_type, variant, rule_or_comp, metric) in enumerate(swap_cols):
        est = float(w_crlbd @ swap_arrays[idx])
        s = core.summarize_bootstrap_draws(boot_swap[:, idx])
        swap_rows.append(dict(
            panel="CRLBD_swap",
            row_type=row_type,
            variant=variant,
            selection_rule=rule_or_comp,
            metric=metric,
            estimate_s=est,
            ci_low_s=s["ci_low"],
            ci_high_s=s["ci_high"],
            boot_sd_s=s["boot_sd"],
            prop_lt_0=s["prop_lt_0"],
            prop_gt_0=s["prop_gt_0"],
            valid_draws=s["valid_draws"],
        ))

    # Check exact additive interaction closures for every (variant, rule)
    swap_df = pd.DataFrame(swap_rows)
    for variant in VARIANTS:
        for rule in SELECTION_RULES:
            sub = swap_df[(swap_df.row_type == "level") & (swap_df.variant == variant) & (swap_df.selection_rule == rule)].set_index("metric")["estimate_s"]
            err_i = abs((sub["Delta_E"] - sub["Delta_R"]) - sub["I"])
            err_h = abs((sub["H_leading"] + sub["H_interior"] + sub["H_trailing"]) - sub["I"])
            err_he = abs((sub["H_leading"] + sub["H_trailing"]) - sub["H_edge"])
            core.require(max(err_i, err_h, err_he) < 1e-12, f"Swap closure failed for {variant} {rule}")
            interaction_max_err = max(interaction_max_err, err_i, err_h, err_he)

            # Per-seed CRLBD_swap rows
            dr_seeds = crlbd_cache[("CRLBD_A", variant, rule)]["diff_ns"].astype(np.float64) / core.SECOND
            de_seeds = crlbd_cache[("CRLBD_B", variant, rule)]["diff_ns"].astype(np.float64) / core.SECOND
            for s_idx, seed in enumerate(SEEDS):
                dr_s = float(w_crlbd @ dr_seeds[:, s_idx])
                de_s = float(w_crlbd @ de_seeds[:, s_idx])
                seed_rows.append(dict(
                    panel="CRLBD_swap",
                    variant=variant,
                    selection_rule=rule,
                    seed=seed,
                    MAE_A_s=dr_s,
                    MAE_B_s=de_s,
                    Delta_MAE_s=de_s - dr_s,
                ))

    panel_df = pd.DataFrame(panel_rows)
    seed_df = pd.DataFrame(seed_rows)
    panel_df.to_csv(tables_dir / "TCN_40ep_panel_contrasts.csv", index=False)
    swap_df.to_csv(tables_dir / "TCN_40ep_crossed_crlbd.csv", index=False)
    seed_df.to_csv(tables_dir / "TCN_40ep_per_seed_contrasts.csv", index=False)

    # 5. Direct compact comparison table: restricted_A vs two_budget_expanded_B vs full_40ep_expanded_B
    comp_rows = []
    for variant in VARIANTS:
        for panel in PANELS:
            for rule in SELECTION_RULES:
                r = panel_df[(panel_df.panel == panel) & (panel_df.row_type == "level") & (panel_df.variant == variant) & (panel_df.selection_rule == rule)].iloc[0]
                comp_rows.append(dict(
                    variant=variant, panel=panel, selection_rule=rule,
                    MAE_A_s=r["MAE_A_s"], MAE_B_s=r["MAE_B_s"],
                    Delta_s=r["Delta_MAE_s"], ci_low_s=r["Delta_ci_low"], ci_high_s=r["Delta_ci_high"],
                    K_edge_s=r["K_edge_s"], K_interior_s=r["K_interior_s"],
                ))
        for rule in SELECTION_RULES:
            sub = swap_df[(swap_df.row_type == "level") & (swap_df.variant == variant) & (swap_df.selection_rule == rule)].set_index("metric")
            comp_rows.append(dict(
                variant=variant, panel="CRLBD_swap_I", selection_rule=rule,
                MAE_A_s=sub.loc["Delta_R", "estimate_s"],
                MAE_B_s=sub.loc["Delta_E", "estimate_s"],
                Delta_s=sub.loc["I", "estimate_s"],
                ci_low_s=sub.loc["I", "ci_low_s"],
                ci_high_s=sub.loc["I", "ci_high_s"],
                K_edge_s=sub.loc["H_edge", "estimate_s"],
                K_interior_s=sub.loc["H_interior", "estimate_s"],
            ))
    pd.DataFrame(comp_rows).to_csv(tables_dir / "TCN_40ep_legacy_two_budget_comparison.csv", index=False)

    # 6. Verification receipt (including archived CZ parity)
    parity = verify_cz_parity(out_root)
    verification = dict(
        status="PASS",
        elapsed_s=time.time() - t0,
        runs_count=len(sel_df),
        checkpoints_count=len(curve_df),
        epochs_changed_full40=int(sel_df["epoch_changed"].sum()),
        epochs_changed_two_budget=int(sel_df["two_budget_changed_vs_restricted"].sum()),
        full40_differs_from_two_budget_count=int(sel_df["full40_differs_from_two_budget"].sum()),
        all_replays_exact=bool(sel_df["replay_exact"].all()),
        audit_accessed_total=int(curve_df["audit_accessed"].sum()),
        max_additive_K_closure_err=decomposition_max_err,
        max_additive_H_closure_err=interaction_max_err,
        cz_archived_parity=parity,
    )
    save_json(tables_dir / "TCN_40ep_verification.json", verification)
    print(json.dumps(verification, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
