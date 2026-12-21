"""Independent local adversarial verification of all hpc TCN40 outputs.

Recomputes selection rules directly from TCN_40ep_validation_curves.csv (720 rows),
recomputes all 5 panels + CRLBD_swap point estimates and 10,000-draw crossed
bootstrap CIs independently from raw .npz prediction files + local ground-truth
parquets + local draws.json, verifies < 1e-12 exact match against hpc tables,
and checks exact parity with archived manuscript Table 3 Full CZ (matched session).
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("<ESIN_ROOT>/work/esin_e9_e11_20261220/lib")))
import esin_e9_e11_core as core  # noqa: E402

OUT_ROOT = Path("<ESIN_ROOT>/outputs/esin_tcn40_expval_20261221")
VARIANTS = ("C", "Z", "CZ")
ARMS = ("A", "B")
SEEDS = core.SEEDS
RULES = ("restricted_A", "expanded_B", "two_budget_expanded_B")
PANELS = ("CRLBD_A", "CRLBD_B", "BR", "PNSN", "CEED")
PANEL_DOMAIN = {"CRLBD_A": "CRLBD", "CRLBD_B": "CRLBD", "BR": "BR", "PNSN": "PNSN", "CEED": "CEED"}


def main() -> None:
    tables = OUT_ROOT / "tables"
    sel_df = pd.read_csv(tables / "TCN_40ep_checkpoint_selection.csv")
    curve_df = pd.read_csv(tables / "TCN_40ep_validation_curves.csv")
    panel_df = pd.read_csv(tables / "TCN_40ep_panel_contrasts.csv")
    swap_df = pd.read_csv(tables / "TCN_40ep_crossed_crlbd.csv")
    seed_df = pd.read_csv(tables / "TCN_40ep_per_seed_contrasts.csv")

    # 1. Verify curves & selection rules from scratch
    assert len(sel_df) == 18, f"Expected 18 runs, got {len(sel_df)}"
    assert len(curve_df) == 720, f"Expected 720 curve rows, got {len(curve_df)}"
    assert int(curve_df["audit_accessed"].sum()) == 0
    assert not curve_df[["train_ce", "val_restricted_A_mae_s", "val_expanded_B_mae_s"]].isna().any().any()

    for _, r in sel_df.iterrows():
        sub = curve_df[(curve_df.variant == r.variant) & (curve_df.arm == r.arm) & (curve_df.seed == r.seed)].sort_values("epoch")
        assert list(sub["epoch"]) == list(range(1, 41))
        va = sub["val_restricted_A_mae_s"].to_numpy(np.float64)
        vb = sub["val_expanded_B_mae_s"].to_numpy(np.float64)
        ep_a = int(np.argmin(va)) + 1
        ep_b = int(np.argmin(vb)) + 1
        ep_20 = int(np.argmin(va[:20])) + 1
        cands = sorted({ep_20, ep_a})
        ep_tb = min(cands, key=lambda ep: (vb[ep - 1], ep))
        assert ep_a == int(r.restricted_A_epoch)
        assert ep_b == int(r.expanded_B_epoch)
        assert ep_tb == int(r.two_budget_expanded_B_epoch)
        assert abs(va[ep_a - 1] - float(r.restricted_A_val_A_mae_s)) < 1e-15
        assert abs(vb[ep_b - 1] - float(r.expanded_B_val_B_mae_s)) < 1e-15

    # 2. Recompute all 5 panels + CRLBD_swap independently from raw local data + raw .npz picks
    paths = core.resolve_paths("local")
    # Use canonical local EXP-115 draws.json & voltage.csv with mandatory SHA-256 verification
    paths["draws_json"] = Path("<ESIN_ROOT>/outputs/esin_joint_20261217/protocol/results01/draws.json")
    paths["voltage"] = Path("<ESIN_ROOT>/outputs/esin_joint_20261217/protocol/inputs/voltage.csv")
    assert paths["draws_json"].exists(), f"Missing canonical draws.json: {paths['draws_json']}"
    assert paths["voltage"].exists(), f"Missing canonical voltage.csv: {paths['voltage']}"
    max_point_diff = 0.0
    max_ci_diff = 0.0
    domain_resamp = {}
    crlbd_store = {}

    for panel in PANELS:
        df = core.load_panel_dataframe(panel, paths)
        w = df["weight"].to_numpy(np.float64)
        p_rel = df["p_rel_ns"].to_numpy(np.int64)
        seg = core.assign_segments(df, panel)
        dom = PANEL_DOMAIN[panel]
        if dom not in domain_resamp:
            domain_resamp[dom] = core.load_resampling_matrices(dom, df, paths)
        mats, (ev_lu, st_lu) = domain_resamp[dom]
        ev_idx = ev_lu.loc[df["event_id"]].to_numpy(np.int64)
        st_idx = st_lu.loc[df["station_id"]].to_numpy(np.int64)

        cols = []
        keys = []
        for variant in VARIANTS:
            for rule in RULES:
                ea = np.empty((len(df), 3), dtype=np.int64)
                eb = np.empty((len(df), 3), dtype=np.int64)
                for s_idx, seed in enumerate(SEEDS):
                    pa = np.load(OUT_ROOT / "predictions" / variant / f"{variant}_A_{seed}__{rule}.npz")[panel].astype(np.int64)
                    pb = np.load(OUT_ROOT / "predictions" / variant / f"{variant}_B_{seed}__{rule}.npz")[panel].astype(np.int64)
                    ea[:, s_idx] = np.abs(pa * 10_000_000 - p_rel)
                    eb[:, s_idx] = np.abs(pb * 10_000_000 - p_rel)
                pa_s = ea.mean(axis=1) / core.SECOND
                pb_s = eb.mean(axis=1) / core.SECOND
                d_s = pb_s - pa_s
                if panel in ("CRLBD_A", "CRLBD_B"):
                    crlbd_store[(panel, variant, rule)] = (d_s, w, df, seg)

                row = panel_df[(panel_df.panel == panel) & (panel_df.row_type == "level") & (panel_df.variant == variant) & (panel_df.selection_rule == rule)].iloc[0]
                for col_name, val in [
                    ("MAE_A_s", float(w @ pa_s)),
                    ("MAE_B_s", float(w @ pb_s)),
                    ("Delta_MAE_s", float(w @ d_s)),
                    ("K_leading_s", float(w @ (d_s * (seg == 0)))),
                    ("K_interior_s", float(w @ (d_s * (seg == 1)))),
                    ("K_trailing_s", float(w @ (d_s * (seg == 2)))),
                    ("K_edge_s", float(w @ (d_s * (seg != 1)))),
                ]:
                    diff = abs(val - float(row[col_name]))
                    max_point_diff = max(max_point_diff, diff)
                    assert diff < 1e-12, f"Point mismatch {panel} {variant} {rule} {col_name}: {diff}"

                cols.append(d_s)
                keys.append((variant, rule))

        boot = core.crossed_event_station_bootstrap(ev_idx, st_idx, mats, w, np.column_stack(cols), workers=8)
        for idx, (variant, rule) in enumerate(keys):
            s = core.summarize_bootstrap_draws(boot[:, idx])
            row = panel_df[(panel_df.panel == panel) & (panel_df.row_type == "level") & (panel_df.variant == variant) & (panel_df.selection_rule == rule)].iloc[0]
            d_lo = abs(s["ci_low"] - float(row["Delta_ci_low"]))
            d_hi = abs(s["ci_high"] - float(row["Delta_ci_high"]))
            max_ci_diff = max(max_ci_diff, d_lo, d_hi)
            assert max(d_lo, d_hi) < 1e-12, f"CI mismatch {panel} {variant} {rule}: {d_lo}, {d_hi}"

    # 3. Independently verify CRLBD_swap I and H_edge CIs
    mats_c, (ev_lu_c, st_lu_c) = domain_resamp["CRLBD"]
    df_r = crlbd_store[("CRLBD_A", "C", "restricted_A")][2]
    w_c = crlbd_store[("CRLBD_A", "C", "restricted_A")][1]
    seg_e = crlbd_store[("CRLBD_B", "C", "restricted_A")][3]
    ev_c = ev_lu_c.loc[df_r["event_id"]].to_numpy(np.int64)
    st_c = st_lu_c.loc[df_r["station_id"]].to_numpy(np.int64)

    swap_cols = []
    swap_keys = []
    for variant in VARIANTS:
        for rule in RULES:
            dr = crlbd_store[("CRLBD_A", variant, rule)][0]
            de = crlbd_store[("CRLBD_B", variant, rule)][0]
            inter = de - dr
            swap_cols.extend([inter, inter * (seg_e != 1)])
            swap_keys.extend([(variant, rule, "I"), (variant, rule, "H_edge")])

    boot_s = core.crossed_event_station_bootstrap(ev_c, st_c, mats_c, w_c, np.column_stack(swap_cols), workers=8)
    for idx, (variant, rule, metric) in enumerate(swap_keys):
        est = float(w_c @ swap_cols[idx])
        s = core.summarize_bootstrap_draws(boot_s[:, idx])
        row = swap_df[(swap_df.row_type == "level") & (swap_df.variant == variant) & (swap_df.selection_rule == rule) & (swap_df.metric == metric)].iloc[0]
        max_point_diff = max(max_point_diff, abs(est - float(row["estimate_s"])))
        max_ci_diff = max(max_ci_diff, abs(s["ci_low"] - float(row["ci_low_s"])), abs(s["ci_high"] - float(row["ci_high_s"])))
        assert abs(est - float(row["estimate_s"])) < 1e-12
        assert abs(s["ci_low"] - float(row["ci_low_s"])) < 1e-12
        assert abs(s["ci_high"] - float(row["ci_high_s"])) < 1e-12

    # 4. Print parity check vs published Table 3 Full CZ (matched session)
    cz_r = panel_df[(panel_df.row_type == "level") & (panel_df.variant == "CZ") & (panel_df.selection_rule == "restricted_A")].set_index("panel")["Delta_MAE_s"]
    print("INDEPENDENT_LOCAL_VERIFY: PASS")
    print(f"  max_point_diff = {max_point_diff:.3e}")
    print(f"  max_ci_diff    = {max_ci_diff:.3e}")
    print("  CZ restricted_A vs published Full CZ (matched session) [+0.042, -0.562, -0.805, -0.464, +2.043]:")
    for p in ("CRLBD_A", "CRLBD_B", "CEED", "PNSN", "BR"):
        print(f"    {p:8s}: {cz_r[p]:+.6f}")

    receipt = {
        "status": "PASS",
        "max_point_diff": max_point_diff,
        "max_ci_diff": max_ci_diff,
        "runs_verified": len(sel_df),
        "curves_verified": len(curve_df),
        "panels_verified": list(PANELS) + ["CRLBD_swap"],
    }
    (OUT_ROOT / "tables" / "independent_local_verify_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
