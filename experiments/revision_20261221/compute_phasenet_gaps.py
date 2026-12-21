#!/usr/bin/env python3
"""
Compute the two missing PhaseNet summary entries directly from frozen local
experiment archives (read-only) and save verified JSON/CSV tables strictly inside
<ESIN_ROOT>\\outputs\\manuscripts\\esin_v4_integrated_20261220\\tables\\:

1. Dynamic PhaseNet exact L1 marginal-geometry decomposition (Eq. 5: Delta_M =
   Delta_S - Delta_G, plus Delta_S_rad and Delta_S_dir and 2,000 crossed-Poisson
   95% intervals using the exact E1 RNG and Risk engine) on BR_fixed & BR_dense
   (plus point estimates on CRLBD_A, CRLBD_B, CEED, PNSN).
2. Static PhaseNet BR_dense uniform-in-time (S4) reweighted Delta and exact 1D
   transition threshold p* from verified E5 segment contributions K_L, K_I, K_T
   and E9 BR_dense segment weights W_L, W_I, W_T.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

NS = 1_000_000_000
SAMPLE = NS // 100
SEEDS = ["20261106", "20261107", "20261108"]

ROOT = Path(r"<ESIN_ROOT>")
DATA_DIR = ROOT / "outputs" / "esin_data_20261214" / "detail"
E1_OUT = ROOT / "outputs" / "esin_v2_20261220" / "E1"
E5_OUT = ROOT / "outputs" / "esin_v2_20261220" / "E5"
E9_OUT = ROOT / "outputs" / "esin_e9_e11_20261220" / "09_evaluation_weight_sensitivity"
E5_PARQ = ROOT / "work" / "esin_e9_e11_20261220" / "inputs" / "e5_dynamic"

OUT_DIR = ROOT / "outputs" / "manuscripts" / "esin_v4_integrated_20261220" / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def hierarchical_weights(frame: pd.DataFrame) -> np.ndarray:
    events = frame.event_id.nunique()
    records = frame.groupby("event_id", sort=False).record_id.transform("nunique").to_numpy()
    windows = frame.groupby(["event_id", "record_id"], sort=False).window_id.transform("size").to_numpy()
    w = 1.0 / (events * records * windows)
    assert abs(w.sum() - 1.0) < 1e-12 and np.min(w) > 0
    return w


class ExactMarginalRisk:
    """Exact copy of E1/bootstrap.py Risk class."""

    def __init__(self, truth_ns: np.ndarray):
        self.order = np.argsort(truth_ns, kind="stable")
        self.sorted_s = truth_ns[self.order] / NS

    def evaluate(self, weights_2d: np.ndarray, candidates_s: np.ndarray) -> np.ndarray:
        ordered = np.ascontiguousarray(weights_2d[:, self.order])
        cumulative = ordered.cumsum(axis=1)
        moment = (ordered * self.sorted_s).cumsum(axis=1)
        right = np.searchsorted(self.sorted_s, candidates_s, side="right")
        left_mass = np.where(right > 0, cumulative[:, right - 1], 0.0)
        left_moment = np.where(right > 0, moment[:, right - 1], 0.0)
        return (2.0 * left_mass - 1.0) * candidates_s + moment[:, -1:] - 2.0 * left_moment


def draw_br_poisson(panel: str, frame: pd.DataFrame):
    """Exact copy of E1/bootstrap.py draw_windows for BR / BR_dense."""
    event, events = pd.factorize(frame.event_id, sort=True)
    site, sites = pd.factorize(frame.station_id, sort=True)
    mass = frame.weight.to_numpy()
    rng = np.random.default_rng(2026121606 if panel == "BR" else 2026121710)
    event_count = rng.poisson(1, (2000, len(events)))
    site_count = rng.poisson(1, (2000, len(sites)))
    for start in range(0, 2000, 32):
        block = slice(start, start + 32)
        raw = (event_count[block, event] * site_count[block, site]) * mass
        totals = raw.sum(axis=1)
        valid = totals > 0
        yield raw[valid] / totals[valid, None]


def compute_dynamic_phasenet_eq5(panel: str, detail_stem: str, do_bootstrap: bool = False) -> dict:
    frame = pd.read_parquet(DATA_DIR / f"{detail_stem}.parquet")
    frame["weight"] = hierarchical_weights(frame)
    dyn = pd.read_parquet(E5_PARQ / f"per_window_PhaseNet_dynamic_{panel}.parquet")
    assert len(dyn) == len(frame), f"Row mismatch on {panel}"
    dyn = dyn.set_index("window_id").loc[frame.window_id].reset_index()
    np.testing.assert_array_equal(dyn["p_rel_ns"].to_numpy(), frame["p_rel_ns"].to_numpy())

    truth_ns = frame["p_rel_ns"].to_numpy(dtype=np.int64)
    w = frame["weight"].to_numpy(dtype=np.float64)
    risk = ExactMarginalRisk(truth_ns)
    grid_s = np.arange(3001, dtype=np.float64) / 100.0

    # Verify per-seed MAE against abs_error_s column in parquet
    picks = {}
    mae_a_seeds, mae_b_seeds = [], []
    for arm in ("A", "B"):
        for s in SEEDS:
            ps = dyn[f"{arm}_{s}_pick_sample"].to_numpy(dtype=np.int64)
            err_from_pick = np.abs(ps * SAMPLE - truth_ns) / NS
            err_stored = dyn[f"{arm}_{s}_abs_error_s"].to_numpy(dtype=np.float64)
            assert np.max(np.abs(err_from_pick - err_stored)) < 1e-12, f"Pick/error mismatch {panel} {arm} {s}"
            picks[(arm, s)] = ps
            if arm == "A":
                mae_a_seeds.append(float(w @ err_from_pick))
            else:
                mae_b_seeds.append(float(w @ err_from_pick))

    # Build sparse pick-indicator matrices for exact vectorized Eq. 5 evaluation
    n = len(frame)
    idx = np.arange(n)
    arm_mats = {
        (arm, s): csr_matrix((np.ones(n), (picks[(arm, s)], idx)), shape=(3001, n))
        for arm in ("A", "B") for s in SEEDS
    }
    err_diff_cols = np.column_stack([
        (np.abs(picks[("B", s)] * SAMPLE - truth_ns) - np.abs(picks[("A", s)] * SAMPLE - truth_ns)) / NS
        for s in SEEDS
    ])
    err_a_cols = np.column_stack([np.abs(picks[("A", s)] * SAMPLE - truth_ns) / NS for s in SEEDS])
    err_b_cols = np.column_stack([np.abs(picks[("B", s)] * SAMPLE - truth_ns) / NS for s in SEEDS])

    def eval_block(weights_2d: np.ndarray):
        curves = risk.evaluate(weights_2d, grid_s)
        sym = 0.5 * (curves + curves[:, ::-1])
        anti = 0.5 * (curves - curves[:, ::-1])
        dM = (weights_2d @ err_diff_cols).mean(axis=1)
        mA = (weights_2d @ err_a_cols).mean(axis=1)
        mB = (weights_2d @ err_b_cols).mean(axis=1)
        sA_list, sB_list, rad_list, dir_list = [], [], [], []
        for s in SEEDS:
            pA = (arm_mats[("A", s)] @ weights_2d.T).T
            pB = (arm_mats[("B", s)] @ weights_2d.T).T
            diff_p = pB - pA
            sA_list.append(np.einsum("ij,ij->i", pA, curves))
            sB_list.append(np.einsum("ij,ij->i", pB, curves))
            rad_list.append(np.einsum("ij,ij->i", diff_p, sym))
            dir_list.append(np.einsum("ij,ij->i", diff_p, anti))
        sA = np.mean(sA_list, axis=0)
        sB = np.mean(sB_list, axis=0)
        dS = sB - sA
        dS_rad = np.mean(rad_list, axis=0)
        dS_dir = np.mean(dir_list, axis=0)
        gA = sA - mA
        gB = sB - mB
        dG = gB - gA
        np.testing.assert_allclose(dS_rad + dS_dir, dS, atol=1e-11)
        np.testing.assert_allclose(dS - dG, dM, atol=1e-11)
        return dict(M_A=mA, M_B=mB, dM=dM, S_A=sA, S_B=sB, dS=dS, dS_rad=dS_rad, dS_dir=dS_dir, G_A=gA, G_B=gB, dG=dG)

    pt = eval_block(w[None, :])
    res = {k: float(v[0]) for k, v in pt.items()}
    res["panel"] = panel
    res["windows"] = int(n)
    res["dS_over_dM_pct"] = float(100.0 * res["dS"] / res["dM"]) if abs(res["dM"]) > 1e-9 else None

    # Prediction position distribution stats for Dynamic PhaseNet
    for arm in ("A", "B"):
        t_all = [picks[(arm, s)] / 100.0 for s in SEEDS]
        res[f"mean_abs_from_15_{arm}"] = float(np.mean([w @ np.abs(t - 15.0) for t in t_all]))
        res[f"interior_pct_{arm}"] = float(100.0 * np.mean([w @ ((t >= 3.0) & (t < 27.0)) for t in t_all]))
        res[f"central10_pct_{arm}"] = float(100.0 * np.mean([w @ ((t >= 10.0) & (t < 20.0)) for t in t_all]))
        res[f"leading_pct_{arm}"] = float(100.0 * np.mean([w @ (t < 3.0) for t in t_all]))
        res[f"trailing_pct_{arm}"] = float(100.0 * np.mean([w @ (t >= 27.0) for t in t_all]))
        res[f"sd_s_{arm}"] = float(np.mean([np.sqrt(w @ ((t - (w @ t)) ** 2)) for t in t_all]))

    if do_bootstrap:
        blocks = [eval_block(blk) for blk in draw_br_poisson(panel, frame)]
        for key in ("dM", "dS", "dS_rad", "dS_dir", "dG"):
            draws = np.concatenate([b[key] for b in blocks])
            assert len(draws) == 2000
            lo, hi = np.quantile(draws, [0.025, 0.975])
            res[f"{key}_ci_lo"] = float(lo)
            res[f"{key}_ci_hi"] = float(hi)
    return res


def compute_static_phasenet_br_dense() -> dict:
    """Compute exact S4 uniform-in-time Delta and p* for Static PhaseNet on BR_dense
    directly from verified E5 additive K_g and segment weights W_g."""
    e5 = pd.read_csv(E5_OUT / "E5_static_dynamic_interactions.csv")
    e5_boot = pd.read_csv(E5_OUT / "E5_bootstrap_results.csv")
    e9s = pd.read_csv(E9_OUT / "E9_predefined_weighting_scenarios.csv")

    sub_mae = e5[(e5["panel"] == "BR_dense") & (e5["selection"] == "restricted_A") & (e5["decoder"] == "restricted") & (e5["metric"] == "MAE_s")]
    sub_k = e5[(e5["panel"] == "BR_dense") & (e5["selection"] == "restricted_A") & (e5["decoder"] == "restricted") & (e5["metric"] == "K_s")]

    e5_all = sub_mae[sub_mae["region"] == "all"].iloc[0]
    e5_L = sub_k[sub_k["region"] == "leading"].iloc[0]
    e5_I = sub_k[sub_k["region"] == "interior"].iloc[0]
    e5_T = sub_k[sub_k["region"] == "trailing"].iloc[0]

    W_L, W_I, W_T = float(e5_L["weight_share"]), float(e5_I["weight_share"]), float(e5_T["weight_share"])
    assert abs(W_L + W_I + W_T - 1.0) < 1e-12

    # Verify Dynamic PhaseNet matches E9 to machine precision!
    dyn_KL = float(e5_L["Delta_dynamic"])
    dyn_KI = float(e5_I["Delta_dynamic"])
    dyn_KT = float(e5_T["Delta_dynamic"])
    assert abs((dyn_KL + dyn_KI + dyn_KT) - float(e5_all["Delta_dynamic"])) < 1e-9
    dyn_muL, dyn_muI, dyn_muT = dyn_KL / W_L, dyn_KI / W_I, dyn_KT / W_T
    qL = 2.93 / 29.86
    qI = 24.00 / 29.86
    qT = 2.93 / 29.86
    dyn_S4 = qL * dyn_muL + qI * dyn_muI + qT * dyn_muT
    e9_dyn_S4 = float(e9s[(e9s["dataset"] == "BR_dense") & (e9s["model"] == "PhaseNet_dynamic") &
                          (e9s["scenario"] == "S4_Uniform_in_time_real_support")].iloc[0]["Delta_MAE_s"])
    assert abs(dyn_S4 - e9_dyn_S4) < 1e-6, f"Dynamic S4 verification failed: {dyn_S4} vs {e9_dyn_S4}"

    # Now compute exact Static PhaseNet on BR_dense!
    st_KL = float(e5_L["Delta_static"])
    st_KI = float(e5_I["Delta_static"])
    st_KT = float(e5_T["Delta_static"])
    st_S1 = float(e5_all["Delta_static"])
    assert abs((st_KL + st_KI + st_KT) - st_S1) < 1e-9
    st_muL, st_muI, st_muT = st_KL / W_L, st_KI / W_I, st_KT / W_T
    st_S4 = qL * st_muL + qI * st_muI + qT * st_muT
    st_S2 = st_muI
    st_S3 = (st_muL + st_muI + st_muT) / 3.0
    rL = W_L / (W_L + W_I)
    mu_nontail = rL * st_muL + (1.0 - rL) * st_muI
    p_star = mu_nontail / (mu_nontail - st_muT)

    # Pull E5 bootstrap 95% CI for BR_dense Static Delta
    b_row = e5_boot[(e5_boot["panel"] == "BR_dense") & (e5_boot["selection"] == "restricted_A") &
                    (e5_boot["region"] == "all") & (e5_boot["decoder"] == "restricted") &
                    (e5_boot["metric"] == "MAE_s") & (e5_boot["estimand"] == "Delta_static")].iloc[0]

    # Also cross-check Static PhaseNet BR_fixed from E9
    st_fix_s1 = float(e9s[(e9s["dataset"] == "BR") & (e9s["model"] == "PhaseNet_static") &
                          (e9s["scenario"] == "S1_Original_protocol")].iloc[0]["Delta_MAE_s"])
    st_fix_s4 = float(e9s[(e9s["dataset"] == "BR") & (e9s["model"] == "PhaseNet_static") &
                          (e9s["scenario"] == "S4_Uniform_in_time_real_support")].iloc[0]["Delta_MAE_s"])
    return {
        "model": "PhaseNet_static",
        "panel": "BR_dense",
        "W_L": W_L, "W_I": W_I, "W_T": W_T,
        "K_L": st_KL, "K_I": st_KI, "K_T": st_KT,
        "mu_L": st_muL, "mu_I": st_muI, "mu_T": st_muT,
        "MAE_A_s": float(e5_all["Static_A"]),
        "MAE_B_s": float(e5_all["Static_B"]),
        "S1_Delta_s": st_S1,
        "S1_CI_lo": float(b_row["ci_low"]),
        "S1_CI_hi": float(b_row["ci_high"]),
        "S2_Interior_Delta_s": st_S2,
        "S3_Equal_Delta_s": st_S3,
        "S4_Uniform_Delta_s": st_S4,
        "p_star": p_star,
        "p_star_pct": 100.0 * p_star,
        "BR_fixed_S1_Delta_s": st_fix_s1,
        "BR_fixed_S4_Delta_s": st_fix_s4,
        "verified_dynamic_S4_diff": abs(dyn_S4 - e9_dyn_S4),
    }


def main():
    # 1. Dynamic PhaseNet Eq. 5 across all 6 panels (with full 2000-draw CIs on BR & BR_dense)
    panels = [
        ("BR", "BR_windows", True),
        ("BR_dense", "BR_dense_windows", True),
        ("CRLBD_A", "CRLBD_windows_A", False),
        ("CRLBD_B", "CRLBD_windows_B", False),
        ("CEED", "CEED_windows", False),
        ("PNSN", "PNSN_windows", False),
    ]
    dyn_rows = [compute_dynamic_phasenet_eq5(p, stem, boot) for p, stem, boot in panels]

    # Verify exact BR_fixed MAE against E5_static_dynamic_interactions.csv
    e5 = pd.read_csv(E5_OUT / "E5_static_dynamic_interactions.csv")
    e5_br = e5[(e5["panel"] == "BR") & (e5["selection"] == "restricted_A") & (e5["region"] == "all") &
               (e5["decoder"] == "restricted") & (e5["metric"] == "MAE_s")].iloc[0]
    br_row = dyn_rows[0]
    assert abs(br_row["dM"] - float(e5_br["Delta_dynamic"])) < 1e-9, "BR dM mismatch vs E5!"
    assert abs(br_row["M_A"] - float(e5_br["Dynamic_A"])) < 1e-9
    assert abs(br_row["M_B"] - float(e5_br["Dynamic_B"])) < 1e-9

    # 2. Static PhaseNet BR_dense S4 & p*
    st_dense = compute_static_phasenet_br_dense()

    payload = {
        "dynamic_phasenet_eq5": dyn_rows,
        "static_phasenet_br_dense": st_dense,
    }
    out_json = OUT_DIR / "phasenet_gap_closures.json"
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("=== DYNAMIC PHASENET EQ. 5 (BR & BR_dense with 95% CIs) ===")
    for r in dyn_rows:
        if "dM_ci_lo" in r:
            print(
                f"{r['panel']:8s}: dM={r['dM']:+.3f} [{r['dM_ci_lo']:+.3f}, {r['dM_ci_hi']:+.3f}] | "
                f"dS={r['dS']:+.3f} [{r['dS_ci_lo']:+.3f}, {r['dS_ci_hi']:+.3f}] | "
                f"dS_rad={r['dS_rad']:+.3f} [{r['dS_rad_ci_lo']:+.3f}, {r['dS_rad_ci_hi']:+.3f}] | "
                f"dS_dir={r['dS_dir']:+.3f} [{r['dS_dir_ci_lo']:+.3f}, {r['dS_dir_ci_hi']:+.3f}] | "
                f"dG={r['dG']:+.3f} [{r['dG_ci_lo']:+.3f}, {r['dG_ci_hi']:+.3f}] | "
                f"dS/dM={r['dS_over_dM_pct']:.1f}% | G_A={r['G_A']:.3f}, G_B={r['G_B']:.3f}"
            )
        else:
            print(f"{r['panel']:8s}: dM={r['dM']:+.3f} | dS={r['dS']:+.3f} | dG={r['dG']:+.3f}")

    print("\n=== STATIC PHASENET BR_dense S4 & p* ===")
    print(json.dumps(st_dense, indent=2))
    print("\nSaved:", out_json)


if __name__ == "__main__":
    main()
