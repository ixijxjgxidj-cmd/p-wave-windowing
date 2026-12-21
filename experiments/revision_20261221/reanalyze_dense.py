"""Local-only reanalysis of archived static scratch PhaseNet, with E9/E11 rules.

Run: python -X utf8 <ESIN_ROOT>/work/esin_effects_20261221/dense/reanalyze_dense.py
No training, inference, remote access, or writes outside this assignment directory.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.dont_write_bytecode = True
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PROJECT = Path("<ESIN_ROOT>")
SHARED = PROJECT / "work/esin_effects_20261221/e5"
OLD = PROJECT / "outputs/esin_e9_e11_20261220"
E5 = PROJECT / "outputs/esin_v2_20261220/E5"
WORK = PROJECT / "work/esin_e9_e11_20261220"
MANUSCRIPT = PROJECT / "outputs/manuscripts/esin_v4_integrated_20261220"
SEEDS = (20261106, 20261107, 20261108)
S = 1_000_000_000
CHECKS: list[dict] = []
PINS: dict[str, dict] = {}
WORKERS = 4


def pin(path: Path, expected: dict | None = None) -> dict:
    raw = path.read_bytes()
    info = {"path": path.as_posix(), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    if expected:
        assert info["sha256"] == expected["sha256"], str(path)
        assert info["bytes"] == expected.get("bytes", expected.get("size_bytes")), str(path)
    PINS[path.as_posix()] = info
    return info


def check(name: str, value, tolerance: float | None = None) -> None:
    passed = bool(value) if tolerance is None else bool(value <= tolerance)
    CHECKS.append({"check": name, "passed": passed, "value": value, "tolerance": tolerance})
    assert passed, (name, value, tolerance)


def load_module(name: str, path: Path):
    pin(path)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sys.path.insert(0, str(WORK / "lib"))
import esin_e9_e11_core as core

e9 = load_module("original_e9", WORK / "e9/run_e9.py")
e11 = load_module("original_e11", WORK / "e11/run_e11.py")
pin(WORK / "lib/esin_e9_e11_core.py")
original_bootstrap = e11.bootstrap_delta_and_pstar


def grouped_draw_totals(events, stations, matrices, coeffs):
    """Exact sufficient sums by event/station; same fixed base weights in every draw.

    Grouping changes floating summation order only. The original E11 implementation
    and existing real E11 rows are checked below with their original 1e-11 tolerance.
    """
    pairs, inverse = np.unique(np.column_stack((events, stations)), axis=0, return_inverse=True)
    grouped = np.zeros((len(pairs), coeffs.shape[1]), dtype=np.float64)
    np.add.at(grouped, inverse, coeffs)
    ev, st = matrices

    def block(start):
        stop = min(start + 250, core.DRAWS)
        frequency = ev[start:stop, pairs[:, 0]].astype(np.float64) * st[start:stop, pairs[:, 1]]
        return frequency @ grouped

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        chunks = list(pool.map(block, range(0, core.DRAWS, 250)))
    return np.concatenate(chunks)


def compact_bootstrap(events, stations, matrices, weights, seg_labels, model_diffs,
                      workers=4, block_size=64):
    masks = [(seg_labels == k).astype(np.float64) for k in range(3)]
    columns = [weights] + [weights * m for m in masks]
    for difference in model_diffs.values():
        columns.extend(weights * m * difference for m in masks)
    totals = grouped_draw_totals(events, stations, matrices, np.column_stack(columns))
    wt, wl, wi, wtr = totals[:, :4].T
    all_supported = (wl > 0) & (wi > 0) & (wtr > 0)
    result = {}
    for j, name in enumerate(model_diffs):
        kl, ki, kt = totals[:, 4 + 3 * j:7 + 3 * j].T
        delta = np.divide(kl + ki + kt, wt, out=np.full(core.DRAWS, np.nan), where=wt > 0)
        nt = np.divide(kl + ki, wl + wi, out=np.full(core.DRAWS, np.nan), where=all_supported)
        tail = np.divide(kt, wtr, out=np.full(core.DRAWS, np.nan), where=all_supported)
        denom = nt - tail
        valid = all_supported & (np.abs(denom) > 1e-12) & (nt * tail <= 1e-12)
        raw = np.divide(nt, denom, out=np.full(core.DRAWS, np.nan), where=valid)
        in_range = valid & (raw >= -1e-12) & (raw <= 1 + 1e-12)
        pstar = np.where(in_range, np.clip(raw, 0, 1), np.nan)
        result[name] = {"delta": core.summarize_bootstrap_draws(delta),
                        "p_star": core.summarize_bootstrap_draws(pstar)}
    return result


def model_errors(a, b, name="PhaseNet_static"):
    return {name: {"model": name, "tier": "priority", "variant": name, "budget": 40,
                   "err_A_ns": a, "err_B_ns": b, "diff_ns": b - a,
                   "pooled_A_s": a.mean(axis=1) / S, "pooled_B_s": b.mean(axis=1) / S,
                   "pooled_diff_s": (b - a).mean(axis=1) / S}}


def write_csv(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(OUT / name, index=False, encoding="utf-8", float_format="%.17g")
    return frame


def compare_numeric(name, actual, expected, keys, tolerance=1e-11):
    a = actual.set_index(keys).sort_index()
    b = expected.set_index(keys).sort_index()
    check(name + "_same_row_keys", a.index.equals(b.index))
    values = []
    for column in b.select_dtypes(include=["number"]).columns:
        if column in a:
            av, bv = a[column].to_numpy(float), b[column].to_numpy(float)
            check(name + "_" + column + "_same_NA", np.array_equal(np.isnan(av), np.isnan(bv)))
            good = np.isfinite(av) & np.isfinite(bv)
            if good.any():
                values.append(float(np.abs(av[good] - bv[good]).max()))
    check(name + "_maximum_numeric_difference", max(values, default=0.0), tolerance)


def load_static(panel, manifest):
    selected = [r for r in manifest if r["regime"] == "Static" and r["panel"] == panel
                and r["rule"] == "restricted_A"]
    check(panel + "_six_static_prediction_records", len(selected) == 6)
    detail = PROJECT / "outputs/esin_data_20261214/detail" / Path(selected[0]["detail"]["path"]).name
    pin(detail, selected[0]["detail"])
    frame = pd.read_parquet(detail).reset_index(drop=True)
    identity = hashlib.sha256(("\n".join(frame.window_id.astype(str)) + "\n").encode()).hexdigest()
    core.require(frame.window_id.is_unique, "Duplicate window IDs")
    np.testing.assert_array_equal(frame.reference_P_ns - frame.core_start_ns, frame.p_rel_ns)
    w = core.compute_event_equal_weights(frame)
    check(panel + "_archived_weight_match", float(np.abs(w - frame.weight).max()), 1e-14)
    picks = {arm: np.empty((len(frame), 3), dtype=np.int64) for arm in "AB"}
    provenance = []
    selection = pd.read_csv(E5 / "E5_checkpoint_selection.csv", float_precision="round_trip")
    checkpoint = pd.read_csv(E5 / "E5_checkpoint_manifest.csv")
    for row in selected:
        path = SHARED / row["predictions"]["path"].split("/E5/eval/", 1)[1]
        pin(path, row["predictions"])
        check(panel + f"_{row['arm']}_{row['seed']}_order", identity == row["ordered_ids"])
        check(panel + f"_{row['arm']}_{row['seed']}_count", len(frame) == row["windows"])
        choice = selection[(selection.regime == "Static") & (selection.arm == row["arm"])
                           & (selection.seed == row["seed"])].iloc[0]
        check(panel + f"_{row['arm']}_{row['seed']}_selected_epoch",
              int(choice.restricted_A_best_epoch) == row["epoch"])
        ck = checkpoint[(checkpoint.regime == "Static") & (checkpoint.arm == row["arm"])
                        & (checkpoint.seed == row["seed"]) & (checkpoint.epoch == row["epoch"])].iloc[0]
        check(panel + f"_{row['arm']}_{row['seed']}_original_static_checkpoint",
              "/JEPA_ESIN_T3_20261217/phase_run/train/" in ck.path)
        with np.load(path, allow_pickle=False) as npz:
            values = npz["P_argmax_restricted"]
            check(panel + f"_{row['arm']}_{row['seed']}_integer_restricted_picks",
                  values.dtype == np.dtype("int64") and values.shape == (len(frame),)
                  and bool(((values >= 7) & (values <= 2993)).all()))
            picks[row["arm"]][:, SEEDS.index(row["seed"])] = values
        provenance.append({**row, "local_path": path.as_posix(), "checkpoint": ck.to_dict(),
                           "archive_member": "hpc_E5/eval/" + row["predictions"]["path"].split("/E5/eval/", 1)[1]})
    a = np.abs(picks["A"] * 10_000_000 - frame.p_rel_ns.to_numpy(np.int64)[:, None])
    b = np.abs(picks["B"] * 10_000_000 - frame.p_rel_ns.to_numpy(np.int64)[:, None])
    return frame, model_errors(a, b), provenance


def static_e5_check(panel, frame, errors):
    source = pd.read_csv(E5 / "E5_per_seed_results.csv", float_precision="round_trip")
    source = source[(source.panel == panel) & (source.selection == "restricted_A")
                    & (source.decoder == "restricted") & (source.regime == "Static")]
    seg = core.assign_segments(frame, panel)
    differences = []
    for region, mask in [("all", np.ones(len(frame), bool)), ("leading", seg == 0),
                         ("interior", seg == 1), ("trailing", seg == 2)]:
        w = core.compute_event_equal_weights(frame.loc[mask])
        full_w = frame.weight.to_numpy()[mask]
        for arm in "AB":
            err = errors["PhaseNet_static"][f"err_{arm}_ns"][mask]
            for j, seed in enumerate(SEEDS):
                row = source[(source.region == region) & (source.arm == arm) & (source.seed == seed)].iloc[0]
                differences.extend([abs(float(w @ (err[:, j] / S)) - row.MAE_s),
                                    abs(float(w @ (err[:, j] <= S // 2)) - row.success_0_5s),
                                    abs(float(full_w @ (err[:, j] / S)) - row.global_contribution_s)])
    check(panel + "_E5_24_seed_region_MAE_hit_contribution_max_difference", max(differences), 2e-12)


def individual_station_rows(frame, errors, matrices, ev_lookup, panel):
    output, per_seed = [], []
    for station in sorted(frame.station_id.unique()):
        idx = np.flatnonzero(frame.station_id.to_numpy() == station)
        sub = frame.iloc[idx]
        check(panel + "_" + station + "_one_record_per_station_event",
              int(sub.groupby("event_id").record_id.nunique().max()) == 1)
        w = core.compute_event_equal_weights(sub)
        me = errors["PhaseNet_static"]
        met = core.compute_weighted_metrics(me["err_A_ns"][idx], me["err_B_ns"][idx], w)
        events = ev_lookup.loc[sub.event_id].to_numpy(np.int64)
        draws = core.event_only_bootstrap(events, matrices[0], w, me["pooled_diff_s"][idx], workers=WORKERS)[:, 0]
        interval = core.summarize_bootstrap_draws(draws)
        segments = core.compute_segment_contributions(sub, me["err_A_ns"][idx], me["err_B_ns"][idx],
                                                     w, core.assign_segments(sub, panel))
        rates = [segments[x]["mu_g_s"] for x in core.SEGMENT_NAMES]
        shares = [segments[x]["W_g"] for x in core.SEGMENT_NAMES]
        trans = core.compute_ranking_transition(*rates, *shares)
        row = {"panel": "BR_fixed" if panel == "BR" else panel, "station_id": station,
               "model": "PhaseNet_static", "events": sub.event_id.nunique(),
               "records": sub.record_id.nunique(), "windows": len(sub),
               "full_weight_share": float(frame.weight.iloc[idx].sum()),
               **{k: v for k, v in met.items() if k != "per_seed"},
               **trans, "ci_type": "exploratory_within_station_event_only_poisson",
               **{"boot_" + k: v for k, v in interval.items()}}
        output.append(row)
        per_seed.extend({"panel": row["panel"], "station_id": station, **seed} for seed in met["per_seed"])
    return output, per_seed


def schedules(frame, errors, matrices, ev_lookup, st_lookup, panel):
    me = errors["PhaseNet_static"]
    seg = core.assign_segments(frame, panel)
    w = frame.weight.to_numpy()
    W = np.array([w[seg == k].sum() for k in range(3)])
    r = W[:2] / W[:2].sum()
    qtime = np.array([2.93, 24, 2.93]) / 29.86
    fine, fine_q, nbin, scheme = e9.build_fine_bins(frame, panel)
    target = [("S1", seg, dict(enumerate(W))), ("S2", seg, {0: 0, 1: 1, 2: 0}),
              ("S3", seg, {0: 1/3, 1: 1/3, 2: 1/3}), ("S4", seg, dict(enumerate(qtime))),
              ("S4b", fine, fine_q)]
    for name, p in [("S5a", .25), ("S5b", .5), ("S5c", .75), ("S6", 1.)]:
        target.append((name, seg, {0: (1-p)*r[0], 1: (1-p)*r[1], 2: p}))
    ev = ev_lookup.loc[frame.event_id].to_numpy(np.int64)
    st = st_lookup.loc[frame.station_id].to_numpy(np.int64)
    interval_by_name = {}
    for labels, count, names in [(seg, 3, ["S4"]), (fine, nbin, ["S4b"])]:
        wc = np.column_stack([w * (labels == k) for k in range(count)])
        coeff = np.column_stack([wc, wc * me["pooled_diff_s"][:, None]])
        totals = grouped_draw_totals(ev, st, matrices, coeff)
        rates = np.divide(totals[:, count:], totals[:, :count],
                          out=np.full((core.DRAWS, count), np.nan), where=totals[:, :count] > 0)
        q = qtime if count == 3 else np.array([fine_q[k] for k in range(count)])
        interval_by_name[names[0]] = core.summarize_bootstrap_draws(rates @ q)
    rows, seed_rows = [], []
    for name, labels, q in target:
        weights, diagnostic = core.reweight_by_target_position_distribution(w, labels, q)
        metric = core.compute_weighted_metrics(me["err_A_ns"], me["err_B_ns"], weights)
        row = {"panel": "BR_fixed" if panel == "BR" else panel, "model": "PhaseNet_static",
               "schedule": name, "q_L": float(weights[seg == 0].sum()),
               "q_I": float(weights[seg == 1].sum()), "q_T": float(weights[seg == 2].sum()),
               "bins": nbin if name == "S4b" else 3,
               "scheme": scheme if name == "S4b" else "three_segments",
               **{k: v for k, v in metric.items() if k != "per_seed"}, **diagnostic}
        if name in interval_by_name:
            row.update({"boot_" + k: v for k, v in interval_by_name[name].items()})
        rows.append(row)
        seed_rows.extend({"panel": row["panel"], "schedule": name, **seed} for seed in metric["per_seed"])
    bins = []
    for k in range(nbin):
        mask = fine == k
        bins.append({"panel": "BR_fixed" if panel == "BR" else panel, "bin": k,
                     "target_offset_s": float(frame.target_offset_s[mask].iloc[0]) if panel == "BR_dense" else np.nan,
                     "width_s": fine_q[k] * 29.86, "target_q": fine_q[k],
                     "windows": int(mask.sum()), "empirical_weight": float(w[mask].sum())})
    return rows, seed_rows, bins


def main():
    start = time.perf_counter()
    manifest_path = SHARED / "predictions.json"
    pin(manifest_path, {"bytes": 91376, "sha256": "032c4be1be07481fe01b8e6b171bff5bb3cc7bd7c223bd219f304d4bafe9a41e"})
    manifest = json.loads(manifest_path.read_bytes())
    for path in [E5 / "E5_verification.json", E5 / "E5_per_seed_results.csv",
                 E5 / "E5_checkpoint_selection.csv", E5 / "E5_checkpoint_manifest.csv",
                 E5 / "E5_static_dynamic_interactions.csv", E5 / "E5_bootstrap_results.csv",
                 PROJECT / "work/esin_v2_20261220/E5/panels.py",
                 PROJECT / "work/esin_v2_20261220/E5/evaluate.py",
                 PROJECT / "work/esin_v2_20261220/E5/statistics_e5.py",
                 PROJECT / "outputs/esin_v2_20261220/master/cloud_archive_receipt.json",
                 OLD / "DRIVE_ARCHIVE_RECEIPT.json",
                 MANUSCRIPT / "drafts/ESIN_Final_Revision.md",
                 MANUSCRIPT / "deliverables/SI/Online_Resources_1_to_5_Combined.md"]:
        pin(path)
    receipt = json.loads((E5 / "E5_verification.json").read_bytes())
    for name in ["E5_per_seed_results.csv", "E5_checkpoint_selection.csv", "E5_checkpoint_manifest.csv",
                 "E5_static_dynamic_interactions.csv", "E5_bootstrap_results.csv"]:
        pin(E5 / name, receipt["artifacts_excluding_this_receipt"][name])
    summary = json.loads((OLD / "ESIN_E9_E11_Evaluation_Weight_Matched_Interior_Station_Robustness_20261220.summary.json").read_bytes())
    pin(OLD / "ESIN_E9_E11_Evaluation_Weight_Matched_Interior_Station_Robustness_20261220.summary.json")
    for entry in summary["members"]:
        if entry["arcname"].endswith(("run_e11.py", "run_e9.py", "esin_e9_e11_core.py")) or (
                entry["arcname"].endswith(".csv") and "/11_station_robustness/" in entry["arcname"]):
            pin(Path(entry["source_path"]), entry)
    fix, fix_err, prov_fix = load_static("BR", manifest)
    dense, dense_err, prov_dense = load_static("BR_dense", manifest)
    static_e5_check("BR", fix, fix_err)
    static_e5_check("BR_dense", dense, dense_err)
    paths = core.resolve_paths("local")
    paths["draws_json"] = PROJECT / "outputs/esin_joint_20261217/protocol/results01/draws.json"
    pin(paths["draws_json"])
    matrices, (ev_lookup, st_lookup) = core.load_resampling_matrices("BR", fix, paths)
    check("original_EXP115_BR_draw_manifest_passes_combined_hash_and_ID_hashes", True)
    print("Verified 12 NPZs, static checkpoints, E5 controls, EXP-115 draws", flush=True)

    # Check the sufficient-sum implementation against original E11 on real windows.
    idx = np.arange(0, len(dense), 100)
    sub = dense.iloc[idx]
    w = core.compute_event_equal_weights(sub)
    ev = ev_lookup.loc[sub.event_id].to_numpy(np.int64)
    st = st_lookup.loc[sub.station_id].to_numpy(np.int64)
    args = (ev, st, matrices, w, core.assign_segments(sub, "BR_dense"),
            {"PhaseNet_static": dense_err["PhaseNet_static"]["pooled_diff_s"][idx]})
    original, compact = original_bootstrap(*args, workers=WORKERS), compact_bootstrap(*args)
    diff = max(abs(original["PhaseNet_static"][kind][key] - compact["PhaseNet_static"][kind][key])
               for kind in ("delta", "p_star") for key in original["PhaseNet_static"][kind]
               if np.isfinite(original["PhaseNet_static"][kind][key]))
    check("compact_bootstrap_vs_unmodified_E11_378_real_windows_10000_draws", diff, 1e-11)
    e11.bootstrap_delta_and_pstar = compact_bootstrap

    fix_rows, fix_seeds = e11.run_window_panel_loso("BR_fixed", "BR", fix, fix_err, matrices,
                                                  ev_lookup, st_lookup, workers=WORKERS)
    dense_rows, dense_seeds = e11.run_window_panel_loso("BR_dense", "BR_dense", dense, dense_err,
                                                      matrices, ev_lookup, st_lookup, workers=WORKERS)
    fix_rows = pd.DataFrame(fix_rows).query("model == 'PhaseNet_static'")
    dense_rows = pd.DataFrame(dense_rows).query("model == 'PhaseNet_static'")
    old_fix = pd.read_csv(OLD / "11_station_robustness/E11_loso_fixed_grid.csv", float_precision="round_trip")
    compare_numeric("static_fixed_E11_27_rows", fix_rows, old_fix.query("model == 'PhaseNet_static'"),
                    ["subset_type", "excluded_station", "weighting_mode"])
    old_seed = pd.read_csv(OLD / "11_station_robustness/E11_loso_per_seed.csv", float_precision="round_trip")
    compare_numeric("static_fixed_E11_81_seed_rows", pd.DataFrame(fix_seeds),
                    old_seed.query("panel == 'BR_fixed' and model == 'PhaseNet_static'"),
                    ["subset_type", "excluded_station", "weighting_mode", "seed"])
    write_csv("static_fixed_loso.csv", fix_rows)
    write_csv("static_dense_loso.csv", dense_rows)
    seed_all = write_csv("static_loso_per_seed.csv", fix_seeds + dense_seeds)
    print("Completed 13 dense LOSO folds under both weights; original static fixed E11 bridge passes", flush=True)

    all_individual, all_individual_seed = [], []
    all_schedules, all_schedule_seeds, all_bins = [], [], []
    for panel, frame, errors in [("BR", fix, fix_err), ("BR_dense", dense, dense_err)]:
        individual, seeds = individual_station_rows(frame, errors, matrices, ev_lookup, panel)
        all_individual.extend(individual)
        all_individual_seed.extend(seeds)
        scheduled, scheduled_seed, bins = schedules(frame, errors, matrices, ev_lookup, st_lookup, panel)
        all_schedules.extend(scheduled)
        all_schedule_seeds.extend(scheduled_seed)
        all_bins.extend(bins)
    write_csv("static_individual_stations.csv", all_individual)
    write_csv("static_individual_station_per_seed.csv", all_individual_seed)
    schedule_df = write_csv("static_weighting_schedules.csv", all_schedules)
    write_csv("static_weighting_schedule_per_seed.csv", all_schedule_seeds)
    write_csv("midpoint_and_fixed_bins.csv", all_bins)
    print("Completed individual stations and S1-S6 schedules, including dense 19-bin/fixed 15-bin", flush=True)

    # Original E11 summary schema, supplemented by the new dense static rows only.
    fake_reference = {"br_robustness_matched_by_panel": dict.fromkeys(["BR_fixed", "BR_dense", "BR_pairs"], 0),
                      "br_robustness_max_diff_by_panel": dict.fromkeys(["BR_fixed", "BR_dense", "BR_pairs"], 0.0)}
    summaries = e11.build_robustness_summary(fix_rows, dense_rows, pd.DataFrame(columns=["model"]),
                                            seed_all, fake_reference)
    # The two columns denote comparisons not attempted by that function; leave them undefined.
    summaries[["ref_xcheck_panel_rows", "ref_xcheck_panel_max_diff_s"]] = np.nan
    write_csv("static_robustness_summary.csv", summaries)
    write_csv("static_ittb_omission.csv", pd.concat([fix_rows, dense_rows]).query("excluded_station == 'BR.ITTB'"))
    nominal = core.assign_segments(dense, "BR_dense")
    actual = np.searchsorted(np.array([3*S, 27*S]), dense.p_rel_ns.to_numpy(np.int64), side="right")
    label_rows = []
    for definition, codes in [("nominal_target_offset", nominal), ("actual_p_rel_ns", actual)]:
        for k, name in enumerate(core.SEGMENT_NAMES):
            mask = codes == k
            label_rows.append({"definition": definition, "segment": name, "windows": int(mask.sum()),
                               "weight": float(dense.weight[mask].sum()),
                               "K_s": float(dense.weight[mask] @ dense_err["PhaseNet_static"]["pooled_diff_s"][mask])})
    write_csv("nominal_vs_actual_segments.csv", label_rows)
    write_csv("nominal_actual_boundary_crossings.csv", dense.loc[nominal != actual,
              ["window_id", "record_id", "station_id", "target_offset_s", "p_rel_ns"]].assign(
                  nominal_segment=nominal[nominal != actual], actual_segment=actual[nominal != actual]))

    # Exact addition to the historical family; no alteration or repetition of Holm tests.
    old_summary = pd.read_csv(OLD / "11_station_robustness/E11_robustness_summary.csv", float_precision="round_trip")
    counts = []
    for mode in ["recomputed", "fixed_renormalized"]:
        old = old_summary.query("weighting_mode == @mode")
        new = summaries.query("panel == 'BR_dense' and weighting_mode == @mode").iloc[0]
        counts.append({"weighting_mode": mode, "old_panel_model_combinations": len(old),
                       "old_pooled_folds": 13 * len(old), "new_static_dense_folds": 13,
                       "total_pooled_folds": 13 * (len(old) + 1),
                       "pooled_sign_reversals": int(old.n_sign_reversals_of_13.sum() + new.n_sign_reversals_of_13),
                       "total_seed_folds": 39 * (len(old) + 1),
                       "seed_sign_reversals": int(old.per_seed_sign_reversals_of_39.sum() + new.per_seed_sign_reversals_of_39)})
    write_csv("updated_299_to_312_counts.csv", counts)
    # These fixed cells reproduce the static PhaseNet row of Table 5 and S4.1.
    fixed_summary = summaries.query("panel == 'BR_fixed' and weighting_mode == 'recomputed'").iloc[0]
    write_csv("table5_static_fixed_validation.csv", [{"p_star_percent": 100 * fixed_summary.full_p_star,
              "pstar_ci_low_percent": 100 * fix_rows.query("subset_type == 'full'").iloc[0].boot_p_star_ci_low,
              "pstar_ci_high_percent": 100 * fix_rows.query("subset_type == 'full'").iloc[0].boot_p_star_ci_high,
              "loso_delta_min_s": fixed_summary.loso_Delta_min_s,
              "loso_delta_max_s": fixed_summary.loso_Delta_max_s,
              "fixed_delta_s": fixed_summary.full_Delta_s}])
    old_e9 = pd.read_csv(OLD / "09_evaluation_weight_sensitivity/E9_predefined_weighting_scenarios.csv",
                         float_precision="round_trip")
    if {"dataset", "model", "scenario", "Delta_MAE_s"}.issubset(old_e9):
        for row in schedule_df.query("panel == 'BR_fixed'").itertuples():
            names = dict(zip(["S1", "S2", "S3", "S4", "S4b", "S5a", "S5b", "S5c", "S6"], e9.SCENARIO_ORDER))
            old = old_e9[(old_e9.dataset == "BR") & (old_e9.model == "PhaseNet_static") &
                         (old_e9.scenario == names[row.schedule])]
            if len(old) == 1:
                check("fixed_" + row.schedule + "_E9_schedule_delta", abs(row.Delta_MAE_s - old.iloc[0].Delta_MAE_s), 1e-11)
                if row.schedule in ["S4", "S4b"]:
                    for column, old_column in [("boot_ci_low", "ci_low"), ("boot_ci_high", "ci_high")]:
                        check("fixed_" + row.schedule + "_E9_" + column,
                              abs(getattr(row, column) - old.iloc[0][old_column]), 1e-11)
    result = {"status": "COMPLETE", "elapsed_s": time.perf_counter() - start,
              "model": "static scratch PhaseNet, original EXP-113 checkpoints", "selection": "restricted_A",
              "decoder": "P_argmax_restricted, inclusive samples [7,2993]",
              "seeds": list(SEEDS), "draws": json.loads(paths["draws_json"].read_bytes())["BR"],
              "intervals": "95% percentile, numpy linear quantile; E11 fixed base-weight crossed Poisson; "
                           "event-only multipliers for individual stations; outside unchanged Holm126 family",
              "nominal_actual_changed_windows": int((nominal != actual).sum()),
              "prediction_provenance": prov_fix + prov_dense,
              "checks": CHECKS, "source_pins": list(PINS.values()),
              "outputs": {p.name: pin(p) for p in OUT.glob("*.csv")},
              "historical_failures": ["Pre-transfer file search found no static dense NPZ; superseded by shared E5 transfer.",
                    "Initial exploratory E5 CSV inspection assumed metric column on per-seed table (AttributeError); corrected.",
                    "Initial draws path from core.resolve_paths did not exist; pinned actual protocol/results01/draws.json.",
                    "Initial E9 transition CSV inspection assumed panel; actual column is dataset; corrected."],
              "archive_evidence": "EXP-116 archive and E9/E11 downloaded-object readback receipts retained unchanged; "
                                  "this task checks the transferred NPZ members, not a new whole-archive readback."}
    pin(Path(__file__))
    result["source_pins"] = list(PINS.values())
    (OUT / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({"status": result["status"], "elapsed_s": round(result["elapsed_s"], 2),
                      "counts": counts, "checks": len(CHECKS)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
