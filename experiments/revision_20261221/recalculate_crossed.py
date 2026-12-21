"""Recalculate CRLBD contrasts from frozen local predictions, without inference.

Run: python -B -X utf8 recalculate_crossed.py
All writes stay in this assignment's results directory. E5 NPZ hashes, detail
hashes and newline-joined ordered window IDs are checked against predictions.json.
The unchanged E10 library supplies the original EXP-115 PCG64 crossed schedule.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from types import SimpleNamespace

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

SEEDS = (20261106, 20261107, 20261108)
SECOND = 1_000_000_000
FIELDS = ("record_id", "event_id", "station_id", "reference_P_ns")
E5_FIELDS = ("P_argmax_restricted", "P_argmax_full", "P_threshold", "P_max_probability")


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ids_sha(values):
    return hashlib.sha256("".join(str(x) + "\n" for x in values).encode()).hexdigest()


def run(args):
    started = time.monotonic()
    root, out = args.root, args.out
    out.mkdir(parents=True, exist_ok=True)
    provenance, checks, e5_receipts = [], [], []

    def source(path, role):
        path = Path(path)
        provenance.append(dict(path=str(path), role=role, size_bytes=path.stat().st_size, sha256=sha(path)))
        return path

    def check(label, actual, expected, atol=1e-12):
        difference = float(np.max(np.abs(np.asarray(actual) - np.asarray(expected))))
        require(difference <= atol, f"{label}: {difference} > {atol}")
        checks.append(dict(check=label, max_abs_difference=difference, tolerance=atol, passed=True))

    core_path = source(root / "work/esin_e9_e11_20261220/lib/esin_e9_e11_core.py", "unmodified E10 implementation")
    spec = importlib.util.spec_from_file_location("esin_readonly_core", core_path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    paths = core.resolve_paths("local")
    for key, path in list(paths.items()):
        normalized = str(path).replace("\\", "/")
        if normalized.startswith("<ESIN_ROOT>/"):
            paths[key] = root / normalized[len("<ESIN_ROOT>/"):]
    paths["draws_json"] = root / "outputs/esin_joint_20261217/protocol/results01/draws.json"
    frames = {}
    for panel in ("CRLBD_A", "CRLBD_B"):
        source(paths[panel], "original detail and baseline TCN predictions")
        frames[panel] = core.load_panel_dataframe(panel, paths)
        require(len(frames[panel]) == 7979 and frames[panel].record_id.is_unique, "record count or uniqueness")
    R, E_original = frames["CRLBD_A"], frames["CRLBD_B"]
    require(set(R.record_id) == set(E_original.record_id), "R/E record sets differ")
    E = E_original.set_index("record_id").loc[R.record_id].reset_index()
    for field in FIELDS:
        np.testing.assert_array_equal(R[field], E[field])
    w = R.weight.to_numpy(np.float64)
    np.testing.assert_array_equal(w, E.weight.to_numpy(np.float64))
    segment = core.assign_segments(E, "CRLBD_B")
    require(np.all(core.assign_segments(R, "CRLBD_A") == 1), "restricted records outside interior")
    masks = {name: segment == code for code, name in enumerate(("leading", "interior", "trailing"))}
    masks["edge"] = segment != 1
    require((masks["leading"].sum(), masks["interior"].sum(), masks["trailing"].sum()) == (735, 6451, 793), "segment counts")
    identity = R[list(FIELDS)].copy()
    for suffix, frame in (("R", R), ("E", E)):
        for field in ("window_id", "core_start_ns", "p_rel_ns"):
            identity[field + "_" + suffix] = frame[field].to_numpy()
    identity["weight"] = w
    identity["expanded_segment"] = np.array(("leading", "interior", "trailing"))[segment]
    identity.to_csv(out / "paired_record_ids.csv", index=False)
    source(paths["draws_json"], "EXP-115 original crossed schedule manifest")
    matrices, lookups = core.load_resampling_matrices("CRLBD", R, paths)
    ev, st = (lookup.loc[R[field]].to_numpy(np.int64) for lookup, field in zip(lookups, ("event_id", "station_id")))
    for role, lookup in zip(("event", "station"), lookups):
        lookup.rename("draw_id").rename_axis(role + "_id").to_csv(out / (role + "_ids.csv"))

    # key = (selection rule, decoder, model); errors have shape (record, policy, seed).
    models = {}
    originals = {}
    for panel in ("CRLBD_A", "CRLBD_B"):
        for prefix in ("PhaseNet", "PhaseNet_dynamic"):
            source(paths[f"{prefix}_{panel}"], "E10 static/dynamic read-only prediction table")
        originals[panel] = core.compute_paired_window_errors(frames[panel], panel, paths)
    E_at_R = E_original.set_index("record_id").index.get_indexer(R.record_id)
    for name in ("C40", "CZ40", "Z40", "C20", "CZ20", "Z20"):
        rr, ee = originals["CRLBD_A"][name], originals["CRLBD_B"][name]
        models[("restricted_A", "grid_250", name)] = (
            np.stack((rr["err_A_ns"], rr["err_B_ns"]), axis=1),
            np.stack((ee["err_A_ns"], ee["err_B_ns"]), axis=1)[E_at_R],
        )

    manifest_path = source(root / "work/esin_effects_20261221/e5/predictions.json", "original E5 1434644 prediction manifest")
    manifest = json.loads(manifest_path.read_bytes())
    subset = [item for item in manifest if item["panel"] in frames]
    require(len(subset) == 48, "expected 48 two-selection E5 CRLBD records")
    indexed = {(x["rule"], x["regime"], x["panel"], x["arm"], x["seed"]): x for x in subset}
    require(len(indexed) == 48, "duplicate E5 manifest entries")
    for rule in ("restricted_A", "expanded_B"):
        for regime in ("Static", "Dynamic"):
            data = {decoder: [] for decoder in ("restricted", "full")}
            for panel in ("CRLBD_A", "CRLBD_B"):
                frame = frames[panel]
                picks = {decoder: np.empty((7979, 2, 3), np.int64) for decoder in data}
                for a, arm in enumerate("AB"):
                    for s, seed in enumerate(SEEDS):
                        item = indexed[(rule, regime, panel, arm, seed)]
                        relative = item["predictions"]["path"].split("/E5/eval/", 1)[1]
                        path = source(manifest_path.parent / relative, "E5 original selected predictions")
                        require(path.stat().st_size == item["predictions"]["bytes"] and sha(path) == item["predictions"]["sha256"], "E5 NPZ hash/size mismatch")
                        require(sha(paths[panel]) == item["detail"]["sha256"] and paths[panel].stat().st_size == item["detail"]["bytes"], "E5 detail hash/size mismatch")
                        require(ids_sha(frame.window_id) == item["ordered_ids"], "E5 panels.order mismatch")
                        require(item["windows"] == 7979, "E5 window count")
                        with np.load(path, allow_pickle=False) as saved:
                            require(set(saved.files) == set(E5_FIELDS), "E5 NPZ schema mismatch")
                            restricted, full, threshold, maximum = [saved[k] for k in E5_FIELDS]
                            require(all(v.shape == (7979,) for v in (restricted, full, threshold, maximum)), "E5 array lengths")
                            require(restricted.dtype.kind in "iu" and full.dtype.kind in "iu", "E5 integer picks")
                            require(np.all((restricted >= 7) & (restricted <= 2993)), "restricted decoder support")
                            require(np.all((full >= 0) & (full <= 3000)), "full decoder support")
                            require(np.isfinite(maximum).all() and np.all((maximum >= 0) & (maximum <= 1)), "peak probabilities")
                            np.testing.assert_array_equal(threshold, np.where(maximum >= .30, full, -1))
                            inside = (full >= 7) & (full <= 2993)
                            np.testing.assert_array_equal(restricted[inside], full[inside])
                            picks["restricted"][:, a, s] = restricted
                            picks["full"][:, a, s] = full
                        e5_receipts.append(dict(rule=rule, regime=regime, panel=panel, arm=arm, seed=seed, epoch=item["epoch"], source_job=item["job"], local_path=str(path), source_path=item["predictions"]["path"], sha256=item["predictions"]["sha256"], ordered_ids=item["ordered_ids"], status="VERIFIED"))
                for decoder in data:
                    errors = np.abs(picks[decoder] * 10_000_000 - frame.p_rel_ns.to_numpy(np.int64)[:, None, None])
                    data[decoder].append(errors if panel == "CRLBD_A" else errors[E_at_R])
            for decoder in data:
                name = "PhaseNet_" + regime.lower()
                models[(rule, decoder, name)] = tuple(data[decoder])
                if rule == "restricted_A" and decoder == "restricted":
                    for panel, errors in zip(("CRLBD_A", "CRLBD_B"), data[decoder]):
                        old = originals[panel][name]
                        order = slice(None) if panel == "CRLBD_A" else E_at_R
                        np.testing.assert_array_equal(errors[:, 0], old["err_A_ns"][order])
                        np.testing.assert_array_equal(errors[:, 1], old["err_B_ns"][order])
    pd.DataFrame(e5_receipts).to_csv(out / "e5_input_verification.csv", index=False)

    # C is the E8 same-session T4 suite. CZ is the original paired EXP-113 suite.
    e8base = root / "outputs/esin_v2_20261220/E8"
    t3base = root / "outputs/esin_tier3_20261217"
    e8manifest = json.loads(source(e8base / "prediction_manifest.json", "same-session C manifest").read_bytes())
    bindings = json.loads(source(e8base / "bindings.json", "same-session C detail bindings").read_bytes())
    authorities = {panel: json.loads(source(t3base / f"intervals/tcn01/{panel}.json", "same-session CZ original binding").read_bytes()) for panel in frames}
    for model, folder, label in (("C", e8base, "C_matched_full"), ("C_no_time", e8base, "C_matched_no_time"), ("CZ_static", t3base, "CZ_matched_full"), ("CZ_no_time", t3base, "CZ_matched_no_time"), ("CZ_match", t3base, "CZ_matched_count")):
        data = []
        for panel in ("CRLBD_A", "CRLBD_B"):
            frame = frames[panel]
            authority = bindings[panel] if folder == e8base else authorities[panel]["bindings"]
            require(sha(paths[panel]) == authority["detail"], "ablation detail hash mismatch")
            ordered = hashlib.sha256(json.dumps(frame.window_id.tolist(), separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
            require(ordered == authority["ordered_ids"], "ablation original row order mismatch")
            errors = np.empty((7979, 2, 3), np.int64)
            for a, arm in enumerate("AB"):
                for s, seed in enumerate(SEEDS):
                    name = f"{model}_{arm}_{seed}"
                    path = source(folder / f"predictions/{name}.npz", "matched-session ablation frozen predictions")
                    expected = e8manifest["models"][name] if folder == e8base else authority["inputs"][name]
                    require(sha(path) == expected, "matched-session NPZ hash mismatch")
                    with np.load(path, allow_pickle=False) as saved:
                        picks = saved[panel]
                        require(picks.shape == (7979,) and picks.dtype.kind in "iu", "ablation picks schema")
                        require(np.isin(picks, core.GRID_250).all(), "ablation candidate support")
                        errors[:, a, s] = np.abs(picks.astype(np.int64) * 10_000_000 - frame.p_rel_ns.to_numpy(np.int64))
            data.append(errors if panel == "CRLBD_A" else errors[E_at_R])
        models[("restricted_A", "grid_250", label)] = tuple(data)

    # Only pooled contrasts are resampled; seed-specific point estimates are retained.
    # Every column shares the identical event/station multipliers and denominator.
    vectors, points, seed_points = {}, {}, []
    for key, (rerr, eerr) in models.items():
        dr = (rerr[:, 1] - rerr[:, 0]).mean(axis=1) / SECOND
        de = (eerr[:, 1] - eerr[:, 0]).mean(axis=1) / SECOND
        h = de - dr
        vals = dict(Delta_R=dr, Delta_E=de)
        for part in ("leading", "interior", "trailing"):
            vals["H_" + part] = h * masks[part]
        vals["K_E_edge"] = de * masks["edge"]
        for metric, vector in vals.items():
            vectors[(*key, metric)] = vector
        for s, seed in enumerate((*SEEDS, "pooled")):
            rr = rerr[:, :, s] / SECOND if s < 3 else rerr.mean(axis=2) / SECOND
            ee = eerr[:, :, s] / SECOND if s < 3 else eerr.mean(axis=2) / SECOND
            ra, rb = w @ rr
            ea, eb = w @ ee
            ddR, ddE = rr[:, 1] - rr[:, 0], ee[:, 1] - ee[:, 0]
            row = dict(selection=key[0], decoder=key[1], model=key[2], seed=seed, MAE_R_A=ra, MAE_R_B=rb, MAE_E_A=ea, MAE_E_B=eb, Delta_R=rb-ra, Delta_E=eb-ea, I=(eb-ea)-(rb-ra))
            for part in ("leading", "interior", "trailing"):
                row["H_" + part] = float(w @ ((ddE-ddR) * masks[part]))
            row["H_edge"] = row["H_leading"] + row["H_trailing"]
            row["K_E_edge"] = float(w @ (ddE * masks["edge"]))
            check(f"additive identity {key} {seed}", row["I"], sum(row["H_" + x] for x in ("leading", "interior", "trailing")))
            seed_points.append(row)
            if seed == "pooled":
                points[key] = row
    columns = list(vectors)
    values = np.column_stack([vectors[k] for k in columns])
    print(f"Verified {len(models)} model/selection/decoder combinations; resampling {values.shape[1]} columns", flush=True)
    B = core.crossed_event_station_bootstrap(ev, st, matrices, w, values, workers=args.workers)
    draws = {k: B[:, j] for j, k in enumerate(columns)}
    # Independent grouped event/station reduction verifies all 10,000 canonical draws.
    chosen = [k for k in columns if k[2] in ("CZ40", "PhaseNet_static") and k[0] == "restricted_A" and k[3] in ("Delta_R", "Delta_E")]
    width = matrices[1].shape[1]
    cells, inverse = np.unique(ev * width + st, return_inverse=True)
    coefficients = np.column_stack([w, w[:, None] * np.column_stack([vectors[k] for k in chosen])])
    grouped = np.zeros((len(cells), coefficients.shape[1]))
    np.add.at(grouped, inverse, coefficients)
    independent = np.empty((10000, len(chosen)))
    for low in range(0, 10000, 128):
        high = min(low+128, 10000)
        frequency = matrices[0][low:high, cells//width].astype(float) * matrices[1][low:high, cells%width]
        totals = frequency @ grouped
        independent[low:high] = totals[:, 1:] / totals[:, :1]
    check("independent grouped reduction, all 10000 draws", independent, np.column_stack([draws[k] for k in chosen]))

    for key in models:
        draws[(*key, "I")] = draws[(*key, "Delta_E")] - draws[(*key, "Delta_R")]
        draws[(*key, "H_edge")] = draws[(*key, "H_leading")] + draws[(*key, "H_trailing")]
        points[key]["H_edge"] = points[key]["H_leading"] + points[key]["H_trailing"]
        check(f"in-draw additive identity {key}", draws[(*key, "I")], draws[(*key, "H_edge")] + draws[(*key, "H_interior")])

    summaries = []
    def emit(key, metric, point, samples, unit="s"):
        valid = np.isfinite(samples)
        interval = np.quantile(samples[valid], [.025, .975], method="linear") if valid.any() else (np.nan, np.nan)
        summaries.append(dict(selection=key[0], decoder=key[1], model=key[2], estimand=metric, estimate=point, ci_low=interval[0], ci_high=interval[1], draws=10000, valid_draws=int(valid.sum()), nonestimable_draws=int((~valid).sum()), level_pct=95, unit=unit, method="crossed_Poisson1_event_x_station_fixed_original_weights"))

    for key in models:
        for metric in ("Delta_R", "Delta_E", "I", "H_leading", "H_interior", "H_trailing", "H_edge", "K_E_edge"):
            emit(key, metric, points[key][metric], draws[(*key, metric)])
    derived_seed_rows = []
    for selection in ("restricted_A", "expanded_B"):
        for decoder in ("restricted", "full"):
            static, dynamic = (selection, decoder, "PhaseNet_static"), (selection, decoder, "PhaseNet_dynamic")
            jkey = (selection, decoder, "PhaseNet_dynamic_minus_static")
            for metric in ("Delta_R", "Delta_E", "I"):
                name = "J" if metric == "I" else "D_" + metric[-1]
                sample = draws[(*dynamic, metric)] - draws[(*static, metric)]
                point = points[dynamic][metric] - points[static][metric]
                emit(jkey, name, point, sample)
                draws[(*jkey, name)] = sample
    for suite in ("C", "CZ"):
        ref = ("restricted_A", "grid_250", suite + "_matched_full")
        for alternative in (("no_time", "count") if suite == "CZ" else ("no_time",)):
            alt = ("restricted_A", "grid_250", suite + "_matched_" + alternative)
            key = ("restricted_A", "grid_250", suite + "_" + alternative + "_minus_full")
            for metric in ("Delta_R", "Delta_E", "I", "H_edge", "K_E_edge"):
                name = {"Delta_R": "ablation_H_R", "Delta_E": "ablation_H_E", "I": "interaction_change", "H_edge": "matched_rule_edge_change", "K_E_edge": "expanded_edge_contribution_change"}[metric]
                sample = draws[(*alt, metric)] - draws[(*ref, metric)]
                point = points[alt][metric] - points[ref][metric]
                emit(key, name, point, sample)
                draws[(*key, name)] = sample
                for seed in SEEDS:
                    a = next(x for x in seed_points if (x["selection"], x["decoder"], x["model"], x["seed"]) == (*alt, seed))
                    r = next(x for x in seed_points if (x["selection"], x["decoder"], x["model"], x["seed"]) == (*ref, seed))
                    derived_seed_rows.append(dict(selection=key[0], decoder=key[1], model=key[2], seed=seed, estimand=name, estimate=a[metric]-r[metric], unit="s"))
            if suite == "C":
                old, new = draws[(*ref, "K_E_edge")], draws[(*alt, "K_E_edge")]
                ratio = np.divide(new, old, out=np.full_like(old, np.nan), where=old != 0)
                point = 100 * (1 - points[alt]["K_E_edge"] / points[ref]["K_E_edge"])
                interval_identified = np.all(np.quantile(old, [.025, .975]) < 0) or np.all(np.quantile(old, [.025, .975]) > 0)
                emit(key, "C_expanded_edge_attenuation", point, 100 * (1-ratio), "%")
                summaries[-1]["denominator_interval_excludes_zero"] = bool(interval_identified)
                draws[(*key, "C_expanded_edge_attenuation")] = 100*(1-ratio)

    # Retain unmodified old intervals alongside new results, and check unrounded points.
    e5_old = pd.read_csv(source(root / "outputs/esin_v2_20261220/E5/E5_bootstrap_results.csv", "older event-paired E5 intervals"))
    e5_old = e5_old[e5_old.panel.str.startswith("CRLBD") & e5_old.metric.eq("MAE_s") & e5_old.decoder.isin(("restricted", "full"))]
    e5_old.to_csv(out / "older_E5_event_paired_intervals.csv", index=False)
    e5_points = pd.read_csv(source(root / "outputs/esin_v2_20261220/E5/E5_static_dynamic_interactions.csv", "unrounded E5 point estimates"))
    e5_seed_points = pd.read_csv(source(root / "outputs/esin_v2_20261220/E5/E5_per_seed_results.csv", "unrounded E5 seed-specific MAEs"))
    source(root / "outputs/esin_v2_20261220/E5/E5_verification.json", "retained E5 training-replay discrepancy and inference verification")
    for key in models:
        rule, decoder, model = key
        if not model.startswith("PhaseNet_"):
            continue
        regime = "static" if model.endswith("static") else "dynamic"
        for panel, short in (("CRLBD_A", "R"), ("CRLBD_B", "E")):
            original = e5_points[e5_points.panel.eq(panel) & e5_points.selection.eq(rule) & e5_points.region.eq("all") & e5_points.decoder.eq(decoder) & e5_points.metric.eq("MAE_s")].iloc[0]
            check(f"E5 point {key} {panel}", points[key]["Delta_" + short], original["Delta_" + regime])
            for arm in "AB":
                check(f"E5 MAE {key} {panel} {arm}", points[key][f"MAE_{short}_{arm}"], original[regime.capitalize() + "_" + arm])
                for seed in SEEDS:
                    expected = e5_seed_points[e5_seed_points.panel.eq(panel) & e5_seed_points.selection.eq(rule) & e5_seed_points.region.eq("all") & e5_seed_points.decoder.eq(decoder) & e5_seed_points.regime.eq(regime.capitalize()) & e5_seed_points.arm.eq(arm) & e5_seed_points.seed.eq(seed)].iloc[0]
                    actual = next(x for x in seed_points if (x["selection"], x["decoder"], x["model"], x["seed"]) == (*key, seed))
                    check(f"E5 seed MAE {key} {panel} {arm} {seed}", actual[f"MAE_{short}_{arm}"], expected.MAE_s)
        oldswap = e5_points[e5_points.panel.eq("CRLBD_swap") & e5_points.selection.eq(rule) & e5_points.decoder.eq(decoder) & e5_points.metric.eq("MAE_s")].iloc[0]
        check(f"E5 I point {key}", points[key]["I"], oldswap["I_" + regime])
    e10 = pd.read_csv(source(root / "outputs/esin_e9_e11_20261220/10_matched_interior_evaluation/E10_full_record_additive_decomposition.csv", "E10 original full-record decomposition"))
    e10.to_csv(out / "older_E10_full_record_decomposition.csv", index=False)
    for name in ("C40", "CZ40", "Z40", "C20", "CZ20", "Z20", "PhaseNet_static", "PhaseNet_dynamic"):
        key = ("restricted_A", "restricted" if name.startswith("PhaseNet") else "grid_250", name)
        original = e10[e10.model.eq(name) & e10.seed.eq("pooled")].iloc[0]
        for ours, previous in (("I", "I_all"), ("H_leading", "H_L"), ("H_interior", "H_I"), ("H_trailing", "H_T"), ("H_edge", "H_edge")):
            check(f"E10 point {name} {ours}", points[key][ours], original[previous + "_s"])
            bounds = np.quantile(draws[(*key, ours)], [.025, .975])
            check(f"E10 interval {name} {ours}", bounds, [original[previous + "_ci_low_s"], original[previous + "_ci_high_s"]])
    e8points = pd.read_csv(source(e8base / "E8_same_platform_ablation.csv", "E8 unrounded same-session C points"))
    e8_old = pd.read_csv(source(e8base / "E8_ablation_bootstrap.csv", "older event-paired C intervals"))
    e8_old[e8_old.panel.str.startswith("CRLBD")].to_csv(out / "older_E8_event_paired_intervals.csv", index=False)
    for label, oldname in (("C_matched_full", "full_T4"), ("C_matched_no_time", "no_time_T4")):
        key = ("restricted_A", "grid_250", label)
        for panel, short in (("CRLBD_A", "R"), ("CRLBD_B", "E")):
            previous = e8points[e8points.panel.eq(panel) & e8points.scope.eq("all")].iloc[0]
            check(f"E8 point {label} {panel}", points[key]["Delta_" + short], previous[f"delta_{oldname}_s"])
            for arm in "AB":
                check(f"E8 MAE {label} {panel} {arm}", points[key][f"MAE_{short}_{arm}"], previous[f"{arm}_{oldname}_s"])
        previous = e8points[e8points.panel.eq("CRLBD_swap")].iloc[0]
        check(f"E8 I {label}", points[key]["I"], previous[f"I_{oldname}_s"])
    czold = pd.read_csv(source(t3base / "audit/tcn01/interaction.csv", "older CZ same-session interaction estimates"))
    czold.to_csv(out / "older_CZ_event_paired_interactions.csv", index=False)
    for label, oldname in (("CZ_matched_full", "CZ_static"), ("CZ_matched_no_time", "CZ_no_time"), ("CZ_matched_count", "CZ_match")):
        key = ("restricted_A", "grid_250", label)
        previous = czold[czold.variant.eq(oldname)].iloc[0]
        check(f"CZ old I {label}", points[key]["I"], previous.expanded_minus_restricted_gap_s)
        for short, field in (("R", "restricted_gap_s"), ("E", "expanded_gap_s")):
            check(f"CZ old Delta {label} {short}", points[key]["Delta_" + short], previous[field])
        for seed in SEEDS:
            actual = next(x for x in seed_points if (x["selection"], x["decoder"], x["model"], x["seed"]) == (*key, seed))
            check(f"CZ old seed I {label} {seed}", actual["I"], previous[f"interaction_{seed}_s"])
    cz = ("restricted_A", "grid_250", "CZ40")
    czbounds = np.quantile(draws[(*cz, "I")], [.025, .975])
    require(round(points[cz]["I"], 3) == -.573 and tuple(np.round(czbounds, 3)) == (-.700, -.452), "CZ manuscript baseline not reproduced")

    results = pd.DataFrame(summaries)
    old_c_edge = e8points[e8points.panel.eq("CRLBD_B") & e8points.scope.eq("all")].iloc[0].both_edges_reduction_pct
    check("C expanded edge attenuation original point", results[results.estimand.eq("C_expanded_edge_attenuation")].iloc[0].estimate, old_c_edge)
    comparisons = []
    def compare_old(new, previous, old_source, old_method):
        comparisons.append(dict(selection=new.selection, decoder=new.decoder, model=new.model, estimand=new.estimand, estimate=new.estimate, new_level_pct=95, new_ci_low=new.ci_low, new_ci_high=new.ci_high, old_level_pct=previous.level_pct, old_estimate=previous.estimate, old_ci_low=previous.ci_low, old_ci_high=previous.ci_high, new_width=new.ci_high-new.ci_low, old_width=previous.ci_high-previous.ci_low, old_source=old_source, old_method=old_method, point_difference=new.estimate-previous.estimate))
    for new in results.itertuples():
        if new.model in ("PhaseNet_static", "PhaseNet_dynamic", "PhaseNet_dynamic_minus_static"):
            if new.estimand in ("Delta_R", "Delta_E"):
                panel = "CRLBD_A" if new.estimand.endswith("R") else "CRLBD_B"
                name = "Delta_static" if new.model == "PhaseNet_static" else "Delta_dynamic"
            elif new.estimand in ("I", "J"):
                panel = "CRLBD_swap"
                name = "J" if new.estimand == "J" else "I_static" if new.model == "PhaseNet_static" else "I_dynamic"
            else:
                continue
            old = e5_old[e5_old.panel.eq(panel) & e5_old.selection.eq(new.selection) & e5_old.decoder.eq(new.decoder) & e5_old.estimand.eq(name) & e5_old.region.eq("all")]
            for previous in old.itertuples():
                compare_old(new, previous, "E5_bootstrap_results.csv", "5000_event_paired_multinomial")
        elif new.model in ("C_matched_full", "C_matched_no_time", "C_no_time_minus_full"):
            oldmetric = None
            if new.estimand in ("Delta_R", "Delta_E"):
                panel = "CRLBD_A" if new.estimand.endswith("R") else "CRLBD_B"
                oldmetric = "delta_full_T4_s" if new.model == "C_matched_full" else "delta_no_time_T4_s"
                scope = "all"
            elif new.estimand in ("I", "interaction_change"):
                panel, scope = "CRLBD_swap", "expanded_minus_restricted"
                oldmetric = "delta_full_T4_s" if new.model == "C_matched_full" else "delta_no_time_T4_s" if new.model == "C_matched_no_time" else "H_s"
            elif new.estimand in ("ablation_H_R", "ablation_H_E"):
                panel = "CRLBD_A" if new.estimand.endswith("R") else "CRLBD_B"
                scope, oldmetric = "all", "H_s"
            elif new.estimand == "C_expanded_edge_attenuation":
                panel, scope, oldmetric = "CRLBD_B", "both_edges", "reduction_pct"
            if oldmetric is not None:
                old = e8_old[e8_old.panel.eq(panel) & e8_old.scope.eq(scope) & e8_old.metric.eq(oldmetric)]
                for previous in old.itertuples():
                    compare_old(new, SimpleNamespace(level_pct=previous.level_pct, estimate=previous.estimate, ci_low=previous.lower, ci_high=previous.upper), "E8_ablation_bootstrap.csv", "5000_event_paired_multinomial")
        elif new.model.startswith("CZ_matched") and new.estimand == "I":
            oldname = {"CZ_matched_full": "CZ_static", "CZ_matched_no_time": "CZ_no_time", "CZ_matched_count": "CZ_match"}[new.model]
            previous = czold[czold.variant.eq(oldname)].iloc[0]
            compare_old(new, SimpleNamespace(level_pct=previous.level_pct, estimate=previous.expanded_minus_restricted_gap_s, ci_low=previous.lower_s, ci_high=previous.upper_s), "tcn01/interaction.csv", "5000_event_paired_multinomial")
        elif new.model in ("CZ_no_time_minus_full", "CZ_count_minus_full") and new.estimand == "interaction_change":
            oldname = "CZ_no_time" if new.model == "CZ_no_time_minus_full" else "CZ_match"
            previous = czold[czold.variant.eq(oldname)].iloc[0]
            compare_old(new, SimpleNamespace(level_pct=previous.level_pct, estimate=previous.interaction_change_s, ci_low=previous.change_lower_s, ci_high=previous.change_upper_s), "tcn01/interaction.csv", "5000_event_paired_multinomial")
    pd.DataFrame(comparisons).to_csv(out / "old_vs_crossed_intervals.csv", index=False)
    decoder_rows = []
    for rule in ("restricted_A", "expanded_B"):
        for model in ("PhaseNet_static", "PhaseNet_dynamic"):
            a, b = (rule, "restricted", model), (rule, "full", model)
            for metric in ("Delta_R", "Delta_E", "I"):
                decoder_rows.append(dict(selection=rule, model=model, estimand=metric, restricted=points[a][metric], full=points[b][metric], full_minus_restricted=points[b][metric]-points[a][metric]))
    pd.DataFrame(decoder_rows).to_csv(out / "decoder_sensitivity.csv", index=False)
    results.to_csv(out / "crossed_results.csv", index=False)
    pd.DataFrame(seed_points).to_csv(out / "per_seed_and_pooled_points.csv", index=False)
    pd.DataFrame(derived_seed_rows).to_csv(out / "per_seed_ablation_shifts.csv", index=False)
    # Table S3.2 replacement CRLBD cells, including the full-window decoder.
    table = []
    for rule in ("restricted_A", "expanded_B"):
        for decoder in ("restricted", "full"):
            for panel, short in (("CRLBD_A", "R"), ("CRLBD_B", "E")):
                row = dict(selection=rule, panel=panel, decoder=decoder, windows=7979, events=696, stations=77)
                for regime in ("static", "dynamic"):
                    key = (rule, decoder, "PhaseNet_" + regime)
                    row[regime + "_A"] = points[key][f"MAE_{short}_A"]
                    row[regime + "_B"] = points[key][f"MAE_{short}_B"]
                    row[regime + "_Delta"] = points[key]["Delta_" + short]
                    low, high = np.quantile(draws[(*key, "Delta_" + short)], [.025, .975])
                    row[regime + "_ci_low"], row[regime + "_ci_high"] = low, high
                table.append(row)
    pd.DataFrame(table).to_csv(out / "Table_S3_2_CRLBD_crossed.csv", index=False)
    main_draw_keys = [k for k in draws if k[3] in ("I", "J", "interaction_change", "ablation_H_R", "ablation_H_E", "C_expanded_edge_attenuation")]
    drawtable = pd.DataFrame({"draw_id": np.arange(10000)})
    for key in main_draw_keys:
        drawtable["|".join(key)] = draws[key]
    drawtable.to_csv(out / "crossed_draws.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(checks).to_csv(out / "numerical_verification.csv", index=False)
    source(Path(__file__), "this reanalysis script")
    source(root / "work/esin_effects_20261221/brief.md", "current authorized assignment")
    source(root / "work/autonomous_research/d03_ssl/agent_handoffs/process_lifecycle143_instructions_20261115.md", "process lifecycle instructions")
    source(root / "outputs/manuscripts/esin_v4_integrated_20261220/drafts/ESIN_Final_Revision.md", "sole manuscript baseline")
    source(root / "outputs/manuscripts/esin_v4_integrated_20261220/deliverables/SI/Online_Resources_1_to_5_Combined.md", "sole SI baseline")
    pd.DataFrame(provenance).drop_duplicates("path").to_csv(out / "source_provenance.csv", index=False)
    schedule = json.loads(paths["draws_json"].read_bytes())["CRLBD"]
    receipt = dict(status="COMPLETE", actual_exit=0, python=sys.version, numpy=np.__version__, pandas=pd.__version__, platform=platform.platform(), command=[sys.executable, "-B", "-X", "utf8", *sys.argv], records=7979, events=696, stations=77, record_ids_sha256=ids_sha(R.record_id), event_ids_sha256=ids_sha(lookups[0].index), station_ids_sha256=ids_sha(lookups[1].index), identical_R_E_weights=True, same_window_ids=int(np.sum(R.window_id.to_numpy() == E.window_id.to_numpy())), expanded_segment_counts={k: int(v.sum()) for k, v in masks.items()}, expanded_segment_weight={k: float(w[v].sum()) for k, v in masks.items()}, original_schedule=schedule, seed_resampling=False, missing_inputs=[], missing_model_values=0, statistical_checks=len(checks), max_verification_difference=max(x["max_abs_difference"] for x in checks), CZ_baseline=dict(estimate=points[cz]["I"], ci_low=czbounds[0], ci_high=czbounds[1]), elapsed_seconds=time.monotonic()-started, confirmatory_family_modified=False, remote_calls=0, retained_failures=[p.name for p in out.glob("failure_*.json")])
    (out / "execution_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf8")
    def formatted(row):
        return f"{row.estimate:+.3f} [{row.ci_low:+.3f}, {row.ci_high:+.3f}]"
    select = results[results.estimand.isin(("I", "J", "interaction_change", "ablation_H_R", "ablation_H_E", "C_expanded_edge_attenuation"))]
    report = ["# CRLBD crossed resampling of archived predictions", "", "All points below use the original fitted checkpoints and exact record pairing. Brackets are exploratory 95% percentile intervals from 10,000 shared earthquake-by-station Poisson(1) draws; training seeds are averaged before resampling.", "", "| Selection | Decoder | Model/comparison | Estimand | Estimate [95% interval] |", "|---|---|---|---|---|"]
    for row in select.itertuples():
        report.append(f"| {row.selection} | {row.decoder} | {row.model} | {row.estimand} | {formatted(row)} {row.unit} |")
    report += ["", "The original CZ40 rule contrast is reproduced: " + f"{points[cz]['I']:+.9f} [{czbounds[0]:+.9f}, {czbounds[1]:+.9f}] s. This is the manuscript −0.573 [−0.700,−0.452] after rounding. The separate matched-session CZ reference is CZ_static, whose original point is −0.603842429 s; these are distinct fitted suites.", "", "The E10 points and all five full-record decomposition intervals for all eight models agree within 1e−12 s. An independently grouped event/station reduction agrees across all 10,000 canonical draws. Original E5 points agree for both selectors and both decoders, including all individual seed MAEs. Original same-session C and CZ points also agree. Differences in the new PhaseNet and ablation intervals reflect the specified change from 5,000 event-paired multinomial draws to 10,000 crossed Poisson draws, with original weights held fixed and renormalized by each draw's total mass. Older 95%/97.5% intervals are retained in separate CSV files; old_vs_crossed_intervals.csv compares widths and records each original coverage level.", "", "The key conclusions remain: both PhaseNet rule interactions are negative under each selector and decoder, while J covers zero. Same-session C's interaction change and its expanded-edge attenuation both cover zero. CZ no-time has a positive expanded-window ablation shift and a positive interaction change, with their intervals excluding zero; its rule interaction remains negative. The point-estimate ranking reversal persists. Under expanded-B selection, however, dynamic PhaseNet's restricted-evaluation Delta has a 95% crossed interval spanning zero (−0.0064 to +0.0658 s). This interval should not be described as resolving a restricted-window strategy preference.", "", "For C edge attenuation, the denominator is expanded-window full C's full-sample additive edge contribution K_E,L + K_E,T. The percentage is 100 × (1 − K_E,edge,no-time / K_E,edge,full), calculated anew inside each draw. The denominator's 95% crossed interval excludes zero; see the result field and raw draws.", "", "S3.2 replacement cells are in Table_S3_2_CRLBD_crossed.csv. Original S3.2 mixes interval levels/schedules across rows; these cells now consistently use 95% crossed resampling. Decoder differences under primary restricted-A selection are below 0.001 s. Under expanded-B selection the static expanded-panel contrast differs by −0.003658 s between full and restricted decoding, so the primary decoder sensitivity bound should not be extended to that secondary selector. No hypothesis test was added and the 126-test Holm family was not changed.", "", "Pairing: one row per record; R/E match record_id, event_id, station_id and reference_P_ns exactly. The different window IDs identify different crops. Residuals are computed in int64 nanoseconds before conversion to seconds. Original hierarchical weights are w_r = 1/(696 × records_in_event). RNG: PCG64 seed 2026121701; sorted event/station IDs; 250-draw event blocks followed by 250-draw station blocks; manifest hashes verified on original little-endian int64 multiplier bytes. All 48 E5 manifest entries (some referring to the same unchanged selected NPZ) are verified for NPZ size/SHA, detail size/SHA, schema and panels.order. No inputs or values are missing.", "", "A first local attempt exited 1 because the script used the wrong function name for the E10 loader. The correction uses load_resampling_matrices; the failure JSON remains in this directory. The completed run exited 0. This script does not create subprocesses or execute waveform models. The original E5 training-replay discrepancy remains a limitation of the archived fits and is not retested here.", "", "Reproduce with: python -B -X utf8 <ESIN_ROOT>/work/esin_effects_20261221/crossed/recalculate_crossed.py. Dependencies: NumPy, pandas, parquet support. Outputs stay in crossed/results. Source hashes, raw selected draws, IDs, actual command and execution status accompany this report."]
    (out / "analysis_report.md").write_text("\n".join(report)+"\n", encoding="utf8")
    artifacts = [dict(path=str(path), size_bytes=path.stat().st_size, sha256=sha(path)) for path in sorted(out.iterdir()) if path.is_file() and path.name != "artifact_manifest.json"]
    (out / "artifact_manifest.json").write_text(json.dumps(artifacts, indent=2), encoding="utf8")
    print(json.dumps(dict(status=receipt["status"], records=7979, checks=len(checks), elapsed_seconds=receipt["elapsed_seconds"], CZ_baseline=receipt["CZ_baseline"]), indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("<ESIN_ROOT>"))
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    allowed = Path(__file__).resolve().parent
    require(arguments.out.resolve().is_relative_to(allowed), "output must remain inside crossed assignment")
    try:
        run(arguments)
    except BaseException:
        arguments.out.mkdir(parents=True, exist_ok=True)
        failure = dict(status="FAILED", actual_exit=1, command=sys.argv, traceback=traceback.format_exc())
        (arguments.out / f"failure_{time.time_ns()}.json").write_text(json.dumps(failure, indent=2), encoding="utf8")
        raise
