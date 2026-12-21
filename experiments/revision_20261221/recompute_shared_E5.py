"""Recompute all BR static/dynamic threshold points from verified shared E5 NPZs.

The assigned task needs descriptive points; original static intervals are
independently checked by audit_threshold.py. This script performs no inference.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import pandas as pd

from threshold_analysis import (GRID, METRICS, PRIMARY, SEEDS, ordered_ids, ratio, score,
                                scopes, sha, validate_frame, validate_predictions, weights)

HERE = Path(__file__).resolve().parent
ROOT = Path("<ESIN_ROOT>")
V2 = ROOT / "outputs/esin_v2_20261220"


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE.parent / "e5")
    parser.add_argument("--detail", type=Path, default=ROOT / "outputs/esin_data_20261214/detail/BR_windows.parquet")
    args = parser.parse_args()
    start = time.monotonic()
    inventory, checks = [], []
    receipt = dict(status="RUNNING", started_utc=datetime.now(timezone.utc).isoformat(), argv=sys.argv,
                   python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                   source="Shared verified E5 inputs in updated task brief", remote_calls=0,
                   timing_estimand="strict mean of three seed-specific detected-weight MAEs", hit_estimand="ratio of three-seed mean success to three-seed mean detection",
                   precision="FP32 thresholds and original FP32 global peak; int64 timing errors in nanoseconds")

    def track(path, expected=None, role=""):
        digest = sha(path)
        if expected is not None:
            assert digest == expected, str(path)
        inventory.append(dict(path=str(path), bytes=path.stat().st_size, sha256=digest, expected_sha256=expected, role=role))
        return path

    def compare(first, second, name, tolerance=2e-12):
        first, second = np.asarray(first, float), np.asarray(second, float)
        assert first.shape == second.shape, name
        assert np.array_equal(np.isnan(first), np.isnan(second)), name
        valid = np.isfinite(first)
        delta = float(np.max(np.abs(first[valid] - second[valid]))) if valid.any() else 0.0
        checks.append(dict(check=name, finite_entries=int(valid.sum()), undefined_entries=int(np.isnan(first).sum()),
                           max_abs_difference=delta, tolerance=tolerance, passed=delta <= tolerance))
        assert delta <= tolerance, (name, delta)

    try:
        e5 = json.loads(track(V2 / "E5/E5_verification.json", role="original E5 verification").read_bytes())
        manifest = args.inputs / "predictions.json"
        pin = e5["delivery"]["stats"]["predictions"]
        track(manifest, pin["sha256"], "original 1434644 manifest")
        assert manifest.stat().st_size == pin["bytes"]
        refs = json.loads(manifest.read_bytes())
        assert len(refs) == 108
        requested = [item for item in refs if item["panel"] == "BR" and item["rule"] == "restricted_A"]
        assert len(requested) == 12
        track(args.detail, requested[0]["detail"]["sha256"], "original BR fixed identities, weights and integer reference times")
        frame = pd.read_parquet(args.detail).reset_index(drop=True)
        validate_frame(frame)
        ordered = ordered_ids(frame)
        matrices = {"Static": {}, "Dynamic": {}}
        model_rows = []
        for item in requested:
            path = args.inputs / item["predictions"]["path"].split("/E5/eval/", 1)[1]
            track(path, item["predictions"]["sha256"], "original archived per-window E5 NPZ")
            assert path.stat().st_size == item["predictions"]["bytes"]
            assert item["ordered_ids"] == ordered and item["detail"]["sha256"] == sha(args.detail)
            with np.load(path, allow_pickle=False) as source:
                arrays = {name: source[name] for name in source.files}
            validate_predictions(arrays, len(frame))
            matrices[item["regime"]][item["arm"], item["seed"]] = arrays
            model_rows.append(dict(regime=item["regime"], arm=item["arm"], seed=item["seed"], epoch=item["epoch"],
                                   selection=item["rule"], eval_job=item["job"], path=str(path),
                                   original_path=item["predictions"]["path"], bytes=path.stat().st_size,
                                   sha256=sha(path), ordered_ids=ordered, schema=";".join(arrays)))
            if item["regime"] == "Static":
                path = ROOT / f'work/esin_v2_20261220/E1/{item["arm"]}_{item["seed"]}_BR_decoders.parquet'
                track(path, item["reference"]["sha256"], "independent static decoder copy")
                reference = pd.read_parquet(path)
                for name in ("window_id", "record_id", "event_id", "window_start"):
                    np.testing.assert_array_equal(reference[name], frame[name])
                for name, values in arrays.items():
                    np.testing.assert_array_equal(values, reference[name].to_numpy())
                checks.append(dict(check=f'Static {item["arm"]} {item["seed"]} all four arrays bitwise equal to E1',
                                   finite_entries=4 * len(frame), undefined_entries=0, max_abs_difference=0.0, tolerance=0, passed=True))
        per_seed, summary = [], []
        for regime, matrix in matrices.items():
            assert set(matrix) == {(arm, seed) for arm in "AB" for seed in SEEDS}
            seed, mean, _ = score(frame, matrix, regime, "restricted_A")
            per_seed.append(seed)
            summary.append(mean)
        per_seed = pd.concat(per_seed, ignore_index=True)
        summary = pd.concat(summary, ignore_index=True)
        static = summary[summary.regime == "Static"].set_index(["scope", "tau"]).sort_index()
        e3 = json.loads(track(V2 / "E3/E3_verification.json", role="original E3 controls").read_bytes())
        path = V2 / "E3/E3_multithreshold_summary.csv"
        track(path, e3["delivery"]["E3/out/" + path.name]["sha256"], "unrounded 14-threshold static control")
        reference = pd.read_csv(path, float_precision="round_trip")
        reference = reference[reference.panel == "BR"].set_index(["scope", "tau"]).sort_index()
        names = [f"{arm}_{metric}" for metric in METRICS for arm in ("A", "B", "delta")]
        compare(static[names], reference.loc[static.index, names], "E3 14 thresholds × 4 scopes × 30 estimates", e3["tolerance"])
        for name in ("E5_per_seed_results.csv", "E5_static_dynamic_interactions.csv", "E5_checkpoint_selection.csv"):
            track(V2 / "E5" / name, e5["artifacts_excluding_this_receipt"][name]["sha256"], "original E5 control")
        original = pd.read_csv(V2 / "E5/E5_per_seed_results.csv", float_precision="round_trip")
        original = original[(original.panel == "BR") & (original.selection == "restricted_A") & (original.decoder == "threshold_0.30")].rename(columns={"region": "scope"})
        keys = ["regime", "scope", "arm", "seed"]
        original = original.set_index(keys).sort_index()
        actual = per_seed[per_seed.tau == .30].set_index(keys).sort_index()
        compare(actual[["detection_rate", "success_500ms", "conditional_hit_500ms", "conditional_MAE_s"]],
                original.loc[actual.index, ["detection_rate", "success_0_5s", "hit_given_detection_0_5s", "MAE_s"]],
                "E5 τ=.30 per-seed four metrics for both regimes and all regions")
        compare(actual.detected_windows, original.loc[actual.index, "n_detected"], "E5 τ=.30 exact raw detection counts", 0)
        original_interactions = pd.read_csv(V2 / "E5/E5_static_dynamic_interactions.csv", float_precision="round_trip")
        original_interactions = original_interactions[(original_interactions.panel == "BR") & (original_interactions.selection == "restricted_A") &
                                                     (original_interactions.decoder == "threshold_0.30")].set_index(["region", "metric"])
        metric_map = {"detection_rate": "detection_rate", "success_500ms": "success_0.5s", "conditional_hit_500ms": "hit_given_detection_0.5s",
                      "conditional_MAE_pooled_s": "MAE_s"}
        comparison_rows = []
        for row in summary[summary.tau == .30].itertuples():
            for metric in (*PRIMARY, "conditional_MAE_pooled_s"):
                for arm in "AB":
                    exact = getattr(row, f"{arm}_{metric}")
                    mapped = metric_map.get(metric, "MAE_s")
                    gold = original_interactions.loc[row.scope, mapped][f"{row.regime}_{arm}"]
                    matching_estimand = metric != "conditional_MAE_s"
                    comparison_rows.append(dict(regime=row.regime, scope=row.scope, arm=arm, tau=.30, metric=metric,
                                                recomputed=exact, E5_interaction_value=gold, difference=exact-gold,
                                                same_estimand=matching_estimand,
                                                explanation="Strict mean of per-seed conditional MAEs differs from E5 pooled ratio" if not matching_estimand else "Same estimand"))
                    if matching_estimand:
                        compare([exact], [gold], f'E5 τ=.30 {row.regime} {row.scope} {arm} {metric}')
        # Independent nested event -> record -> window means; no use of score()'s weighted sums.
        direct_rows = []
        for regime, matrix in matrices.items():
            for scope, mask in scopes(frame).items():
                selected = frame.loc[mask].reset_index(drop=True)
                identities = selected[["event_id", "record_id"]].copy()
                for arm in "AB":
                    for seed in SEEDS:
                        arrays = matrix[arm, seed]
                        error = np.abs(arrays["P_argmax_full"][mask].astype(np.int64) * 10_000_000 - selected.p_rel_ns.to_numpy(np.int64))
                        det = arrays["P_max_probability"][mask] >= np.float32(.30)
                        identities["det"] = det.astype(float)
                        identities["hit"] = (det & (error <= 500_000_000)).astype(float)
                        identities["error"] = det * (error / 1e9)
                        totals = identities.groupby(["event_id", "record_id"], sort=True)[["det", "hit", "error"]].mean().groupby("event_id", sort=True).mean().mean()
                        direct = [totals.det, totals.hit, float(ratio(totals.hit, totals.det)), float(ratio(totals.error, totals.det))]
                        gold = actual.loc[(regime, scope, arm, seed), ["detection_rate", "success_500ms", "conditional_hit_500ms", "conditional_MAE_s"]].to_numpy(float)
                        compare(direct, gold, f"Independent nested means {regime} {scope} {arm} {seed}")
                        direct_rows.append(dict(regime=regime, scope=scope, arm=arm, seed=seed, detection_rate=direct[0], success_500ms=direct[1],
                                                conditional_hit_500ms=direct[2], conditional_MAE_s=direct[3]))
        per_seed.to_csv(HERE / "BR_static_dynamic_14threshold_per_seed.csv", index=False)
        summary.to_csv(HERE / "BR_static_dynamic_14threshold_summary.csv", index=False)
        summary[summary.scope == "all"].to_csv(HERE / "BR_static_dynamic_14threshold_main.csv", index=False)
        pd.DataFrame(comparison_rows).to_csv(HERE / "BR_E5_threshold030_estimand_comparison.csv", index=False)
        pd.DataFrame(direct_rows).to_csv(HERE / "BR_threshold030_nested_means_check.csv", index=False)
        pd.DataFrame(model_rows).to_csv(HERE / "verified_shared_E5_models.csv", index=False)
        undefined = []
        for row in summary.itertuples():
            for arm in "AB":
                count = getattr(row, arm + "_detected_windows")
                active = getattr(row, arm + "_active_seeds")
                for metric in ("conditional_hit_500ms", "conditional_MAE_s", "conditional_MedAE_s", "conditional_Q95_s", "conditional_hit_500ms_seed_mean"):
                    if not np.isfinite(getattr(row, arm + "_" + metric)):
                        seed_counts = per_seed[(per_seed.regime == row.regime) & (per_seed.scope == row.scope) & (per_seed.arm == arm) & (per_seed.tau == row.tau)]
                        undefined.append(dict(regime=row.regime, scope=row.scope, arm=arm, tau=row.tau, metric=metric,
                                              detected_windows=count, active_seeds=active,
                                              zero_detection_seeds=";".join(map(str, seed_counts.loc[seed_counts.detected_windows == 0, "seed"])),
                                              reason="all seeds have zero detections" if metric == "conditional_hit_500ms" else "at least one seed has zero detections; strict three-seed timing mean undefined"))
        pd.DataFrame(undefined).to_csv(HERE / "BR_non_estimable_conditional_entries.csv", index=False)
        pd.DataFrame(checks).to_csv(HERE / "shared_E5_numerical_checks.csv", index=False)
        pd.DataFrame(inventory).to_csv(HERE / "shared_E5_source_inventory.csv", index=False)
        trends = {}
        for regime in ("Static", "Dynamic"):
            table = summary[(summary.regime == regime) & (summary.scope == "all")]
            pattern = (table.delta_detection_rate > 0) & (table.delta_success_500ms > 0) & (table.delta_conditional_hit_500ms < 0) & (table.delta_conditional_MAE_s > 0)
            trends[regime] = dict(four_way_tradeoff_thresholds=table.loc[pattern, "tau"].tolist(),
                                  B_detection_leads=table.loc[table.delta_detection_rate > 0, "tau"].tolist(),
                                  B_success_leads=table.loc[table.delta_success_500ms > 0, "tau"].tolist(),
                                  A_conditional_hit_leads=table.loc[table.delta_conditional_hit_500ms < 0, "tau"].tolist(),
                                  A_strict_conditional_MAE_leads=table.loc[table.delta_conditional_MAE_s > 0, "tau"].tolist())
        receipt.update(status="COMPLETE", elapsed_seconds=time.monotonic() - start, models=12, shared_npz_bytes=sum(row["bytes"] for row in model_rows),
                       windows=11640, records=5848, events=1293, stations=13, ordered_ids=ordered, detail_sha256=sha(args.detail),
                       per_seed_rows=len(per_seed), summary_rows=len(summary), main_rows=28, undefined_entries=len(undefined),
                       checks=checks, max_abs_difference=max(row["max_abs_difference"] for row in checks), trends=trends,
                       methods=dict(thresholds=GRID.tolist(), detection="P_max_probability >= FP32(tau); P_argmax_full in [0,3000]; earliest maximum certified by original decode",
                                    weight="1/(E*R_e*W_er); subset hierarchies recomputed for each region; detection conditions renormalize these weights per arm/seed",
                                    conditional_MAE="Arithmetic mean of three detected-weight seed MAEs; blank if any seed has zero detections",
                                    conditional_hit="mean(success_500ms)/mean(detection_rate); blank iff all seeds have zero detections"),
                       source_boundaries="BR fixed restricted_A checkpoint selection only; both training policies A/B and all three seeds under static/dynamic regimes",
                       original_static_control="audit_threshold_receipt.json and BR_static_threshold_intervals.csv preserve independently reproduced original 2,000 crossed-draw limits; no new dynamic intervals required by updated brief",
                       stale_initial_audit="audit_threshold_receipt.json and threshold_data_availability.csv describe inventory before shared NPZ arrival; superseded for primary BR by this COMPLETE receipt")
    except Exception as error:
        receipt.update(status="FAILED", exception_type=type(error).__name__, exception=str(error), traceback=traceback.format_exc())
        dump(HERE / "shared_E5_threshold_receipt.json", receipt)
        raise
    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    receipt["source_sha256"] = {path.name: sha(path) for path in (Path(__file__), HERE / "threshold_analysis.py")}
    receipt["outputs"] = {path.name: dict(bytes=path.stat().st_size, sha256=sha(path)) for path in HERE.glob("*.csv") if path.name.startswith(("BR_static_dynamic_", "BR_E5_threshold030_estimand", "BR_threshold030_nested", "BR_non_estimable", "shared_E5_", "verified_shared_"))}
    dump(HERE / "shared_E5_threshold_receipt.json", receipt)
    print(json.dumps({"status": receipt["status"], "models": 12, "main_rows": 28, "max_abs_difference": receipt["max_abs_difference"], "trends": trends}, ensure_ascii=False))


if __name__ == "__main__":
    main()
