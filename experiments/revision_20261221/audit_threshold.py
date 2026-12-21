"""Audit existing local BR threshold records and write small review artifacts."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys
import time
import traceback

import numpy as np
import pandas as pd

from threshold_analysis import (GRID, METRICS, PRIMARY, SEEDS, bootstrap, ordered_ids, ratio,
                                score, sha, validate_frame, validate_predictions)

HERE = Path(__file__).resolve().parent
ROOT = Path("<ESIN_ROOT>")
V2 = ROOT / "outputs/esin_v2_20261220"
E5WORK = ROOT / "work/esin_v2_20261220/E5"
REMOTE = "<HPC_PROJECTS_ROOT>/JEPA_ESIN_V2_20261220/E5/"
BASELINE = ROOT / "outputs/manuscripts/esin_v4_integrated_20261220/drafts/ESIN_Final_Revision.md"
SI = ROOT / "outputs/manuscripts/esin_v4_integrated_20261220/deliverables/SI/Online_Resources_1_to_5_Combined.md"


def write_json(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", action="store_true", help="Verify 2,000 original BR crossed-Poisson draws per scope")
    args = parser.parse_args()
    start = time.monotonic()
    receipt = dict(status="RUNNING", started_utc=datetime.now(timezone.utc).isoformat(), argv=sys.argv,
                   python=sys.version, platform=platform.platform(), numpy=np.__version__, pandas=pd.__version__,
                   constraints="Existing local tabular data only; no remote jobs, inference, training, downloads, deletion or manuscript edits")
    source_inventory, comparisons = [], []

    def track(path, expected=None, role=None):
        digest = sha(path)
        if expected is not None:
            assert digest == expected, str(path)
        source_inventory.append(dict(path=str(path), bytes=path.stat().st_size, sha256=digest,
                                     expected_sha256=expected, match=True if expected is not None else None, role=role))
        return path

    def compare(first, second, key, tolerance):
        first, second = np.asarray(first, float), np.asarray(second, float)
        assert first.shape == second.shape, key
        assert np.array_equal(np.isnan(first), np.isnan(second)), key + " NaN pattern"
        finite = np.isfinite(first) & np.isfinite(second)
        difference = float(np.max(np.abs(first[finite] - second[finite]))) if finite.any() else 0.0
        comparisons.append(dict(check=key, numeric_entries=int(finite.sum()), undefined_entries=int(np.isnan(first).sum()),
                                max_abs_difference=difference, tolerance=tolerance, pass_=difference <= tolerance))
        assert difference <= tolerance, (key, difference, tolerance)

    try:
        for path, role in [(BASELINE, "sole manuscript baseline §3.3"), (SI, "Online Resource 5 §3, Table S5.5"),
                           (ROOT / "work/esin_effects_20261221/brief.md", "assignment"),
                           (ROOT / "work/autonomous_research/d03_ssl/agent_handoffs/process_lifecycle143_instructions_20261115.md", "process convention")]:
            track(path, role=role)
        e5 = json.loads(track(V2 / "E5/E5_verification.json", role="E5 verification receipt").read_bytes())
        for name in ("common.py", "evaluate.py", "panels.py", "statistics_e5.py", "collect.py"):
            track(E5WORK / name, e5["local_scripts"][name], "verified E5 source")
        stats_pin = e5["delivery"]["stats"]["predictions"]
        refs = json.loads(track(E5WORK / "predictions.json", stats_pin["sha256"], "E5 exact prediction member pins").read_bytes())
        assert (E5WORK / "predictions.json").stat().st_size == stats_pin["bytes"] and len(refs) == 108
        e3 = json.loads(track(V2 / "E3/E3_verification.json", role="E3 static threshold verification").read_bytes())
        assert e3["status"] == "PASS"
        e1 = json.loads(track(V2 / "E1/E1_verification.json", role="E1 local static decoder input hashes").read_bytes())
        for name in ("scoring.py", "replay.py", "assets.py", "statistics_kernel.cpp"):
            track(ROOT / "work/esin_v2_20261220/E7_E3" / name, e3["source_sha256"][name], "verified E3 implementation")
        archive_receipt = json.loads(track(V2 / "master/cloud_archive_receipt.json", role="historic verified archive object receipt").read_bytes())
        assert archive_receipt["status"] == "COMPLETE"
        track(ROOT / "work/esin_v2_20261220/master/archive_and_verify.py", role="archive source-to-member mapping")
        detail = ROOT / "outputs/esin_data_20261214/detail/BR_windows.parquet"
        track(detail, e3["panels"]["BR"]["detail"], "BR fixed identities, integer reference times, original weights")
        frame = pd.read_parquet(detail).reset_index(drop=True)
        validate_frame(frame)
        assert ordered_ids(frame) == e3["panels"]["BR"]["order"]
        selected_refs = [item for item in refs if item["panel"] == "BR"]
        assert len(selected_refs) == 24
        member_rows, local_predictions = [], {}
        for item in selected_refs:
            pin = item["predictions"]
            assert pin["path"].startswith(REMOTE)
            member = "hpc_E5/" + pin["path"][len(REMOTE):]
            assert item["ordered_ids"] == ordered_ids(frame) and item["detail"]["sha256"] == sha(detail)
            local = E5WORK / pin["path"][len(REMOTE):]
            assert not local.exists(), f"Newly available local NPZ must be analysed: {local}"
            copy = dict(item, archive_member=member, local_candidate=str(local), local_NPZ_present=False)
            member_rows.append(copy)
            if item["regime"] == "Static" and item["rule"] == "restricted_A":
                decoder = ROOT / f'work/esin_v2_20261220/E1/{item["arm"]}_{item["seed"]}_BR_decoders.parquet'
                track(decoder, item["reference"]["sha256"], "exact static full-window pick and FP32 peak")
                assert e1["input_sha256"][decoder.relative_to(ROOT).as_posix()] == item["reference"]["sha256"]
                source = pd.read_parquet(decoder)
                for name in ("window_id", "record_id", "event_id", "window_start"):
                    np.testing.assert_array_equal(source[name], frame[name])
                arrays = {name: source[name].to_numpy() for name in ("P_argmax_restricted", "P_argmax_full", "P_threshold", "P_max_probability")}
                validate_predictions(arrays, len(frame))
                local_predictions[item["arm"], item["seed"]] = arrays
        assert len(local_predictions) == 6
        pd.DataFrame([dict(regime=item["regime"], arm=item["arm"], seed=item["seed"], selection=item["rule"],
                           epoch=item["epoch"], remote_path=item["predictions"]["path"], archive_member=item["archive_member"],
                           bytes=item["predictions"]["bytes"], sha256=item["predictions"]["sha256"],
                           local_NPZ_present=item["local_NPZ_present"]) for item in member_rows]).to_csv(HERE / "archive_members_to_recover.csv", index=False)
        write_json("recovery_spec.json", dict(schema="E5 BR NPZ verified pins v1", archive_receipt=archive_receipt,
                   detail=dict(path=str(detail), bytes=detail.stat().st_size, sha256=sha(detail), ordered_ids=ordered_ids(frame)),
                   records=member_rows, source_predictions_json=dict(path=str(E5WORK / "predictions.json"), sha256=stats_pin["sha256"]),
                   actual_schema=["P_argmax_restricted", "P_argmax_full", "P_threshold", "P_max_probability"],
                   archive_member_mapping="./hpc_E5/ + path relative to E5 remote root; ledger and member bytes must still match on actual recovery"))
        seed_table, summary, blocks = score(frame, local_predictions)
        seed_table.to_csv(HERE / "BR_static_threshold_per_seed.csv", index=False)
        summary.to_csv(HERE / "BR_static_threshold_summary.csv", index=False)
        for name in ("E3_multithreshold_summary.csv", "E3_multithreshold_per_seed.csv", "E3_multithreshold_bootstrap.csv"):
            track(V2 / "E3" / name, e3["delivery"]["E3/out/" + name]["sha256"], "verified unrounded E3 static control")
        reference = pd.read_csv(V2 / "E3/E3_multithreshold_summary.csv", float_precision="round_trip")
        reference = reference[(reference.panel == "BR") & (reference.decoder == "threshold")].set_index(["scope", "tau"]).sort_index()
        actual = summary.set_index(["scope", "tau"]).sort_index()
        fields = [f"{arm}_{metric}" for metric in METRICS for arm in ("A", "B", "delta")]
        compare(actual[fields], reference.loc[actual.index, fields], "E3 static 14 thresholds × 4 scopes × 30 estimates", e3["tolerance"])
        reference_seed = pd.read_csv(V2 / "E3/E3_multithreshold_per_seed.csv", float_precision="round_trip")
        reference_seed = reference_seed[(reference_seed.panel == "BR") & (reference_seed.decoder == "threshold") & reference_seed.arm.isin(["A", "B"])]
        keys = ["scope", "tau", "arm", "seed"]
        reference_seed = reference_seed.set_index(keys).sort_index()
        actual_seed = seed_table.set_index(keys).sort_index()
        compare(actual_seed[list(METRICS[:8])], reference_seed.loc[actual_seed.index, list(METRICS[:8])], "E3 per-seed metrics", e3["tolerance"])
        compare(actual_seed.detected_windows, reference_seed.loc[actual_seed.index, "detected_windows"], "E3 exact raw detection counts", 0)
        if args.bootstrap:
            intervals = []
            original_intervals = pd.read_csv(V2 / "E3/E3_multithreshold_bootstrap.csv", float_precision="round_trip")
            original_intervals = original_intervals[(original_intervals.panel == "BR") & (original_intervals.seed == "mean3")].set_index(["scope", "tau", "metric"])
            for scope, (subset, mass, coefficients) in blocks.items():
                table = bootstrap(subset, mass, coefficients, scope)
                rows = table.set_index(["scope", "tau", "metric"])
                fields = ["A_lower", "A_upper", "B_lower", "B_upper", "lower", "upper"]
                compare(rows[fields], original_intervals.loc[rows.index, fields], "E3 original crossed intervals " + scope, e3["tolerance"])
                compare(rows.valid_draws, original_intervals.loc[rows.index, "valid_draws"], "E3 valid draw counts " + scope, 0)
                intervals.append(table)
                print(f"Verified original BR bootstrap: {scope}", flush=True)
            pd.concat(intervals, ignore_index=True).to_csv(HERE / "BR_static_threshold_intervals.csv", index=False)
        for name in ("E5_per_seed_results.csv", "E5_static_dynamic_interactions.csv", "E5_bootstrap_results.csv", "E5_checkpoint_selection.csv"):
            track(V2 / "E5" / name, e5["artifacts_excluding_this_receipt"][name]["sha256"], "verified full-precision E5 summary")
        original = pd.read_csv(V2 / "E5/E5_per_seed_results.csv", float_precision="round_trip")
        original = original[(original.panel == "BR") & (original.decoder == "threshold_0.30")].copy()
        original = original.rename(columns={"region": "scope"})
        dynamic_rows = []
        sufficiency = []
        for policy in ("restricted_A", "expanded_B"):
            for regime in ("Static", "Dynamic"):
                for scope in ("all", "leading", "interior", "trailing"):
                    selected = original[(original.selection == policy) & (original.regime == regime) & (original.scope == scope)]
                    assert len(selected) == 6
                    row = dict(panel="BR", regime=regime, selection=policy, scope=scope, tau=.30,
                               data_basis="verified E5 per-seed summary; no new window-level recomputation" if (policy, regime) != ("restricted_A", "Static") else "local exact static predictions independently checked")
                    for arm in "AB":
                        records = selected[selected.arm == arm].sort_values("seed")
                        assert records.seed.tolist() == list(SEEDS)
                        det, success, mae = [records[name].to_numpy() for name in ("detection_rate", "success_0_5s", "MAE_s")]
                        row.update({f"{arm}_detection_rate": det.mean(), f"{arm}_success_500ms": success.mean(),
                                    f"{arm}_conditional_hit_500ms": float(ratio(success.mean(), det.mean())),
                                    f"{arm}_conditional_MAE_s": mae.mean(),
                                    f"{arm}_conditional_MAE_pooled_s": float(ratio((mae * det).mean(), det.mean())),
                                    f"{arm}_detected_windows": int(records.n_detected.sum()),
                                    f"{arm}_active_seeds": int((records.n_detected > 0).sum())})
                    for metric in (*PRIMARY, "conditional_MAE_pooled_s"):
                        row["delta_" + metric] = row["B_" + metric] - row["A_" + metric]
                    dynamic_rows.append(row)
                for tau in GRID:
                    sufficiency.append(dict(regime=regime, selection=policy, tau=tau,
                                            status="COMPLETE_LOCAL_RAW" if (regime, policy) == ("Static", "restricted_A") else "SUMMARY_ONLY_AT_0.30" if tau == .30 else "RAW_NPZ_NOT_LOCAL",
                                            cannot_infer_other_thresholds_from="forced picks or single-threshold aggregates"))
        dynamic = pd.DataFrame(dynamic_rows)
        control = dynamic[(dynamic.regime == "Static") & (dynamic.selection == "restricted_A")].set_index("scope")
        local_control = summary[summary.tau == .3].set_index("scope")
        fields = [f"{arm}_{metric}" for metric in (*PRIMARY, "conditional_MAE_pooled_s") for arm in ("A", "B", "delta")]
        compare(control[fields], local_control.loc[control.index, fields], "E5 static τ=.30 under manuscript estimands", 2e-12)
        dynamic.to_csv(HERE / "BR_E5_threshold030_from_verified_summaries.csv", index=False)
        pd.DataFrame(sufficiency).to_csv(HERE / "threshold_data_availability.csv", index=False)
        pd.DataFrame(comparisons).to_csv(HERE / "control_reproduction_checks.csv", index=False)
        pd.DataFrame(source_inventory).to_csv(HERE / "source_inventory_sha256.csv", index=False)
        missing = summary.loc[summary[[f"{arm}_{metric}" for arm in "AB" for metric in ("conditional_hit_500ms", "conditional_MAE_s")]].isna().any(axis=1)]
        receipt.update(status="COMPLETE_LOCAL_AUDIT_WITH_DYNAMIC_RECOVERY_REQUIRED", elapsed_seconds=time.monotonic() - start,
                       static_rows=len(summary), static_per_seed_rows=len(seed_table), E5_tau030_summary_rows=len(dynamic),
                       prediction_refs_SHA256_verified=True, exact_BR_reference_rows=24,
                       unique_BR_NPZ_archive_members=len({item["archive_member"] for item in member_rows}),
                       actual_missing_local_BR_NPZs=23, remote_objects_accessed=0,
                       static_control_checks=comparisons, undefined_static_conditional_rows=len(missing),
                       original_tolerances=dict(E3=e3["tolerance"], E5=2e-12),
                       E5_pooled_MAE_limitation="E5_static_dynamic_interactions threshold MAE_s is ratio of means (pooled), whereas manuscript strict timing mean averages per-seed conditional MAEs; use E5_per_seed_results for §3.3.",
                       archive_receipt_source=str(V2 / "master/cloud_archive_receipt.json"),
                       historic_archive_verification="Source receipt records successful download/hash/full-member verification; not independently re-downloaded in this local-only task")
    except Exception as error:
        receipt.update(status="FAILED", elapsed_seconds=time.monotonic() - start, exception_type=type(error).__name__,
                       exception=str(error), traceback=traceback.format_exc())
        write_json("audit_threshold_receipt.json", receipt)
        raise
    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    receipt["generated_files"] = {path.name: dict(bytes=path.stat().st_size, sha256=sha(path)) for path in HERE.glob("*.csv")}
    receipt["source_scripts"] = {path.name: sha(path) for path in HERE.glob("*.py")}
    write_json("audit_threshold_receipt.json", receipt)
    print(json.dumps({"status": receipt["status"], "static_rows": len(summary), "max_difference": max(item["max_abs_difference"] for item in comparisons),
                      "missing_local_unique_NPZs": 23}, ensure_ascii=False))


if __name__ == "__main__":
    main()
