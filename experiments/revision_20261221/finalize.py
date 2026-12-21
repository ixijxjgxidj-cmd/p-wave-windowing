"""Finalize added-fold rows, exact missing-draw indices and file hashes."""
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
import reanalyze_dense as analysis

ROOT = Path(__file__).resolve().parent


def main():
    dense = pd.read_csv(ROOT / "static_dense_loso.csv", float_precision="round_trip")
    folds = dense.query("weighting_mode == 'recomputed'").copy()
    folds.insert(0, "expanded_family_fold_id", range(300, 313))
    folds.to_csv(ROOT / "static_dense_13_new_folds.csv", index=False, float_format="%.17g")
    fix = pd.read_parquet("<ESIN_ROOT>/outputs/esin_data_20261214/detail/BR_windows.parquet")
    paths = analysis.core.resolve_paths("local")
    paths["draws_json"] = Path("<ESIN_ROOT>/outputs/esin_joint_20261217/protocol/results01/draws.json")
    matrices, (ev_lookup, st_lookup) = analysis.core.load_resampling_matrices("BR", fix, paths)
    frame = pd.read_parquet("<ESIN_ROOT>/outputs/esin_data_20261214/detail/BR_dense_windows.parquet")
    support = []
    for row in dense.itertuples():
        mask = np.ones(len(frame), bool) if row.subset_type == "full" else frame.station_id.to_numpy() != row.excluded_station
        subset = frame.loc[mask]
        event = ev_lookup.loc[subset.event_id].to_numpy(np.int64)
        station = st_lookup.loc[subset.station_id].to_numpy(np.int64)
        segment = np.searchsorted([3., 27.], subset.target_offset_s.to_numpy(), side="right")
        bad_delta, bad_transition = [], []
        for start in range(0, 10000, 250):
            active = (matrices[0][start:start+250, event] > 0) & (matrices[1][start:start+250, station] > 0)
            segments_present = np.column_stack([active[:, segment == k].any(axis=1) for k in range(3)]).all(axis=1)
            bad_delta.extend((start + np.flatnonzero(~active.any(axis=1))).tolist())
            bad_transition.extend((start + np.flatnonzero(~segments_present)).tolist())
        assert 10000 - len(bad_delta) == row.boot_Delta_MAE_valid_draws
        assert 10000 - len(bad_transition) == row.boot_p_star_valid_draws
        support.append({"panel": row.panel, "excluded_station": row.excluded_station,
                        "weighting_mode": row.weighting_mode,
                        "zero_total_weight_draw_indices_0_based": bad_delta,
                        "missing_segment_support_draw_indices_0_based": bad_transition,
                        "valid_delta_draws": 10000-len(bad_delta),
                        "valid_pstar_draws": 10000-len(bad_transition)})
    (ROOT / "bootstrap_support.json").write_text(json.dumps(support, indent=2), encoding="utf-8")
    verification = json.loads((ROOT / "verification.json").read_bytes())
    immutable = []
    for pin in verification["source_pins"]:
        path = Path(pin["path"])
        if ROOT not in path.parents:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest == pin["sha256"], str(path)
            immutable.append({"path": pin["path"], "unchanged": True})
    artifacts = []
    for p in sorted(ROOT.iterdir()):
        if p.is_file() and p.name != "delivery_manifest.json":
            raw = p.read_bytes()
            artifacts.append({"name": p.name, "path": p.as_posix(), "size_bytes": len(raw),
                              "sha256": hashlib.sha256(raw).hexdigest()})
    result = {"status": "COMPLETE", "artifacts": artifacts,
              "total_artifact_bytes": sum(p["size_bytes"] for p in artifacts),
              "preexisting_sources_unchanged": immutable,
              "historical_preexisting_scripts_and_results": "retained; no training, inference, uploads, deletion or Holm126 changes",
              "additional_tool_failure": "First attempt to create an optional report builder used malformed apply_patch input; rejected before any file write. Corrected with finalize.py and Markdown report.",
              "invalid_draws": [p for p in support if p["zero_total_weight_draw_indices_0_based"]]}
    (ROOT / "delivery_manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "unchanged_sources": len(immutable),
                      "artifact_bytes": result["total_artifact_bytes"], "invalid_draws": result["invalid_draws"]}))


if __name__ == "__main__":
    main()
