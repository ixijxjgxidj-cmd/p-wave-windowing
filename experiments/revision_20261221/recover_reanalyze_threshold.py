"""Read only a supplied local EXP-116 archive and reanalyse verified BR NPZs.

Requires numpy, pandas, pyarrow and (for .tar.zst) zstandard. No downloads,
SSH, model loading, training, inference, archive extraction or deletion.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import traceback

import numpy as np
import pandas as pd

from threshold_analysis import bootstrap, ordered_ids, score, sha, validate_frame, validate_predictions

HERE = Path(__file__).resolve().parent


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def selected_bytes(archive, wanted):
    found = {}
    with ExitStack() as stack:
        source = stack.enter_context(archive.open("rb"))
        if archive.name.endswith(".zst"):
            import zstandard
            stream = stack.enter_context(zstandard.ZstdDecompressor().stream_reader(source))
            tar = stack.enter_context(tarfile.open(fileobj=stream, mode="r|"))
        else:
            tar = stack.enter_context(tarfile.open(fileobj=source, mode="r|*"))
        for item in tar:
            name = item.name
            while name.startswith("./"):
                name = name[2:]
            if name not in wanted:
                continue
            assert name not in found, f"Duplicate selected archive member: {name}"
            assert item.isfile() and item.size <= 4_000_000, name
            member = stack.enter_context(tar.extractfile(item))
            data = member.read(item.size + 1)
            assert len(data) == item.size, name
            found[name] = data
    missing = sorted(wanted - set(found))
    assert not missing, f"Missing archive members: {missing}"
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Already available local EXP-116 .tar.zst; never downloaded by this script")
    parser.add_argument("--detail", type=Path, default=Path("<ESIN_ROOT>/outputs/esin_data_20261214/detail/BR_windows.parquet"))
    parser.add_argument("--spec", type=Path, default=HERE / "recovery_spec.json")
    parser.add_argument("--selection", choices=("restricted_A", "expanded_B", "both"), default="restricted_A")
    parser.add_argument("--bootstrap", action="store_true", help="Recompute original 2,000-draw BR intervals for four metrics")
    parser.add_argument("--out", type=Path, default=HERE / "recovered_reanalysis")
    args = parser.parse_args()
    out = args.out.resolve()
    assert out.is_relative_to(HERE) and out != HERE, "Output must remain in this assignment directory"
    assert not out.exists(), "Use a fresh output subdirectory; preserve earlier results"
    out.mkdir(parents=True)
    receipt = {"started_utc": datetime.now(timezone.utc).isoformat(), "argv": sys.argv, "status": "RUNNING"}
    try:
        spec = json.loads(args.spec.read_bytes())
        archive = args.archive.resolve()
        assert archive.is_file(), f"Local archive unavailable: {archive}"
        archive_pin = spec["archive_receipt"]["archive"]
        assert archive.stat().st_size == archive_pin["size_bytes"], "Archive size mismatch"
        assert sha(archive) == archive_pin["sha256"], "Archive SHA-256 mismatch"
        receipt.update(archive=str(archive), archive_sha256=archive_pin["sha256"], archive_hash_match=True)
        assert sha(args.detail) == spec["detail"]["sha256"]
        frame = pd.read_parquet(args.detail).reset_index(drop=True)
        validate_frame(frame)
        assert ordered_ids(frame) == spec["detail"]["ordered_ids"]
        policies = ("restricted_A", "expanded_B") if args.selection == "both" else (args.selection,)
        records = [item for item in spec["records"] if item["rule"] in policies]
        wanted = {item["archive_member"] for item in records} | {"archive_members_sha256.tsv", "archive_manifest.json"}
        found = selected_bytes(archive, wanted)
        manifest = json.loads(found["archive_manifest.json"])
        content_digest = hashlib.sha256(found["archive_members_sha256.tsv"]).hexdigest()
        assert content_digest == archive_pin["content_digest"] == manifest["content_digest"]
        ledger = {}
        for line in found["archive_members_sha256.tsv"].decode("utf-8").splitlines():
            name, size, digest = line.split("\t")
            assert name not in ledger
            ledger[name] = (int(size), digest)
        assert len(ledger) == archive_pin["data_members"] == manifest["data_member_count"]
        predictions, member_checks = {}, []
        for item in records:
            name = item["archive_member"]
            data = found[name]
            pin = item["predictions"]
            digest = hashlib.sha256(data).hexdigest()
            assert (len(data), digest) == (pin["bytes"], pin["sha256"]) == ledger[name], name
            with np.load(io.BytesIO(data), allow_pickle=False) as loaded:
                arrays = {key: loaded[key] for key in loaded.files}
            validate_predictions(arrays, len(frame))
            assert item["ordered_ids"] == ordered_ids(frame)
            predictions[item["rule"], item["regime"], item["arm"], item["seed"]] = arrays
            member_checks.append(dict(member=name, bytes=len(data), sha256=digest, epoch=item["epoch"],
                                      selection=item["rule"], regime=item["regime"], arm=item["arm"], seed=item["seed"]))
        per_seed, summaries, intervals = [], [], []
        for policy in policies:
            for regime in ("Static", "Dynamic"):
                matrix = {(arm, seed): arrays for (rule, group, arm, seed), arrays in predictions.items() if (rule, group) == (policy, regime)}
                assert len(matrix) == 6
                seed_table, summary_table, blocks = score(frame, matrix, regime, policy)
                per_seed.append(seed_table)
                summaries.append(summary_table)
                if args.bootstrap:
                    for scope, (subset, mass, coefficients) in blocks.items():
                        intervals.append(bootstrap(subset, mass, coefficients, scope, regime, policy))
        pd.concat(per_seed, ignore_index=True).to_csv(out / "BR_threshold_per_seed.csv", index=False)
        pd.concat(summaries, ignore_index=True).to_csv(out / "BR_threshold_summary.csv", index=False)
        if intervals:
            pd.concat(intervals, ignore_index=True).to_csv(out / "BR_threshold_intervals.csv", index=False)
        receipt.update(status="COMPLETE", metadata_content_digest=content_digest,
                       unique_NPZ_members=len(wanted) - 2, member_checks=member_checks,
                       detail=dict(path=str(args.detail), sha256=sha(args.detail), ordered_ids=ordered_ids(frame)),
                       files={path.name: {"bytes": path.stat().st_size, "sha256": sha(path)} for path in out.glob("*.csv")},
                       numpy_version=np.__version__, pandas_version=pd.__version__,
                       source_sha256={path.name: sha(path) for path in (Path(__file__), HERE / "threshold_analysis.py")})
    except Exception as error:
        receipt.update(status="FAILED", exception_type=type(error).__name__, exception=str(error), traceback=traceback.format_exc())
        write_json(out / "reanalysis_receipt.json", receipt)
        raise
    receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(out / "reanalysis_receipt.json", receipt)
    print(json.dumps({"status": receipt["status"], "out": str(out), "unique_NPZ_members": receipt["unique_NPZ_members"]}))


if __name__ == "__main__":
    main()
