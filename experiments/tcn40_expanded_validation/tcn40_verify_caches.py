"""One-shot parallel SHA-256 preflight verifier for all sealed read-only caches
used by JEPA_ESIN_TCN40_EXPVAL_20261221 (CRLBD 440 shards, BR, PNSN, CEED 278 shards).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import time

T3_ROOT = Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_T3_20261217")
CACHE_DIR = T3_ROOT / "tcn/cpu/cache"
CEED_DIR = T3_ROOT / "tcn/cpu/ceed/features"
LIVE_DIR = T3_ROOT / "tcn/live"
SCALER_PATH = Path("<HPC_HOME>/jepa_stage2_exp100_20261207/inputs/route_a/scalers/orig_28a4bf24bae4.npz")

SCALER_SHA = "28a4bf24bae42c0c3275412d3a7c06bf531d3320074392e57e52fd29572b5c00"
FRAME_SHA = "1c6385014b808f86292bc6e2c571f0717a2edb029a0b9f058ea4208a1f9e042e"
FROZEN_SHA = "f09807e845171eb6f16ebff29cb12edb6ee66d86c31eab24d9a0d9f7bc35660a"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pair(item: tuple[str, str]) -> tuple[str, bool, str]:
    p_str, expected = item
    actual = sha256_file(Path(p_str))
    return p_str, (actual == expected), actual


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=48)
    args = parser.parse_args()

    t0 = time.time()
    checks: list[tuple[str, str]] = [
        (str(SCALER_PATH), SCALER_SHA),
        (str(LIVE_DIR / "frame.csv.gz"), FRAME_SHA),
        (str(T3_ROOT / "domain_cpu/task_c_colab_runner_r37_addendum.py"), FROZEN_SHA),
    ]

    # 1. CRLBD 110 shards x 4 files = 440 files
    seal = json.loads((CACHE_DIR / "complete_AB.json").read_bytes())
    assert seal["status"] == "SEALED" and seal["rows"] == 112206 and len(seal["shards"]) == 110
    for number, item in enumerate(seal["shards"]):
        folder = CACHE_DIR / f"{number:03d}"
        sdoc = json.loads((folder / "AB.json").read_bytes())
        assert sdoc == item
        for fname, exp_sha in sdoc["files"].items():
            checks.append((str(folder / fname), exp_sha))

    # 2. BR & PNSN
    for ds in ("BR", "PNSN"):
        rec = json.loads((T3_ROOT / f"external_run/{ds}/full/receipt.json").read_bytes())
        assert rec["status"] == "PASS" and rec["standardized"] is False
        for ch in ("C", "Z"):
            checks.append((rec["features"][ch]["path"], rec["features"][ch]["sha256"]))

    # 3. CEED 139 shards x 2 files = 278 files
    comp = json.loads((CEED_DIR / "complete.json").read_bytes())
    assert comp["status"] == "EXECUTED" and comp["rows"] == 141842 and len(comp["shards"]) == 139
    for entry in comp["shards"]:
        sp = Path(entry["seal"]["path"])
        checks.append((str(sp), entry["seal"]["sha256"]))
        sdoc = json.loads(sp.read_bytes())
        for ch in ("C", "Z"):
            checks.append((sdoc["features"][ch]["path"], sdoc["features"][ch]["sha256"]))

    print(f"Verifying {len(checks)} sealed files across {args.workers} threads...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(verify_pair, checks))

    failures = [r for r in results if not r[1]]
    assert not failures, f"SHA-256 verification FAILED on {len(failures)} files: {failures[:5]}"

    receipt = {
        "status": "PASS",
        "files_verified": len(results),
        "failures": 0,
        "elapsed_s": time.time() - t0,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
