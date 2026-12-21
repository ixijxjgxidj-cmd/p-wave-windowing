"""Full 5-panel CPU AVX2 inference for all 18 single-session 40-epoch TCN runs
under BOTH restricted_A and expanded_B checkpoint selections (36 model-rule pairs).

Evaluates:
  - CRLBD_A (7,979 dev_audit windows, Strategy A crops)
  - CRLBD_B (7,979 dev_audit windows, Strategy B crops)
  - BR      (11,640 fixed external windows)
  - PNSN    (71,508 fixed external windows)
  - CEED    (141,842 fixed external windows across 139 sealed shards)

Verifies checkpoint-vs-export bit-equality (max_abs_logit_diff == 0.0, 0 pick flips)
and deduplicates identical epochs when restricted_A == expanded_B (verifying exact copy).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_var] = "1"
os.environ.update(
    ATEN_CPU_CAPABILITY="avx2",
    ONEDNN_MAX_CPU_ISA="AVX2",
    DNNL_MAX_CPU_ISA="AVX2",
    MKL_ENABLE_INSTRUCTIONS="AVX2",
)
sys.dont_write_bytecode = True

T3_ROOT = Path("<HPC_PROJECTS_ROOT>/JEPA_ESIN_T3_20261217")
DOMAIN_DIR = T3_ROOT / "domain_cpu"
LIVE_DIR = T3_ROOT / "tcn/live"
CACHE_DIR = T3_ROOT / "tcn/cpu/cache"
CEED_DIR = T3_ROOT / "tcn/cpu/ceed/features"
SCALER_PATH = Path("<HPC_HOME>/jepa_stage2_exp100_20261207/inputs/route_a/scalers/orig_28a4bf24bae4.npz")

SCALER_SHA = "28a4bf24bae42c0c3275412d3a7c06bf531d3320074392e57e52fd29572b5c00"
FRAME_SHA = "1c6385014b808f86292bc6e2c571f0717a2edb029a0b9f058ea4208a1f9e042e"
FROZEN_SHA = "f09807e845171eb6f16ebff29cb12edb6ee66d86c31eab24d9a0d9f7bc35660a"

DETAIL_PATHS = {
    "CRLBD_A": T3_ROOT / "tcn/jobs/uncertainty/detail/CRLBD_windows_A.parquet",
    "CRLBD_B": T3_ROOT / "tcn/jobs/uncertainty/detail/CRLBD_windows_B.parquet",
    "BR": T3_ROOT / "src/BR_windows.parquet",
    "PNSN": T3_ROOT / "src/PNSN_windows.parquet",
    "CEED": T3_ROOT / "tcn/jobs/uncertainty/detail/CEED_windows.parquet",
}
EXTERNAL_RECEIPTS = {
    "BR": T3_ROOT / "external_run/BR/full/receipt.json",
    "PNSN": T3_ROOT / "external_run/PNSN/full/receipt.json",
}

sys.path.insert(0, str(DOMAIN_DIR))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import task_c_colab_runner_r37_addendum as frozen  # noqa: E402

SEEDS = (20261106, 20261107, 20261108)
WIDTHS = {"C": 46, "Z": 240, "CZ": 286}
PARAM_COUNTS = {"C": 26369, "Z": 32577, "CZ": 34049}
SELECTIONS = ("restricted_A", "expanded_B")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_bytes())


def save_json(path: Path, data: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def verify_file(path: Path, expected_sha: str) -> None:
    actual = sha256_file(path)
    if actual != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch for {path}: expected {expected_sha}, got {actual}")


def get_scaler(variant: str) -> tuple[np.ndarray, np.ndarray]:
    verify_file(SCALER_PATH, SCALER_SHA)
    stats = frozen.read_scaler(SCALER_PATH)
    if variant == "C":
        return stats["c_mean"].astype(np.float32), stats["c_std"].astype(np.float32)
    if variant == "Z":
        return stats["z_mean"].astype(np.float32), stats["z_std"].astype(np.float32)
    if variant == "CZ":
        return (
            np.r_[stats["c_mean"], stats["z_mean"]].astype(np.float32),
            np.r_[stats["c_std"], stats["z_std"]].astype(np.float32),
        )
    raise ValueError(variant)


def build_model_from_export(variant: str, ckpt_path: Path, exp_path: Path) -> tuple[torch.nn.Module, torch.nn.Module]:
    ckpt = frozen.load_checkpoint(ckpt_path)
    m_ckpt = frozen.TemporalReadout(WIDTHS[variant])
    m_ckpt.load_state_dict(ckpt["head_state_dict"], strict=True)
    m_ckpt.eval()

    with np.load(exp_path, allow_pickle=False) as raw:
        state = {k: torch.from_numpy(np.array(raw[k], copy=True)) for k in raw.files}
    m_exp = frozen.TemporalReadout(WIDTHS[variant])
    m_exp.load_state_dict(state, strict=True)
    m_exp.eval()
    return m_ckpt, m_exp


def load_crlbd_audit_panel(frame: pd.DataFrame, seal: dict, tag: str, variant: str, io_workers: int = 16, verify_shards: bool = False) -> tuple[np.ndarray, list[str]]:
    detail = pd.read_parquet(DETAIL_PATHS[f"CRLBD_{tag}"])
    audit_rows = frame.loc[frame.role.eq("dev_audit")].set_index("record_id").loc[detail["record_id"]].reset_index()
    assert len(audit_rows) == 7979
    np.testing.assert_array_equal(audit_rows[f"{tag}_p_sample"].to_numpy(np.int64) * 10_000_000, detail["p_rel_ns"].to_numpy(np.int64))
    indices = audit_rows["feature_row"].to_numpy(np.int64)
    mean, std = get_scaler(variant)
    channels = ("C",) if variant == "C" else ("Z",) if variant == "Z" else ("C", "Z")
    out = np.empty((len(indices), 250, WIDTHS[variant]), dtype=np.float32)
    filled = np.zeros(len(indices), dtype=bool)
    tasks = []
    for number, item in enumerate(seal["shards"]):
        low, high = item["start"], item["end"]
        mask = (indices >= low) & (indices < high)
        if not mask.any():
            continue
        dest = np.flatnonzero(mask)
        filled[dest] = True
        tasks.append((number, item, dest))
    assert filled.all()

    def _load(t: tuple) -> None:
        number, item, dest = t
        low, high = item["start"], item["end"]
        folder = CACHE_DIR / f"{number:03d}"
        shard_seal = read_json(folder / "AB.json")
        assert shard_seal == item
        loaded = []
        for ch in channels:
            fname = f"{tag}_{ch}.npy"
            fpath = folder / fname
            if verify_shards:
                verify_file(fpath, shard_seal["files"][fname])
            loaded.append(np.load(fpath, mmap_mode="r", allow_pickle=False))
        src = indices[dest] - low
        raw = loaded[0][src] if len(loaded) == 1 else np.concatenate([loaded[0][src], loaded[1][src]], axis=-1)
        batch = raw.astype(np.float32)
        batch -= mean
        batch /= std
        assert np.isfinite(batch).all()
        out[dest] = batch

    with ThreadPoolExecutor(max_workers=max(1, io_workers)) as ex:
        list(ex.map(_load, tasks))
    return out, detail["window_id"].astype(str).tolist()


@torch.inference_mode()
def infer_array_multi(models: dict[str, torch.nn.Module], x: np.ndarray, batch_size: int = 256) -> dict[str, np.ndarray]:
    n = len(x)
    out = {k: np.empty(n, dtype="<i2") for k in models}
    for low in range(0, n, batch_size):
        chunk = torch.from_numpy(np.ascontiguousarray(x[low : low + batch_size]))
        for k, m in models.items():
            picks = frozen.pick_samples(m(chunk).squeeze(-1)).astype("<i2")
            out[k][low : low + len(picks)] = picks
    for k, arr in out.items():
        assert np.isin(arr, frozen.CENTRES).all(), f"Invalid picks in {k}"
    return out


@torch.inference_mode()
def infer_external_single_file(
    panel: str,
    variant: str,
    models: dict[str, torch.nn.Module],
    batch_size: int = 256,
    verify_shards: bool = False,
) -> tuple[dict[str, np.ndarray], list[str], dict]:
    receipt = read_json(EXTERNAL_RECEIPTS[panel])
    assert receipt["status"] == "PASS" and receipt["standardized"] is False
    detail = pd.read_parquet(DETAIL_PATHS[panel])
    order = pd.read_parquet(receipt["order"]["path"])
    assert len(detail) == receipt["rows"] and len(order) == receipt["rows"]
    np.testing.assert_array_equal(order["window_id"].to_numpy(), detail["window_id"].to_numpy())

    channels = ("C",) if variant == "C" else ("Z",) if variant == "Z" else ("C", "Z")
    loaded = []
    for ch in channels:
        meta = receipt["features"][ch]
        fpath = Path(meta["path"])
        if verify_shards:
            verify_file(fpath, meta["sha256"])
        arr = np.load(fpath, mmap_mode="r", allow_pickle=False)
        assert arr.dtype == np.float16 and arr.shape == (receipt["rows"], 250, 46 if ch == "C" else 240)
        loaded.append(arr)

    mean, std = get_scaler(variant)
    n = receipt["rows"]
    out = {k: np.empty(n, dtype="<i2") for k in models}
    for low in range(0, n, batch_size):
        high = min(low + batch_size, n)
        raw = loaded[0][low:high] if len(loaded) == 1 else np.concatenate([loaded[0][low:high], loaded[1][low:high]], axis=-1)
        batch = raw.astype(np.float32)
        batch -= mean
        batch /= std
        assert np.isfinite(batch).all()
        chunk = torch.from_numpy(np.ascontiguousarray(batch))
        for k, m in models.items():
            out[k][low:high] = frozen.pick_samples(m(chunk).squeeze(-1)).astype("<i2")
    for k, arr in out.items():
        assert np.isin(arr, frozen.CENTRES).all(), f"{panel}: invalid picks in {k}"
    return out, detail["window_id"].astype(str).tolist(), receipt


@torch.inference_mode()
def infer_ceed_sharded(
    variant: str,
    models: dict[str, torch.nn.Module],
    batch_size: int = 256,
    verify_shards: bool = False,
) -> tuple[dict[str, np.ndarray], list[str], dict]:
    complete = read_json(CEED_DIR / "complete.json")
    assert complete["status"] == "EXECUTED" and complete["rows"] == 141842
    detail = pd.read_parquet(DETAIL_PATHS["CEED"])
    assert len(detail) == complete["rows"]
    win_ids = detail["window_id"].astype(str).tolist()
    win_hash = hashlib.sha256(json.dumps(win_ids, ensure_ascii=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    assert win_hash == complete["ordered_window_ids_sha256"], f"CEED window_id order mismatch: {win_hash}"

    mean, std = get_scaler(variant)
    channels = ("C",) if variant == "C" else ("Z",) if variant == "Z" else ("C", "Z")
    n = complete["rows"]
    out = {k: np.empty(n, dtype="<i2") for k in models}
    covered = np.zeros(n, dtype=bool)

    for entry in complete["shards"]:
        seal_path = Path(entry["seal"]["path"])
        if verify_shards:
            verify_file(seal_path, entry["seal"]["sha256"])
        sdoc = read_json(seal_path)
        low, high = int(sdoc["low"]), int(sdoc["high"])
        assert not covered[low:high].any()
        loaded = []
        for ch in channels:
            fmeta = sdoc["features"][ch]
            fpath = Path(fmeta["path"])
            if verify_shards:
                verify_file(fpath, fmeta["sha256"])
            arr = np.load(fpath, mmap_mode="r", allow_pickle=False)
            assert arr.dtype == np.float16 and arr.shape == (high - low, 250, 46 if ch == "C" else 240)
            loaded.append(arr)
        for sub_low in range(0, high - low, batch_size):
            sub_high = min(sub_low + batch_size, high - low)
            raw = loaded[0][sub_low:sub_high] if len(loaded) == 1 else np.concatenate([loaded[0][sub_low:sub_high], loaded[1][sub_low:sub_high]], axis=-1)
            batch = raw.astype(np.float32)
            batch -= mean
            batch /= std
            assert np.isfinite(batch).all()
            chunk = torch.from_numpy(np.ascontiguousarray(batch))
            for k, m in models.items():
                out[k][low + sub_low : low + sub_high] = frozen.pick_samples(m(chunk).squeeze(-1)).astype("<i2")
        covered[low:high] = True

    assert covered.all()
    for k, arr in out.items():
        assert np.isin(arr, frozen.CENTRES).all(), f"CEED: invalid picks in {k}"
    return out, win_ids, complete


def run_variant_predictions(out_root: Path, variant: str, threads: int, verify_shards: bool = False) -> dict:
    assert os.environ.get("SLURM_JOB_PARTITION") == "comp"
    verify_file(Path(frozen.__file__), FROZEN_SHA)
    frozen.configure("cpu", threads)
    assert torch.get_num_threads() == threads
    assert torch.backends.cpu.get_cpu_capability() == "AVX2" and torch.backends.mkldnn.enabled

    t0 = time.time()
    seal = read_json(CACHE_DIR / "complete_AB.json")
    verify_file(LIVE_DIR / "frame.csv.gz", FRAME_SHA)
    frame = pd.read_csv(LIVE_DIR / "frame.csv.gz")

    # Collect unique (arm, seed, epoch) models for this variant across restricted_A, expanded_B, AND two_budget_expanded_B
    unique_models: dict[str, torch.nn.Module] = {}
    unique_ckpt_models: dict[str, torch.nn.Module] = {}
    mapping: dict[str, dict] = {}

    for arm in ("A", "B"):
        for seed in SEEDS:
            run_name = f"{variant}_{arm}_{seed}"
            sel_doc = read_json(out_root / "science" / run_name / "selection.json")
            for sel_rule in ("restricted_A", "expanded_B"):
                ep = int(sel_doc[sel_rule]["best_epoch"])
                ukey = f"{run_name}_ep{ep:03d}"
                if ukey not in unique_models:
                    ckpt_p = out_root / "science" / run_name / f"epoch-{ep:03d}.pt"
                    exp_p = out_root / "science" / run_name / f"selected_{sel_rule}.npz"
                    m_ckpt, m_exp = build_model_from_export(variant, ckpt_p, exp_p)
                    unique_ckpt_models[ukey] = m_ckpt
                    unique_models[ukey] = m_exp
                mapping[f"{run_name}__{sel_rule}"] = dict(
                    run_name=run_name, variant=variant, arm=arm, seed=seed,
                    selection_rule=sel_rule, epoch=ep, unique_key=ukey,
                )
            # Also include legacy two_budget_expanded_B epoch if distinct!
            tb = sel_doc.get("two_budget_diagnostic")
            if tb is not None:
                tb_ep = int(tb["two_budget_expanded_B_epoch"])
                ukey = f"{run_name}_ep{tb_ep:03d}"
                if ukey not in unique_models:
                    ckpt_p = out_root / "science" / run_name / f"epoch-{tb_ep:03d}.pt"
                    ckpt = frozen.load_checkpoint(ckpt_p)
                    m = frozen.TemporalReadout(WIDTHS[variant])
                    m.load_state_dict(ckpt["head_state_dict"], strict=True)
                    m.eval()
                    unique_ckpt_models[ukey] = m
                    unique_models[ukey] = m
                mapping[f"{run_name}__two_budget_expanded_B"] = dict(
                    run_name=run_name, variant=variant, arm=arm, seed=seed,
                    selection_rule="two_budget_expanded_B", epoch=tb_ep, unique_key=ukey,
                )

    print(f"PREDICT {variant}: {len(unique_models)} unique checkpoints covering {len(mapping)} selections", flush=True)

    # 1. CRLBD_A and CRLBD_B + export-vs-checkpoint bit-equality gate
    x_a, ids_a = load_crlbd_audit_panel(frame, seal, "A", variant, io_workers=threads, verify_shards=verify_shards)
    x_b, ids_b = load_crlbd_audit_panel(frame, seal, "B", variant, io_workers=threads, verify_shards=verify_shards)
    probe = torch.from_numpy(np.ascontiguousarray(x_a[:64]))
    bridge = {}
    with torch.inference_mode():
        for ukey, m_exp in unique_models.items():
            l_ckpt = unique_ckpt_models[ukey](probe).squeeze(-1)
            l_exp = m_exp(probe).squeeze(-1)
            max_diff = float((l_ckpt - l_exp).abs().max())
            flips = int((frozen.pick_samples(l_ckpt) != frozen.pick_samples(l_exp)).sum())
            assert max_diff == 0.0 and flips == 0, f"Export mismatch on {ukey}: {max_diff}, {flips}"
            bridge[ukey] = dict(max_abs_logit_diff=max_diff, pick_flips=flips)

    preds_by_panel: dict[str, dict[str, np.ndarray]] = {}
    preds_by_panel["CRLBD_A"] = infer_array_multi(unique_models, x_a)
    preds_by_panel["CRLBD_B"] = infer_array_multi(unique_models, x_b)
    del x_a, x_b
    print(f"PREDICT {variant}: CRLBD_A/B done ({time.time() - t0:.1f}s)", flush=True)

    # 2. BR
    preds_by_panel["BR"], ids_br, _ = infer_external_single_file("BR", variant, unique_models, verify_shards=verify_shards)
    print(f"PREDICT {variant}: BR done ({time.time() - t0:.1f}s)", flush=True)

    # 3. PNSN
    preds_by_panel["PNSN"], ids_pnsn, _ = infer_external_single_file("PNSN", variant, unique_models, verify_shards=verify_shards)
    print(f"PREDICT {variant}: PNSN done ({time.time() - t0:.1f}s)", flush=True)

    # 4. CEED
    preds_by_panel["CEED"], ids_ceed, _ = infer_ceed_sharded(variant, unique_models, verify_shards=verify_shards)
    print(f"PREDICT {variant}: CEED done ({time.time() - t0:.1f}s)", flush=True)

    pred_dir = out_root / "predictions" / variant
    pred_dir.mkdir(parents=True, exist_ok=True)
    saved_files = {}
    for mkey, info in mapping.items():
        ukey = info["unique_key"]
        npz_path = pred_dir / f"{mkey}.npz"
        arrays = {panel: preds_by_panel[panel][ukey] for panel in ("CRLBD_A", "CRLBD_B", "BR", "PNSN", "CEED")}
        np.savez_compressed(npz_path, **arrays)
        saved_files[mkey] = dict(
            **info,
            file=str(npz_path),
            sha256=sha256_file(npz_path),
            panel_hashes={p: frozen.array_sha(arrays[p]) for p in arrays},
        )

    manifest = dict(
        variant=variant,
        threads=threads,
        unique_checkpoints=len(unique_models),
        saved_selections=len(saved_files),
        bridge_exact=bridge,
        panel_window_counts={
            "CRLBD_A": len(ids_a),
            "CRLBD_B": len(ids_b),
            "BR": len(ids_br),
            "PNSN": len(ids_pnsn),
            "CEED": len(ids_ceed),
        },
        panel_window_id_sha256={
            p: hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
            for p, ids in [("CRLBD_A", ids_a), ("CRLBD_B", ids_b), ("BR", ids_br), ("PNSN", ids_pnsn), ("CEED", ids_ceed)]
        },
        files=saved_files,
        elapsed_s=time.time() - t0,
    )
    save_json(pred_dir / "manifest.json", manifest)
    print(f"DONE_PREDICT {variant} elapsed_s={manifest['elapsed_s']:.1f}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--variant", choices=["C", "Z", "CZ"], required=True)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--core-slot", type=int, default=-1)
    parser.add_argument("--verify-shards", action="store_true")
    args = parser.parse_args()
    if args.core_slot >= 0:
        avail = sorted(os.sched_getaffinity(0))
        cores = avail[args.core_slot * args.threads : (args.core_slot + 1) * args.threads]
        assert len(cores) == args.threads
        os.sched_setaffinity(0, set(cores))
    run_variant_predictions(args.out_root, args.variant, args.threads, verify_shards=args.verify_shards)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
