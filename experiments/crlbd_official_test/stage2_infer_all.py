"""Phase 3: Fast GPU + multi-core CPU frozen inference for all 30 primary 40-epoch checkpoints
on the paired official CRLBD v1.0.1 test windows (R and E).

Frozen checkpoints evaluated (30 total):
  - 18 TCN 40-epoch heads: {C, CZ, Z} x {A, B} x {20261106, 20261107, 20261108} from esin-tcn-heads.zip
    using the frozen Strategy-A scaler.npz.
  - 12 PhaseNet 40-epoch checkpoints: {Static, Dynamic} x {A, B} x {20261106, 20261107, 20261108}
    (SeisBench 0.12.3, ZNE, NPS, AMP=False, TF32=False), recording both forced [7, 2993] primary
    picks and full [0, 3000] sensitivity picks.

Strict parity & resume safety:
  - Imports canonical windowing.core and windowing.models verbatim (exact PreProc, DKPN CFs,
    enhanced_covariates, normalize_window FP64 stats, SeisLM-base rev a9e9f79, pool_three,
    float16_with_error, TemporalReadout, pick_samples).
  - Processes in resume-safe chunks (sorted by HDF5 bucket for sequential I/O) and reassembles
    exact window_manifest.parquet row order into window_predictions.parquet.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import inspect
import json
import os
import re
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

WINDOW = 3001
SEEDS = (20261106, 20261107, 20261108)
PHASENET_CRLF_SHA = "268f75c16e3ddd6f2feb4d3308b114f777242f57947debf8d147a3bdff00c459"
PHASENET_LF_SHA = "b30d4bc32dcf792076310fc9cd832f50df8ad9f399383587619d7a3ac2e7b9e7"
REF_RE = re.compile(r"([^$]+)\$(\d+),:(\d+),:(\d+)")

# Worker globals for C-feature extraction
_W_PROC = None
_W_MODELS = None
_W_CORE = None


def require(ok: bool, msg: str) -> None:
    if not bool(ok):
        raise RuntimeError(msg)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def state_hash(state: dict[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for name, tensor in state.items():
        h.update(name.encode("utf-8"))
        h.update(tensor.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _init_c_worker(repo_dir: str) -> None:
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    from windowing import core as wcore, models as wmodels
    from windowing.dkpn_signal.signal_classes import PreProc
    global _W_PROC, _W_MODELS, _W_CORE
    _W_PROC = PreProc(**wmodels.DEFAULTS)
    _W_MODELS = wmodels
    _W_CORE = wcore


def _compute_c_and_norm_batch(waveforms: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Compute exact FP16 C features (B, 250, 46) and FP32 normalized waveforms (B, 3, 3001)."""
    n = len(waveforms)
    c_raw = np.empty((n, 250, 46), dtype=np.float32)
    normed = np.empty((n, 3, WINDOW), dtype=np.float32)
    for i in range(n):
        w = waveforms[i]
        c_raw[i] = _W_MODELS.conventional(w, _W_PROC)
        normed[i] = _W_CORE.normalize_window(w)
    c_fp16, c_err = _W_CORE.float16_with_error(c_raw)
    return c_fp16, normed, float(c_err["max_absolute_error"])


def load_phasenet_models(phasenet_dir: Path, manifest_path: Path, device: str) -> tuple[dict[str, torch.nn.Module], dict]:
    from importlib.metadata import version
    from seisbench.models import PhaseNet

    require(version("seisbench") == "0.12.3", f"Expected seisbench 0.12.3, got {version('seisbench')}")
    pn_raw = Path(inspect.getfile(PhaseNet)).read_bytes()
    src_sha = hashlib.sha256(pn_raw).hexdigest()
    crlf_sha = hashlib.sha256(pn_raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")).hexdigest()
    require(
        src_sha in (PHASENET_LF_SHA, PHASENET_CRLF_SHA) and crlf_sha == PHASENET_CRLF_SHA,
        f"PhaseNet source SHA mismatch: raw={src_sha} crlf={crlf_sha}",
    )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    models: dict[str, torch.nn.Module] = {}
    verified = {}
    for entry in manifest["checkpoints"]:
        name = entry["name"]  # e.g. Static_A_20261106
        fp = phasenet_dir / entry["filename"]
        require(fp.is_file(), f"Missing PhaseNet state file: {fp}")
        require(sha256_file(fp) == entry["export_sha256"], f"Export SHA mismatch for {name}")
        with np.load(fp, allow_pickle=False) as z:
            sd = {k: torch.from_numpy(np.array(z[k], copy=True)) for k in z.files}
        sh = state_hash(sd)
        require(sh == entry["state_hash"], f"state_hash mismatch for {name}: {sh} != {entry['state_hash']}")
        m = PhaseNet(in_channels=3, classes=3, phases="NPS", sampling_rate=100, norm="std", filter_factor=1).float()
        require(m.in_samples == WINDOW and m.labels == "NPS" and m.component_order == "ZNE", "PhaseNet geometry mismatch")
        require(sum(p.numel() for p in m.parameters()) == 268443, "PhaseNet param count mismatch")
        m.load_state_dict(sd, strict=True)
        models[name] = m.to(device).eval().requires_grad_(False)
        verified[name] = {
            "epoch": entry["epoch"],
            "source_pt_sha256": entry["source_pt_sha256"],
            "state_hash": sh,
        }
    require(len(models) == 12, f"Expected 12 PhaseNet models, got {len(models)}")
    return models, verified


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-dir", type=Path, required=True, help="Path to repo containing windowing/")
    parser.add_argument("--manifest", type=Path, required=True, help="window_manifest.parquet")
    parser.add_argument("--waveforms", type=Path, required=True, help="waveforms.hdf5")
    parser.add_argument("--tcn-zip", type=Path, required=True, help="esin-tcn-heads.zip")
    parser.add_argument("--seislm-dir", type=Path, required=True, help="Local SeisLM-base dir")
    parser.add_argument("--phasenet-dir", type=Path, required=True, help="Dir with 12 verified PhaseNet .npz state dicts")
    parser.add_argument("--phasenet-manifest", type=Path, required=True, help="phasenet12_manifest.json")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--chunk-records", type=int, default=2048)
    parser.add_argument("--gpu-batch", type=int, default=128)
    parser.add_argument("--c-workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir = args.out_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(args.repo_dir))
    from windowing import core as wcore, models as wmodels
    from seisLM import encode as seislm_encode

    # Strict FP32 deterministic GPU parity (AMP=False, TF32=False)
    require(torch.cuda.is_available(), "CUDA GPU is required for fast Colab inference")
    device = "cuda"
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[stage2] GPU={gpu_name} ({vram_gb:.1f} GB VRAM), CPU cores={os.cpu_count()}, c_workers={args.c_workers}, gpu_batch={args.gpu_batch}", flush=True)

    # Load all frozen models & verify every SHA-256
    encoder = wmodels.load_encoder(args.seislm_dir, device)
    tcn_heads = wmodels.Heads(args.tcn_zip, recipes=["C", "CZ", "Z"], budgets=[40], device=device)
    require(len(tcn_heads.models) == 18, f"Expected 18 TCN 40-epoch heads, got {len(tcn_heads.models)}")
    phasenet_models, phasenet_verified = load_phasenet_models(args.phasenet_dir, args.phasenet_manifest, device)
    print(f"[stage2] Verified & loaded SeisLM-base + 18 TCN heads + 12 PhaseNet models ({time.time() - t0:.1f}s)", flush=True)

    # Load manifest and sort by (bucket, row_i) for sequential HDF5 reading
    mf = pd.read_parquet(args.manifest)
    n_rec = len(mf)
    r_starts = mf["R_start"].to_numpy(np.int64)
    e_starts = mf["E_start"].to_numpy(np.int64)

    parsed = []
    for orig_idx, rid in enumerate(mf["record_id"].astype(str).tolist()):
        m = REF_RE.fullmatch(rid)
        require(m is not None, f"Bad record_id: {rid}")
        parsed.append((m.group(1), int(m.group(2)), orig_idx))
    parsed.sort(key=lambda x: (x[0], x[1]))

    n_chunks = (n_rec + args.chunk_records - 1) // args.chunk_records
    print(f"[stage2] Total paired records={n_rec} ({2 * n_rec} windows) across {n_chunks} chunks of {args.chunk_records}", flush=True)

    tcn_names = sorted(tcn_heads.models.keys())  # e.g. A_C_b40_s20261106
    pn_names = sorted(phasenet_models.keys())    # e.g. Dynamic_A_20261106

    max_c_fp16_err = 0.0
    max_z_fp16_err = 0.0
    prob_checked = False

    with ProcessPoolExecutor(
        max_workers=args.c_workers,
        initializer=_init_c_worker,
        initargs=(str(args.repo_dir),),
    ) as pool, h5py.File(args.waveforms, "r") as hf:
        data_grp = hf["data"]

        for cid in range(n_chunks):
            cpath = chunk_dir / f"chunk_{cid:03d}.npz"
            if cpath.is_file():
                if cid == 0 or (cid + 1) % 5 == 0 or (cid + 1) == n_chunks:
                    print(f"[stage2] Chunk {cid + 1}/{n_chunks} already cached ({cpath.name})", flush=True)
                continue

            tc0 = time.time()
            chunk_items = parsed[cid * args.chunk_records : (cid + 1) * args.chunk_records]
            m_len = len(chunk_items)
            orig_indices = np.array([x[2] for x in chunk_items], dtype=np.int64)

            # 1. Read R and E raw float32 waveforms sequentially from HDF5
            raw_both = np.empty((2 * m_len, 3, WINDOW), dtype=np.float32)
            # First m_len = R, second m_len = E
            cur_bucket = None
            cur_ds = None
            for loc_i, (bname, row_i, oidx) in enumerate(chunk_items):
                if bname != cur_bucket:
                    cur_ds = data_grp[bname]
                    cur_bucket = bname
                trace = np.asarray(cur_ds[row_i], dtype=np.float32)
                sR = int(r_starts[oidx])
                sE = int(e_starts[oidx])
                raw_both[loc_i] = trace[:, sR : sR + WINDOW]
                raw_both[m_len + loc_i] = trace[:, sE : sE + WINDOW]

            t_io = time.time() - tc0

            # 2. Parallel CPU extraction of C features (FP16) and normalized inputs (FP32)
            tc_c0 = time.time()
            n_win = 2 * m_len
            sub_sz = max(64, (n_win + args.c_workers * 2 - 1) // (args.c_workers * 2))
            slices = [raw_both[lo : min(lo + sub_sz, n_win)] for lo in range(0, n_win, sub_sz)]
            c_parts = list(pool.map(_compute_c_and_norm_batch, slices))
            c_fp16 = np.concatenate([p[0] for p in c_parts], axis=0)
            normed = np.concatenate([p[1] for p in c_parts], axis=0)
            max_c_fp16_err = max(max_c_fp16_err, max(p[2] for p in c_parts))
            t_c = time.time() - tc_c0

            # 3. GPU extraction of Z features via frozen SeisLM-base (FP32 -> pool_three -> FP16)
            tc_z0 = time.time()
            z_fp16 = np.empty((n_win, 250, 240), dtype=np.float16)
            with torch.inference_mode():
                for lo in range(0, n_win, args.gpu_batch):
                    hi = min(lo + args.gpu_batch, n_win)
                    xb = torch.from_numpy(normed[lo:hi]).to(device, non_blocking=True)
                    enc = seislm_encode(encoder, xb)
                    require(enc.dtype == torch.float32 and tuple(enc.shape) == (hi - lo, 749, 240),
                            f"Unexpected SeisLM output: {enc.dtype} {enc.shape}")
                    pooled = wcore.pool_three(enc.cpu().numpy())
                    zf, zerr = wcore.float16_with_error(pooled)
                    z_fp16[lo:hi] = zf
                    z_max_abs = float(zerr["max_absolute_error"])
                    if z_max_abs > max_z_fp16_err:
                        max_z_fp16_err = z_max_abs
            del normed
            t_z = time.time() - tc_z0

            # 4. GPU inference for all 18 frozen 40-epoch TCN heads
            tc_t0 = time.time()
            chunk_out: dict[str, np.ndarray] = {"orig_indices": orig_indices}
            tcn_preds_all: dict[str, np.ndarray] = {k: np.empty(n_win, dtype=np.int16) for k in tcn_names}
            with torch.inference_mode():
                tcn_bs = 512
                for lo in range(0, n_win, tcn_bs):
                    hi = min(lo + tcn_bs, n_win)
                    feats = {"c": c_fp16[lo:hi], "z": z_fp16[lo:hi]}
                    out_dict = tcn_heads.predict(feats)
                    for k, arr in out_dict.items():
                        tcn_preds_all[k][lo:hi] = arr.astype(np.int16)
            for k in tcn_names:
                require(bool(np.isin(tcn_preds_all[k], wcore.CENTRES).all()), f"Invalid TCN pick support for {k}")
                chunk_out[f"pick_R_{k}"] = tcn_preds_all[k][:m_len]
                chunk_out[f"pick_E_{k}"] = tcn_preds_all[k][m_len:]
            del c_fp16, z_fp16
            t_tcn = time.time() - tc_t0

            # 5. GPU inference for all 12 frozen PhaseNet checkpoints (Static + Dynamic)
            tc_p0 = time.time()
            pn_rest = {k: np.empty(n_win, dtype=np.int16) for k in pn_names}
            pn_full = {k: np.empty(n_win, dtype=np.int16) for k in pn_names}
            with torch.inference_mode():
                pn_bs = args.gpu_batch * 2
                for lo in range(0, n_win, pn_bs):
                    hi = min(lo + pn_bs, n_win)
                    xb = torch.from_numpy(raw_both[lo:hi]).to(device, non_blocking=True)
                    # annotate_batch_pre is identical across all 12 models (same norm='std', ZNE)
                    prepared = phasenet_models[pn_names[0]].annotate_batch_pre(xb, {})
                    if isinstance(prepared, tuple):
                        prepared = prepared[0]
                    for k in pn_names:
                        prob = phasenet_models[k](prepared)
                        if not prob_checked:
                            p_np = prob.cpu().numpy()
                            require(p_np.ndim == 3 and p_np.shape[1:] == (3, WINDOW), f"Bad PhaseNet shape: {p_np.shape}")
                            require(bool(np.isfinite(p_np).all() and (p_np >= 0).all() and (p_np <= 1).all()), "Invalid PhaseNet probs")
                            require(bool(np.allclose(p_np.sum(1), 1.0, atol=1e-5, rtol=1e-5)), "NPS probs do not sum to 1")
                            prob_checked = True
                        p_ch = prob[:, 1, :]  # P channel in NPS
                        require(bool(torch.isfinite(p_ch).all()), f"Nonfinite PhaseNet output in {k}")
                        pn_rest[k][lo:hi] = (7 + p_ch[:, 7:2994].argmax(dim=1)).cpu().numpy().astype(np.int16)
                        pn_full[k][lo:hi] = p_ch.argmax(dim=1).cpu().numpy().astype(np.int16)

            for k in pn_names:
                # k is e.g. Static_A_20261106 -> normalize to A_PhaseNet_static_s20261106
                regime, arm, seed = k.split("_")
                norm_key = f"{arm}_PhaseNet_{regime.lower()}_s{seed}"
                require(bool((pn_rest[k] >= 7).all() and (pn_rest[k] <= 2993).all()), f"Bad restricted pick in {k}")
                require(bool((pn_full[k] >= 0).all() and (pn_full[k] <= 3000).all()), f"Bad full pick in {k}")
                chunk_out[f"pick_R_{norm_key}"] = pn_rest[k][:m_len]
                chunk_out[f"pick_E_{norm_key}"] = pn_rest[k][m_len:]
                chunk_out[f"pickfull_R_{norm_key}"] = pn_full[k][:m_len]
                chunk_out[f"pickfull_E_{norm_key}"] = pn_full[k][m_len:]

            del raw_both
            t_pn = time.time() - tc_p0

            # Atomic chunk save
            tmp = cpath.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **chunk_out)
            tmp.replace(cpath)

            dt = time.time() - tc0
            elapsed = time.time() - t0
            eta = (elapsed / (cid + 1)) * (n_chunks - cid - 1)
            print(
                f"[stage2] Chunk {cid + 1:2d}/{n_chunks} ({m_len} rec): {dt:.1f}s "
                f"[io={t_io:.1f}s C={t_c:.1f}s Z={t_z:.1f}s TCN={t_tcn:.2f}s PN={t_pn:.1f}s] "
                f"elapsed={elapsed:.0f}s ETA={eta:.0f}s",
                flush=True,
            )

    # 6. Reassemble all chunks into exact window_manifest.parquet row order
    print("[stage2] Reassembling all chunks into window_predictions.parquet...", flush=True)
    sample_z = np.load(chunk_dir / "chunk_000.npz", allow_pickle=False)
    pred_cols = [k for k in sample_z.files if k != "orig_indices"]
    sample_z.close()

    assembled = {col: np.empty(n_rec, dtype=np.int16) for col in pred_cols}
    seen_mask = np.zeros(n_rec, dtype=bool)

    for cid in range(n_chunks):
        with np.load(chunk_dir / f"chunk_{cid:03d}.npz", allow_pickle=False) as z:
            oidx = z["orig_indices"].astype(np.int64)
            require(not bool(seen_mask[oidx].any()), f"Duplicate orig_index in chunk {cid}")
            seen_mask[oidx] = True
            for col in pred_cols:
                assembled[col][oidx] = z[col]
    require(bool(seen_mask.all()), "Missing records after chunk reassembly!")

    # Merge with manifest columns
    pred_df = mf.copy()
    for col in sorted(pred_cols):
        pred_df[col] = assembled[col]
        require(pred_df[col].notna().all(), f"NaN found in {col}")

    out_parquet = args.out_dir / "window_predictions.parquet"
    pred_df.to_parquet(out_parquet, index=False)

    receipt = {
        "schema": "crlbd-official-test-inference-receipt/1.0",
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "amp": False,
        "tf32": False,
        "records": int(n_rec),
        "windows_total": int(2 * n_rec),
        "tcn_models_count": len(tcn_names),
        "phasenet_models_count": len(pn_names),
        "total_frozen_checkpoints": len(tcn_names) + len(pn_names),
        "tcn_zip_sha256": sha256_file(args.tcn_zip),
        "seislm_model_sha256": wcore.MODEL_SHA,
        "phasenet_verified": phasenet_verified,
        "max_c_fp16_abs_err": float(max_c_fp16_err),
        "max_z_fp16_abs_err": float(max_z_fp16_err),
        "prediction_columns_count": len(pred_cols),
        "window_predictions_path": str(out_parquet),
        "window_predictions_bytes": int(out_parquet.stat().st_size),
        "window_predictions_sha256": sha256_file(out_parquet),
        "elapsed_s": round(time.time() - t0, 2),
    }
    receipt_path = args.out_dir / "inference_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[stage2] DONE in {receipt['elapsed_s']}s. Saved {out_parquet} ({receipt['window_predictions_bytes']} B)", flush=True)


if __name__ == "__main__":
    main()
