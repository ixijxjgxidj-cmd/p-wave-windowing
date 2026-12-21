"""Single-session symmetric 40-epoch TCN trainer for C (46), Z (240), and CZ (286).

Trains on sealed hpc CPU AVX2 caches (JEPA_ESIN_T3_20261217, strictly read-only),
scores EVERY epoch 1..40 on BOTH restricted_A (dev_select A) and expanded_B
(dev_select B; 8,302/8,306 starts differ), saves all 40 sealed checkpoints per run,
and performs exact reload + replay verification for both selected checkpoints.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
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
CPU_DIR = T3_ROOT / "tcn/cpu"
CACHE_DIR = CPU_DIR / "cache"
SCALER_PATH = Path("<HPC_HOME>/jepa_stage2_exp100_20261207/inputs/route_a/scalers/orig_28a4bf24bae4.npz")

SCALER_SHA = "28a4bf24bae42c0c3275412d3a7c06bf531d3320074392e57e52fd29572b5c00"
FRAME_SHA = "1c6385014b808f86292bc6e2c571f0717a2edb029a0b9f058ea4208a1f9e042e"
FROZEN_SHA = "f09807e845171eb6f16ebff29cb12edb6ee66d86c31eab24d9a0d9f7bc35660a"

sys.path.insert(0, str(DOMAIN_DIR))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
import task_c_colab_runner_r37_addendum as frozen  # noqa: E402

SEEDS = (20261106, 20261107, 20261108)
WIDTHS = {"C": 46, "Z": 240, "CZ": 286}
PARAM_COUNTS = {"C": 26369, "Z": 32577, "CZ": 34049}
BATCH = 64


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


def configure_runtime(threads: int, cores: list[int] | None = None) -> None:
    assert os.environ.get("SLURM_JOB_PARTITION") == "comp", "Science requires a SLURM comp allocation"
    if cores is not None:
        os.sched_setaffinity(0, set(cores))
        assert os.sched_getaffinity(0) == set(cores) and len(cores) == threads
    verify_file(Path(frozen.__file__), FROZEN_SHA)
    frozen.configure("cpu", threads)
    assert torch.get_num_threads() == threads
    assert torch.backends.cpu.get_cpu_capability() == "AVX2" and torch.backends.mkldnn.enabled
    assert not os.environ.get("MKL_CBWR") and not os.environ.get("EXP100_DISABLE_MKLDNN")


def get_scaler(variant: str) -> tuple[np.ndarray, np.ndarray]:
    verify_file(SCALER_PATH, SCALER_SHA)
    stats = frozen.read_scaler(SCALER_PATH)
    if variant == "C":
        return stats["c_mean"].astype(np.float32), stats["c_std"].astype(np.float32)
    if variant == "Z":
        return stats["z_mean"].astype(np.float32), stats["z_std"].astype(np.float32)
    if variant == "CZ":
        mean = np.r_[stats["c_mean"], stats["z_mean"]].astype(np.float32)
        std = np.r_[stats["c_std"], stats["z_std"]].astype(np.float32)
        return mean, std
    raise ValueError(f"Unsupported variant: {variant}")


def build_model(variant: str) -> nn.Module:
    width = WIDTHS[variant]
    model = frozen.TemporalReadout(width)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == PARAM_COUNTS[variant], f"{variant}: expected {PARAM_COUNTS[variant]} params, got {n_params}"
    return model


def build_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0001,
        foreach=False,
        fused=False,
        capturable=False,
    )


def build_exposure(frame: pd.DataFrame, arm: str) -> pd.DataFrame:
    rows = frame.loc[frame.role.eq("train")].copy()
    rows["source"] = arm
    rows["p_sample"] = rows[f"{arm}_p_sample"]
    assert len(rows) == 95921 and rows.record_id.nunique() == 95921 and rows.event_id.nunique() == 8350
    rows["window_start"] = rows.p_record_sample - rows.p_sample
    rows["event_weight"] = frozen.event_weights(rows.event_id.tolist())
    group_weights = rows.groupby("event_id").event_weight.sum().to_numpy()
    np.testing.assert_allclose(group_weights, len(rows) / 8350.0, rtol=2e-7, atol=0.0)
    return rows[["feature_row", "source", "record_id", "event_id", "p_sample", "window_start", "event_weight"]].reset_index(drop=True)


def event_mae_from_labels(event_ids: np.ndarray, p_samples: np.ndarray, picks: np.ndarray) -> float:
    err = np.abs(picks.astype(np.float64) - p_samples.astype(np.float64)) / 100.0
    return float(pd.DataFrame({"event_id": event_ids, "error": err}).groupby("event_id", sort=True).error.mean().mean())


class DualValStore:
    """Holds standardized FP32 features for train (arm), dev_select A (restricted), and dev_select B (expanded)."""

    def __init__(
        self,
        frame: pd.DataFrame,
        variant: str,
        arm: str,
        seal: dict,
        io_workers: int = 16,
        verify_shards: bool = False,
    ):
        self.variant = variant
        self.arm = arm
        self.width = WIDTHS[variant]
        self.plan = build_exposure(frame, arm)
        self.select_idx = np.flatnonzero(frame.role.eq("dev_select"))
        assert len(self.select_idx) == 8306

        select_rows = frame.iloc[self.select_idx]
        self.select_event_ids = select_rows.event_id.to_numpy()
        self.select_A_p = select_rows.A_p_sample.to_numpy(dtype=np.int64)
        self.select_B_p = select_rows.B_p_sample.to_numpy(dtype=np.int64)
        assert int(np.count_nonzero(select_rows.A_start.to_numpy() != select_rows.B_start.to_numpy())) == 8302
        assert np.all((self.select_A_p >= 300) & (self.select_A_p <= 2699))
        assert np.all((self.select_B_p >= 7) & (self.select_B_p <= 2993))

        self.targets = frozen.soft_targets(self.plan.p_sample.to_numpy())
        self.weights = torch.from_numpy(self.plan.event_weight.to_numpy(copy=True))

        mean, std = get_scaler(variant)
        n_train = len(self.plan)
        n_sel = len(self.select_idx)
        n_total = n_train + 2 * n_sel

        # Layout: [0 : n_train) -> train(arm); [n_train : n_train+n_sel) -> dev_select A; [n_train+n_sel : ) -> dev_select B
        data = np.empty((n_total, 250, self.width), dtype=np.float32)
        indices = np.r_[self.plan.feature_row.to_numpy(), self.select_idx, self.select_idx]
        tags = np.concatenate((
            np.full(n_train, arm),
            np.full(n_sel, "A"),
            np.full(n_sel, "B"),
        ))
        assert frame.iloc[indices[:n_train]].role.eq("train").all()
        assert frame.iloc[indices[n_train:]].role.eq("dev_select").all()
        assert not frame.iloc[indices].role.eq("dev_audit").any()

        channels = ("C",) if variant == "C" else ("Z",) if variant == "Z" else ("C", "Z")
        filled = np.zeros(n_total, dtype=bool)
        tasks = []
        for tag in ("A", "B"):
            slots = np.flatnonzero(tags == tag)
            if len(slots) == 0:
                continue
            rows = indices[slots]
            for number, item in enumerate(seal["shards"]):
                low, high = item["start"], item["end"]
                mask = (rows >= low) & (rows < high)
                if not mask.any():
                    continue
                destinations = slots[mask]
                assert not filled[destinations].any()
                filled[destinations] = True
                tasks.append((tag, number, item, destinations))
        assert filled.all()

        def _load_one(task: tuple) -> None:
            tag, number, item, destinations = task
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
                arr = np.load(fpath, mmap_mode="r", allow_pickle=False)
                assert arr.dtype == np.float16 and arr.shape == (high - low, 250, 46 if ch == "C" else 240)
                loaded.append(arr)
            for begin in range(0, len(destinations), 256):
                dest = destinations[begin : begin + 256]
                sources = indices[dest] - low
                if len(loaded) == 1:
                    raw = np.ascontiguousarray(loaded[0][sources])
                else:
                    raw = np.ascontiguousarray(np.concatenate([loaded[0][sources], loaded[1][sources]], axis=-1))
                batch = raw.astype(np.float32)
                batch -= mean
                batch /= std
                assert np.isfinite(batch).all()
                data[dest] = batch

        with ThreadPoolExecutor(max_workers=max(1, io_workers)) as ex:
            list(ex.map(_load_one, tasks))

        # Verify A vs B dev_select features differ on exactly 8,302 rows
        sel_a = data[n_train : n_train + n_sel]
        sel_b = data[n_train + n_sel :]
        differ_rows = int(np.count_nonzero(np.any(sel_a != sel_b, axis=(1, 2))))
        assert differ_rows == 8302, f"Expected 8302 differing dev_select rows between A and B, got {differ_rows}"

        self.features = torch.from_numpy(data[:n_train])
        self.select_A = torch.from_numpy(sel_a)
        self.select_B = torch.from_numpy(sel_b)

    def batch(self, rows: np.ndarray):
        idx = torch.from_numpy(rows)
        return self.features.index_select(0, idx), self.targets.index_select(0, idx), self.weights.index_select(0, idx)

    @torch.inference_mode()
    def score_both(self, model: nn.Module) -> tuple[float, float, str, str]:
        model.eval()
        picks_a = np.concatenate([frozen.pick_samples(model(chunk).squeeze(-1)) for chunk in self.select_A.split(64)])
        picks_b = np.concatenate([frozen.pick_samples(model(chunk).squeeze(-1)) for chunk in self.select_B.split(64)])
        mae_a = event_mae_from_labels(self.select_event_ids, self.select_A_p, picks_a)
        mae_b = event_mae_from_labels(self.select_event_ids, self.select_B_p, picks_b)
        return mae_a, mae_b, frozen.array_sha(picks_a.astype("<i8")), frozen.array_sha(picks_b.astype("<i8"))


def train_single_run(
    variant: str,
    arm: str,
    seed: int,
    out_root: Path,
    threads: int,
    epochs: int = 40,
    cores: list[int] | None = None,
    store: DualValStore | None = None,
    frame: pd.DataFrame | None = None,
    seal: dict | None = None,
) -> dict:
    configure_runtime(threads, cores)
    if seal is None:
        seal = read_json(CACHE_DIR / "complete_AB.json")
    assert seal["status"] == "SEALED" and seal["rows"] == 112206 and seal["C_files_identical"] == 220
    verify_file(LIVE_DIR / "frame.csv.gz", FRAME_SHA)
    assert seal["frame"] == FRAME_SHA

    if frame is None:
        frame = pd.read_csv(LIVE_DIR / "frame.csv.gz")

    name = f"{variant}_{arm}_{seed}"
    folder = out_root / "science" / name
    folder.mkdir(parents=True, exist_ok=True)
    job_id = os.environ.get("SLURM_JOB_ID", "local")

    if (folder / "selection.json").exists():
        print(f"SKIP_COMPLETE {name} already has selection.json", flush=True)
        return read_json(folder / "selection.json")

    context = dict(
        experiment="ESIN_TCN40_EXPVAL_20261221",
        variant=variant,
        arm=arm,
        seed=seed,
        width=WIDTHS[variant],
        params=PARAM_COUNTS[variant],
        epochs=epochs,
        batch=BATCH,
        threads=threads,
        scaler_sha256=SCALER_SHA,
        frame_sha256=FRAME_SHA,
        cache_seal_sha256=sha256_file(CACHE_DIR / "complete_AB.json"),
        frozen_sha256=FROZEN_SHA,
        script_sha256=sha256_file(Path(__file__)),
        platform=frozen.runtime(),
        selections=["restricted_A", "expanded_B"],
        old_eight_rule_bridge="FAIL",
        regenerated_Z="CPU A+B, trained from epoch 1 in single unified session",
    )

    t_start = time.time()
    if store is None:
        print(f"LOAD {name} threads={threads} job={job_id}", flush=True)
        store = DualValStore(frame, variant, arm, seal)
        print(f"READY {name} load_s={time.time() - t_start:.2f}", flush=True)
    else:
        assert store.variant == variant and store.arm == arm

    rng = frozen.seed_state(seed)
    model = build_model(variant)
    opt = build_optimizer(model)

    history: list[dict] = []
    best_a, best_epoch_a = math.inf, None
    best_b, best_epoch_b = math.inf, None

    checkpoints = sorted(folder.glob("epoch-*.pt.seal.json"))
    if checkpoints:
        last_ckpt_path = folder / checkpoints[-1].name.removesuffix(".seal.json")
        saved = frozen.load_checkpoint(last_ckpt_path)
        assert saved["context"] == context, f"Context mismatch on resume for {name}"
        model.load_state_dict(saved["head_state_dict"], strict=True)
        opt.load_state_dict(saved["optimizer_state_dict"])
        rng = frozen.rng_restore(saved, "cpu")
        history = saved["history"]
        best_a, best_epoch_a = saved["best_restricted_A"], saved["best_epoch_restricted_A"]
        best_b, best_epoch_b = saved["best_expanded_B"], saved["best_epoch_expanded_B"]
        assert len(checkpoints) == len(history)
        print(f"RESUMED {name} from epoch {len(history)}", flush=True)

    indices = store.plan.feature_row.to_numpy(dtype="<i8")
    inside = store.plan.p_sample.between(300, 2699).to_numpy()
    expected_interior = 95921 if arm == "A" else 77053
    assert len(indices) == 95921 and int(inside.sum()) == expected_interior

    for epoch in range(len(history) + 1, epochs + 1):
        t_ep = time.monotonic()
        order = rng.permutation(len(indices))
        np.testing.assert_array_equal(np.sort(order), np.arange(len(indices)))
        model.train()
        losses = []
        norms = []
        for low in range(0, len(order), BATCH):
            vals, tgts, wts = store.batch(order[low : low + BATCH])
            opt.zero_grad(set_to_none=True)
            logits = model(vals).squeeze(-1)
            loss = frozen.weighted_ce(logits, tgts, wts)
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=False)
            opt.step()
            losses.append(float(loss.detach()))
            norms.append(float(gnorm.detach()))
        assert all(math.isfinite(x) for x in losses) and all(math.isfinite(x) for x in norms)

        mae_a, mae_b, picks_a_sha, picks_b_sha = store.score_both(model)
        assert math.isfinite(mae_a) and math.isfinite(mae_b)
        if mae_a < best_a:
            best_a, best_epoch_a = mae_a, epoch
        if mae_b < best_b:
            best_b, best_epoch_b = mae_b, epoch

        train_ce = sum(val * min(BATCH, len(order) - idx * BATCH) for idx, val in enumerate(losses)) / len(order)
        ep_sec = time.monotonic() - t_ep
        row = dict(
            epoch=epoch,
            total=len(order),
            interior=int(inside[order].sum()),
            order_sha256=frozen.array_sha(order.astype("<i8")),
            feature_row_sha256=frozen.array_sha(indices[order]),
            steps=len(losses),
            train_ce=train_ce,
            select_event_equal_mae_s=mae_a,
            val_restricted_A_mae_s=mae_a,
            val_expanded_B_mae_s=mae_b,
            val_restricted_A_picks_sha256=picks_a_sha,
            val_expanded_B_picks_sha256=picks_b_sha,
            seconds=ep_sec,
            audit_accessed=0,
        )
        history.append(row)

        payload = dict(
            context=context,
            epoch=epoch,
            history=history,
            best_restricted_A=best_a,
            best_epoch_restricted_A=best_epoch_a,
            best_expanded_B=best_b,
            best_epoch_expanded_B=best_epoch_b,
            head_state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            optimizer_state_dict=frozen.cpu_tree(opt.state_dict()),
            **frozen.rng_capture(rng, "cpu"),
        )
        ckpt_path = folder / f"epoch-{epoch:03d}.pt"
        tmp_path = ckpt_path.with_name(ckpt_path.name + f".{job_id}.{os.getpid()}.tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(ckpt_path)
        save_json(ckpt_path.with_suffix(".pt.seal.json"), frozen.spec(ckpt_path))
        save_json(folder / "history.json", history)
        print(
            f"{name} ep={epoch:02d}/{epochs} train_ce={train_ce:.6f} "
            f"val_A={mae_a:.6f} (best={best_epoch_a}) val_B={mae_b:.6f} (best={best_epoch_b}) "
            f"sec={ep_sec:.2f}",
            flush=True,
        )

    assert len(history) == epochs
    scores_a = [r["val_restricted_A_mae_s"] for r in history]
    scores_b = [r["val_expanded_B_mae_s"] for r in history]
    assert int(np.argmin(scores_a)) + 1 == best_epoch_a and min(scores_a) == best_a
    assert int(np.argmin(scores_b)) + 1 == best_epoch_b and min(scores_b) == best_b

    # Legacy 2-budget diagnostic on the exact same trajectory (only when epochs == 40)
    two_budget_diag = None
    if epochs >= 20:
        b20_epoch = int(np.argmin(scores_a[:20])) + 1
        cands = sorted({b20_epoch, best_epoch_a})
        tb_best = min(cands, key=lambda ep: (scores_b[ep - 1], ep))
        two_budget_diag = dict(
            budget20_restricted_A_epoch=b20_epoch,
            budget40_restricted_A_epoch=best_epoch_a,
            candidates=cands,
            candidate_count=len(cands),
            two_budget_expanded_B_epoch=tb_best,
            two_budget_expanded_B_val_B_mae_s=scores_b[tb_best - 1],
            two_budget_changed=bool(tb_best != best_epoch_a),
        )

    # Exact reload + replay verification for BOTH restricted_A and expanded_B winners
    exports = {}
    for sel_name, sel_epoch, expected_a, expected_b in (
        ("restricted_A", best_epoch_a, scores_a[best_epoch_a - 1], scores_b[best_epoch_a - 1]),
        ("expanded_B", best_epoch_b, scores_a[best_epoch_b - 1], scores_b[best_epoch_b - 1]),
    ):
        ckpt_path = folder / f"epoch-{sel_epoch:03d}.pt"
        loaded = frozen.load_checkpoint(ckpt_path)
        model.load_state_dict(loaded["head_state_dict"], strict=True)
        rep_a, rep_b, sha_a, sha_b = store.score_both(model)
        assert rep_a == expected_a and rep_b == expected_b, f"Replay mismatch on {name} {sel_name}"
        assert sha_a == history[sel_epoch - 1]["val_restricted_A_picks_sha256"]
        assert sha_b == history[sel_epoch - 1]["val_expanded_B_picks_sha256"]
        exp_path = folder / f"selected_{sel_name}.npz"
        np.savez(exp_path, **{k: v.numpy() for k, v in loaded["head_state_dict"].items()})
        exports[sel_name] = dict(
            best_epoch=sel_epoch,
            val_restricted_A_mae_s=rep_a,
            val_expanded_B_mae_s=rep_b,
            checkpoint=frozen.spec(ckpt_path),
            export=frozen.spec(exp_path),
            replay_exact=True,
        )

    selection_doc = dict(
        name=name,
        context=context,
        restricted_A=exports["restricted_A"],
        expanded_B=exports["expanded_B"],
        epoch_changed=bool(best_epoch_a != best_epoch_b),
        two_budget_diagnostic=two_budget_diag,
        total_seconds=time.time() - t_start,
        all_epochs_saved=epochs,
        audit_accessed=0,
    )
    save_json(folder / "selection.json", selection_doc)
    print(
        f"DONE {name} restricted_A=ep{best_epoch_a}({best_a:.6f}) "
        f"expanded_B=ep{best_epoch_b}({best_b:.6f}) changed={best_epoch_a != best_epoch_b} "
        f"total_s={selection_doc['total_seconds']:.1f}",
        flush=True,
    )
    return selection_doc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--variant", choices=["C", "Z", "CZ"], required=True)
    parser.add_argument("--arm", choices=["A", "B"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--core-slot", type=int, default=-1, help="Optional 0/1/2 slot to pin 16 physical cores within a 48-core allocation")
    parser.add_argument("--verify-shards", action="store_true")
    args = parser.parse_args()

    cores = None
    if args.core_slot >= 0:
        avail = sorted(os.sched_getaffinity(0))
        start = args.core_slot * args.threads
        cores = avail[start : start + args.threads]
        assert len(cores) == args.threads, f"Cannot pin slot {args.core_slot} ({args.threads} threads) from {len(avail)} cores"

    configure_runtime(args.threads, cores)
    seal = read_json(CACHE_DIR / "complete_AB.json")
    verify_file(LIVE_DIR / "frame.csv.gz", FRAME_SHA)
    frame = pd.read_csv(LIVE_DIR / "frame.csv.gz")

    # Load DualValStore ONCE and reuse across all seeds for this (variant, arm)!
    t0 = time.time()
    print(f"GROUP_LOAD {args.variant}_{args.arm} seeds={args.seeds} threads={args.threads} slot={args.core_slot}", flush=True)
    store = DualValStore(frame, args.variant, args.arm, seal, io_workers=args.threads, verify_shards=args.verify_shards)
    print(f"GROUP_READY {args.variant}_{args.arm} load_s={time.time() - t0:.2f}", flush=True)

    for seed in args.seeds:
        train_single_run(
            variant=args.variant,
            arm=args.arm,
            seed=seed,
            out_root=args.out_root,
            threads=args.threads,
            epochs=args.epochs,
            cores=cores,
            store=store,
            frame=frame,
            seal=seal,
        )


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise
