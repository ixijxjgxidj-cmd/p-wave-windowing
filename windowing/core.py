"""Numerical routines from the frozen CRLBD paired-window implementation."""

from collections import Counter
import hashlib
from pathlib import Path
import random
import re

import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
import torch


WINDOW = 3001
RAW_TOKENS, TOKENS, HIDDEN, CDIM = 749, 250, 240, 41
COLD_START_SAMPLES = 400
COUNTS = {"train": 95921, "dev_select": 8306, "dev_audit": 7979}
SEEDS = (20261106, 20261107, 20261108)
DILATIONS = [1, 2, 4, 8, 16, 32, 64, 128]
DIMS = {"C": 46, "Z": 240, "CZ": 286}
PARAMS = {"C": 26369, "Z": 32577, "CZ": 34049}
REFERENCE_RE = re.compile(r"([^$]+)\$(\d+),:(\d+),:(\d+)")
MODEL_SHA = "327b726ed779bab9284dc6a9023d36fa1822a07c6a0a33ed6b25953f17599ce6"
MODEL_MANIFEST_SHA = "0a37870d2cebfa61b8a7d050d537c028d2bf428fc22770d31893cbbc4b9884f8"
COVARIATE_NAMES = ["relative_time", "relative_time_squared", "log_std_Z", "log_std_N", "log_std_E"] + [f"log_energy_{w}_samples_{c}" for w in (5, 21, 101) for c in "ZNE"]
WIDTHS = (10, 50, 200)
CAUSAL_PAIRS = ((10, 100), (50, 200))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def configure(device="cpu", threads=1):
    require(threads > 0, "threads must be positive")
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    if device.startswith("cuda"):
        require(torch.cuda.is_available(), "Requested CUDA runtime is unavailable")


def normalize_window(raw):
    """Exact d3_data population normalization, including FP64 intermediate."""
    raw = np.asarray(raw)
    require(raw.ndim == 2 and raw.shape[0] == 3 and raw.shape[1] > 0, "Expected three components")
    require(np.isfinite(raw).all(), "Nonfinite waveform")
    mean = raw.mean(axis=1, keepdims=True, dtype=np.float64)
    std = raw.std(axis=1, keepdims=True, ddof=0, dtype=np.float64)
    require((std > 0).all(), "Zero-variance component")
    return np.asarray((raw.astype(np.float64) - mean) / (std + 1e-10), dtype=np.float32)


def pool_three(values):
    values = np.asarray(values)
    require(values.ndim >= 2 and values.shape[-2] == RAW_TOKENS and values.dtype.kind == "f", "Expected floating 749 token axis")
    prefix = values[..., :747, :].reshape(*values.shape[:-2], 249, 3, values.shape[-1]).mean(axis=-2, dtype=values.dtype)
    tail = values[..., 747:749, :].mean(axis=-2, keepdims=True, dtype=values.dtype)
    return np.concatenate([prefix, tail], axis=-2)


def centres():
    original = 3 + 4 * np.arange(RAW_TOKENS, dtype=np.float64)
    pooled = pool_three(original[:, None])[:, 0]
    require(np.array_equal(pooled, np.r_[7 + 12 * np.arange(249), 2993]), "Pooled centre contract")
    return original, pooled


CENTRES = centres()[1].astype(np.int64)


def covariates(raw, grid):
    raw = np.asarray(raw, dtype=np.float64)
    require(raw.shape[0] == 3 and np.isfinite(raw).all(), "Expected finite ZNE waveform")
    x = raw - raw.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    require((std != 0).all(), "Zero-variance component")
    x = x / (std + 1e-10)
    t = 2 * grid / (raw.shape[-1] - 1) - 1
    parts = [t[:, None], t[:, None] ** 2, np.broadcast_to(np.log(std[:, 0] + 1e-10), (len(t), 3))]
    index = np.arange(raw.shape[-1])
    for width in (5, 21, 101):
        energy = np.log1p(uniform_filter1d(x * x, size=width, axis=-1, mode="reflect"))
        parts.append(np.stack([np.interp(grid, index, row) for row in energy], axis=-1))
    result = np.concatenate(parts, axis=1).astype("float32")
    require(result.shape == (len(grid), len(COVARIATE_NAMES)), "C14 contract mismatch")
    return result


def interval_mean(values, starts, ends):
    values = np.asarray(values, dtype=np.float64)
    starts = np.clip(np.asarray(starts, dtype=int), 0, values.shape[1])
    ends = np.clip(np.asarray(ends, dtype=int), 0, values.shape[1])
    require(not np.any(ends < starts), "Reversed interval")
    sums = np.concatenate([np.zeros((values.shape[0], 1)), np.cumsum(values, axis=1)], axis=1)
    return (sums[:, ends] - sums[:, starts]) / np.maximum(ends - starts, 1)[None, :]


def enhanced_covariates(raw, grid):
    raw = np.asarray(raw, dtype=np.float64)
    base = covariates(raw, grid)
    std = raw.std(axis=1, keepdims=True)
    require((std > 0).all(), "Zero-variance component")
    x = (raw - raw.mean(axis=1, keepdims=True)) / (std + 1e-10)
    power = x * x
    idx = np.asarray(grid, dtype=int)
    require(np.array_equal(idx, grid), "Integral token centres required")
    pieces = [base]
    for width in WIDTHS:
        before, after = interval_mean(power, idx - width, idx), interval_mean(power, idx, idx + width)
        pieces.append((np.log(after + 1e-6) - np.log(before + 1e-6)).T)
    for short, long in CAUSAL_PAIRS:
        sta, lta = interval_mean(power, idx - short + 1, idx + 1), interval_mean(power, idx - long + 1, idx + 1)
        pieces.append((np.log(sta + 1e-6) - np.log(lta + 1e-6)).T)
    amplitude = np.log(std[:, 0] + 1e-10)
    for start in (5, 8, 11):
        pieces.append(base[:, start:start + 3] * amplitude[None, :])
    pieces.append(base[:, 8:11] * base[:, 0:1])
    result = np.concatenate(pieces, axis=1).astype("float32")
    require(result.shape == (len(grid), 41) and np.isfinite(result).all(), "C41 contract mismatch")
    return result


def float16_with_error(values):
    """Exact d3_full_features conversion/check; never clips bad features."""
    values = np.asarray(values, dtype="<f4")
    require(values.size > 0 and np.isfinite(values).all() and np.max(np.abs(values)) <= np.finfo(np.float16).max, "Nonfinite or overflowing FP16 source")
    stored = values.astype("<f2")
    require(np.isfinite(stored).all(), "FP16 conversion nonfinite")
    error = stored.astype(np.float64) - values.astype(np.float64)
    relative = np.abs(error) / np.maximum(np.abs(values.astype(np.float64)), np.finfo(np.float16).tiny)
    result = {"count": int(error.size), "sum_squared_error": float(np.square(error).sum()),
              "max_absolute_error": float(np.max(np.abs(error))), "protected_max_relative_error": float(relative.max()),
              "rmse": float(np.sqrt(np.square(error).mean()))}
    require(result["protected_max_relative_error"] <= .00051, "Unexpected FP16 rounding error")
    return stored, result


def fit_scaler(cache, indices, batch=32):
    total = np.zeros(cache.shape[-1], dtype=np.float64)
    squares, count = total.copy(), 0
    for start in range(0, len(indices), batch):
        x = np.asarray(cache[indices[start:start + batch]], dtype=np.float64).reshape(-1, cache.shape[-1])
        total += x.sum(axis=0)
        squares += np.square(x).sum(axis=0)
        count += len(x)
    require(count > 0, "Empty training partition")
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
    return mean.astype("float32"), np.where(std > 1e-6, std, 1.).astype("float32")


def soft_targets(p_samples, grid=CENTRES, sigma_samples=10):
    require(sigma_samples > 0, "sigma must be positive")
    distance = (torch.tensor(np.asarray(grid), dtype=torch.float32)[None, :] - torch.tensor(np.asarray(p_samples), dtype=torch.float32)[:, None]) / sigma_samples
    return torch.softmax(-.5 * distance.square(), dim=-1)


def event_weights(event_ids):
    counts = Counter(map(str, event_ids))
    require(bool(counts), "Empty training events")
    return np.array([len(event_ids) / (len(counts) * counts[str(e)]) for e in event_ids], dtype=np.float32)


def weighted_ce(logits, targets, weights):
    return (-(targets * torch.log_softmax(logits, -1)).sum(-1) * weights).mean()


class ResidualDilatedBlock(torch.nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.conv = torch.nn.Conv1d(32, 32, 3, dilation=dilation, padding=dilation, bias=True)
        self.activation = torch.nn.GELU(approximate="none")

    def forward(self, x):
        return self.activation(x + self.conv(x))


class TemporalReadout(torch.nn.Module):
    """Matches source_candidate_v6 parameter names and forward semantics."""
    def __init__(self, input_dim):
        super().__init__()
        require(input_dim in (46, 240, 286), "Unregistered feature dimension")
        self.input_dim = input_dim
        self.input_projection = torch.nn.Conv1d(input_dim, 32, 1, bias=True)
        self.input_activation = torch.nn.GELU(approximate="none")
        self.blocks = torch.nn.ModuleList([ResidualDilatedBlock(d) for d in DILATIONS])
        self.output = torch.nn.Conv1d(32, 1, 1, bias=True)

    def forward(self, x):
        require(x.ndim == 3 and tuple(x.shape[1:]) == (250, self.input_dim), "Expected B250input")
        y = self.input_activation(self.input_projection(x.transpose(1, 2)))
        for block in self.blocks:
            y = block(y)
        return self.output(y).transpose(1, 2)


def crop_raw(raw, p_record_sample, target):
    require(raw.shape[0] == 3 and raw.ndim == 2, "Expected ZNE parent")
    require(float(p_record_sample).is_integer() and float(target).is_integer(), "Integer crop coordinates required")
    start = int(p_record_sample) - int(target)
    require(0 <= start and start + WINDOW <= raw.shape[1], "Crop would require synthetic padding")
    window = np.asarray(raw[:, start:start + WINDOW], dtype=np.float32)
    require(window.shape == (3, WINDOW) and np.isfinite(window).all(), "Invalid observed crop")
    return window


class HDFWindowReader:
    def __init__(self, metadata_path, hdf5_path, metadata_sha):
        require(sha256(metadata_path) == metadata_sha, "Trusted metadata hash changed")
        self.metadata = pd.read_csv(metadata_path, dtype={"trace_name": str, "source_id": str, "split": str}).set_index("trace_name", drop=False)
        require(self.metadata.index.is_unique, "Duplicate metadata IDs")
        self.path, self.handle = Path(hdf5_path), None

    def read(self, row):
        record = str(row["record_id"])
        require(record in self.metadata.index, "Unknown record denied")
        m = self.metadata.loc[record]
        require(m["split"] in ("train", "dev") and row["role"] in COUNTS, "Test waveform access denied")
        require(m["split"] == row["official_split"] and (row["role"] == "train") == (m["split"] == "train"), "Forged split denied")
        require(str(m.source_id) == str(row["event_id"]), "Forged event denied")
        reference = REFERENCE_RE.fullmatch(record)
        require(reference is not None, "Malformed trace_name")
        bucket, slot, components, ref_npts = reference.groups()
        require(float(m.trace_P_arrival_sample).is_integer() and float(m.trace_npts).is_integer(), "Invalid canonical coordinate")
        p, npts = int(m.trace_P_arrival_sample), int(m.trace_npts)
        require(p == row["p_record_sample"] and npts == row["record_npts"] and npts == int(ref_npts) and int(components) == 3, "Forged geometry denied")
        require(m.trace_component_order == "ZNE" and float(m.trace_sampling_rate_hz) == 100., "Canonical component/rate mismatch")
        start = row["window_start"]
        require(float(start).is_integer() and int(start) >= 0 and int(start) + WINDOW <= npts, "Crop would require synthetic padding")
        require(p - int(start) == row["p_sample"], "Forged P target")
        if self.handle is None:
            self.handle = h5py.File(self.path, "r")
            if "data_format/component_order" in self.handle:
                order = self.handle["data_format/component_order"][()]
                order = order.decode() if isinstance(order, bytes) else str(order)
                require(order == "ZNE", "HDF component order mismatch")
        ds = self.handle["data/" + bucket]
        require(ds.ndim == 3 and ds.shape[1] == 3 and 0 <= int(slot) < ds.shape[0] and npts <= ds.shape[2], "HDF dimension mismatch")
        raw = np.asarray(ds[int(slot), :3, int(start):int(start) + WINDOW], dtype=np.float32)
        require(raw.shape == (3, WINDOW) and np.isfinite(raw).all(), "Invalid observed waveform")
        return raw

    def close(self):
        if self.handle is not None:
            self.handle.close()


def read_scaler(path):
    with np.load(path, allow_pickle=False) as values:
        if {"z_mean", "z_std", "c_mean", "c_std"} <= set(values.files):
            out = {key: values[key].astype(np.float32) for key in ("z_mean", "z_std", "c_mean", "c_std")}
        else:
            # Exact original split C41/CF5 authority; no refit or extra precision.
            out = {"z_mean": values["z_mean"].astype(np.float32), "z_std": values["z_std"].astype(np.float32),
                   "c_mean": np.r_[values["c41_mean"], values["cf_mean"]].astype(np.float32),
                   "c_std": np.r_[values["c41_std"], values["cf_std"]].astype(np.float32)}
    for channel, dim in (("z", 240), ("c", 46)):
        require(out[channel + "_mean"].shape == out[channel + "_std"].shape == (dim,), "Scaler shape mismatch")
        require(np.isfinite(out[channel + "_mean"]).all() and np.isfinite(out[channel + "_std"]).all() and (out[channel + "_std"] > 0).all(), "Invalid scaler")
    return out


def pick_samples(logits):
    require(logits.dtype == torch.float32 and torch.isfinite(logits).all().item(), "Nonfinite/nonFP32 logits")
    return CENTRES[logits.argmax(-1).cpu().numpy()].astype(np.int64)


def event_mae(frame, indices, picks):
    rows = frame.iloc[indices]
    error = np.abs(picks - rows.p_sample.to_numpy(dtype=np.float64)) / 100.
    return float(pd.DataFrame({"event_id": rows.event_id.to_numpy(), "error": error}).groupby("event_id", sort=True).error.mean().mean())


def seed_state(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return np.random.default_rng(seed)
