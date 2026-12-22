"""Phase 2: Deterministic paired R/E lock-box manifest & integrity audit for official CRLBD v1.0.1 test split.

Strict lock-box discipline:
  - Reads ONLY official test records (split == 'test', role == 'official_test') for windowing.
  - Uses CRLBD_records.parquet (from esin-window-data.zip) to obtain the exact 91 training stations,
    the station-hash holdout flags, and the train/dev_select/dev_audit event & window intervals
    needed for overlap auditing.
  - Generates paired 1-to-1 Restricted (R: 12 equal 2s bins over [3, 27) s) and Expanded
    (E: uniform over [0.07, 29.93] s, samples [7, 2993]) windows with ZERO identical window starts.
  - Screens raw 30s (3, 3001) ZNE 100 Hz waveforms directly from waveforms.hdf5 for nonfinite
    samples or zero-variance channels; retains only records passing BOTH R and E screens.
  - Verifies zero earthquake overlap and zero extracted 30s window overlap with train/val/dev_audit,
    and logs any 120s parent-trace overlaps.
  - Writes window_manifest.parquet and integrity_report.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

WINDOW = 3001
SAMPLE_NS = 10_000_000
WINDOW_SPAN_NS = (WINDOW - 1) * SAMPLE_NS  # 30_000_000_000 ns
METADATA_SHA_EXPECTED = "91f0f622cd0508eef9d44ab2ec65e514d4d8583e8203f1ae49c171f82cbb94d1"
HDF_BYTES_EXPECTED = 32338608976
REF_RE = re.compile(r"([^$]+)\$(\d+),:(\d+),:(\d+)")
EXPANDED_RNG_SEED = 2026122201


def require(ok: bool, msg: str) -> None:
    if not bool(ok):
        raise RuntimeError(msg)


def hex_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def draw_hash(domain: str, *fields) -> int:
    return int(hex_digest(domain + "|" + json.dumps(fields, separators=(",", ":"))), 16)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_event_equal_weights(event_ids: pd.Series) -> np.ndarray:
    """Eq. (1): w_i = 1 / (E * R_e * W_{er}), with W_{er} = 1 per paired record."""
    ev = event_ids.astype(str)
    counts = ev.value_counts()
    n_events = len(counts)
    w = (1.0 / (n_events * ev.map(counts).to_numpy(dtype=np.float64))).astype(np.float64)
    require(abs(float(w.sum()) - 1.0) < 1e-12, f"Weights do not sum to 1: {w.sum():.17g}")
    return w


def count_interval_overlaps(
    test_df: pd.DataFrame,
    ref_df: pd.DataFrame,
    test_start_col: str,
    test_end_col: str,
    ref_start_col: str,
    ref_end_col: str,
) -> dict:
    """Count (test_row, ref_row) pairs on the same station with overlapping [start, end] intervals."""
    overlap_pairs = 0
    test_rows_overlapping = 0
    ref_rows_overlapping: set[int] = set()
    examples: list[dict] = []

    ref_by_st = {st: grp for st, grp in ref_df.groupby("station_id", sort=False)}
    for st, tgrp in test_df.groupby("station_id", sort=False):
        rgrp = ref_by_st.get(st)
        if rgrp is None or len(rgrp) == 0:
            continue
        ts = tgrp[test_start_col].to_numpy(np.int64)
        te = tgrp[test_end_col].to_numpy(np.int64)
        trec = tgrp["record_id"].astype(str).to_numpy()
        tev = tgrp["event_id"].astype(str).to_numpy()

        rs = rgrp[ref_start_col].to_numpy(np.int64)
        re_ = rgrp[ref_end_col].to_numpy(np.int64)
        rrec = rgrp["record_id"].astype(str).to_numpy()
        rrole = rgrp["role"].astype(str).to_numpy()
        ridx = rgrp.index.to_numpy(np.int64)

        order = np.argsort(rs, kind="mergesort")
        rs_s = rs[order]
        re_s = re_[order]
        # Prefix max of end times so binary search finds all potential overlaps
        re_pmax = np.maximum.accumulate(re_s)

        for i in range(len(ts)):
            s0, e0 = int(ts[i]), int(te[i])
            # Candidates have rs_s <= e0
            hi = int(np.searchsorted(rs_s, e0, side="right"))
            if hi == 0 or re_pmax[hi - 1] < s0:
                continue
            # Scan backwards from hi-1 while re_pmax >= s0
            hit = False
            j = hi - 1
            while j >= 0 and re_pmax[j] >= s0:
                if re_s[j] >= s0:
                    orig_j = int(order[j])
                    overlap_pairs += 1
                    hit = True
                    ref_rows_overlapping.add(int(ridx[orig_j]))
                    if len(examples) < 10:
                        examples.append({
                            "station_id": str(st),
                            "test_record_id": str(trec[i]),
                            "test_event_id": str(tev[i]),
                            "ref_record_id": str(rrec[orig_j]),
                            "ref_role": str(rrole[orig_j]),
                            "overlap_s": round(min(e0, int(re_s[j])) / 1e9 - max(s0, int(rs_s[j])) / 1e9, 4),
                        })
                j -= 1
            if hit:
                test_rows_overlapping += 1

    return {
        "overlap_pairs": int(overlap_pairs),
        "test_rows_overlapping": int(test_rows_overlapping),
        "ref_rows_overlapping": int(len(ref_rows_overlapping)),
        "examples": examples,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--crlbd-records", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--waveforms", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify raw CRLBD v1.0.1 identity
    meta_sha = sha256_file(args.metadata)
    require(meta_sha == METADATA_SHA_EXPECTED, f"metadata.csv SHA mismatch: {meta_sha}")
    hdf_bytes = args.waveforms.stat().st_size
    require(hdf_bytes == HDF_BYTES_EXPECTED, f"waveforms.hdf5 size mismatch: {hdf_bytes}")
    print(f"[stage1] Verified metadata.csv SHA={meta_sha[:16]}... and waveforms.hdf5 bytes={hdf_bytes}", flush=True)

    # 2. Load frozen CRLBD_records.parquet and raw metadata.csv
    rec = pd.read_parquet(args.crlbd_records)
    require(len(rec) == 224573 and rec["record_id"].is_unique, "Unexpected CRLBD_records.parquet")

    train_stations = set(rec.loc[rec["role"] == "train", "station_id"].astype(str))
    train_val_stations = set(rec.loc[rec["role"].isin(["train", "dev_select"]), "station_id"].astype(str))
    require(len(train_stations) == 91, f"Expected 91 training stations, got {len(train_stations)}")

    test_rec = rec.loc[rec["role"] == "official_test"].copy().reset_index(drop=True)
    require(len(test_rec) == 67727, f"Expected 67,727 official test records, got {len(test_rec)}")
    require(test_rec["event_id"].nunique() == 4176, f"Expected 4,176 test events, got {test_rec['event_id'].nunique()}")
    require(test_rec["A_start"].isna().all() and test_rec["B_start"].isna().all(), "Official test crops must be untouched/null")

    # Verify station hash holdout formula matches CRLBD_records.parquet exactly
    recomputed_held = test_rec["station_id"].astype(str).map(
        lambda s: int(hex_digest("D3|station|" + s)[:16], 16) % 5 == 0
    )
    require(np.array_equal(recomputed_held.to_numpy(bool), test_rec["station_heldout"].to_numpy(bool)),
            "Station hash holdout mismatch")

    meta = pd.read_csv(
        args.metadata,
        usecols=[
            "trace_name", "source_id", "split", "trace_P_arrival_sample",
            "trace_S_arrival_sample", "trace_npts", "trace_component_order",
            "trace_sampling_rate_hz",
        ],
        low_memory=False,
    )
    meta_test = meta.loc[meta["split"] == "test"].copy()
    require(len(meta_test) == len(test_rec), f"metadata test rows ({len(meta_test)}) != CRLBD_records ({len(test_rec)})")
    m_aligned = meta_test.set_index("trace_name").reindex(test_rec["record_id"])
    require(m_aligned["source_id"].notna().all(), "Missing test record_id in metadata.csv")
    require(np.array_equal(m_aligned["source_id"].astype(str).to_numpy(), test_rec["event_id"].astype(str).to_numpy()),
            "Event ID mismatch between metadata.csv and CRLBD_records.parquet")
    require(np.array_equal(m_aligned["trace_P_arrival_sample"].to_numpy(np.int64), test_rec["p_record_sample"].to_numpy(np.int64)),
            "P sample mismatch between metadata.csv and CRLBD_records.parquet")
    require(np.array_equal(m_aligned["trace_npts"].to_numpy(np.int64), test_rec["record_npts"].to_numpy(np.int64)),
            "npts mismatch between metadata.csv and CRLBD_records.parquet")
    require(m_aligned["trace_component_order"].eq("ZNE").all(), "Non-ZNE channel order found in test")
    require(m_aligned["trace_sampling_rate_hz"].eq(100).all(), "Non-100Hz sampling rate found in test")
    print(f"[stage1] Verified 1-to-1 metadata parity on all {len(test_rec)} official test records (ZNE, 100 Hz)", flush=True)

    # 3. Deterministic paired 1-to-1 R & E window placement (ZERO identical starts)
    n_total = len(test_rec)
    p_rec = test_rec["p_record_sample"].to_numpy(np.int64)
    npts = test_rec["record_npts"].to_numpy(np.int64)
    trace_start_ns = test_rec["trace_start_ns"].to_numpy(np.int64)
    ref_p_ns = test_rec["reference_P_ns"].to_numpy(np.int64)
    require(np.array_equal(trace_start_ns + p_rec * SAMPLE_NS, ref_p_ns),
            "trace_start_ns + p_record_sample * 10ms != reference_P_ns")

    # Restricted (R): 12 equal 2s bins over [3, 27) s -> samples [300, 2699]
    p_R = np.empty(n_total, dtype=np.int64)
    r_bin = np.empty(n_total, dtype=np.int64)
    rows_for_r = list(test_rec[["event_id", "record_id"]].itertuples(name=None))
    rows_for_r.sort(key=lambda row: draw_hash("D3|position-order", 20261105, "test", False, row[1], row[2]))
    for rank, (idx, ev_id, rec_id) in enumerate(rows_for_r):
        b = rank % 12
        val = draw_hash("D3|p-within-bin", 20261105, "test", ev_id, rec_id, b)
        p_R[idx] = 300 + 200 * b + (val % 200)
        r_bin[idx] = b

    # Expanded (E): uniform over [7, 2993] inclusive, enforcing p_E != p_R (zero identical starts)
    p_E = np.empty(n_total, dtype=np.int64)
    rng = np.random.Generator(np.random.PCG64(EXPANDED_RNG_SEED))
    rec_order = test_rec["record_id"].argsort(kind="mergesort").to_numpy()
    initial_draws = rng.integers(7, 2994, size=n_total, dtype=np.int64)
    p_E[rec_order] = initial_draws
    collisions = 0
    for idx in rec_order:
        if p_E[idx] == p_R[idx]:
            collisions += 1
            while True:
                cand = int(rng.integers(7, 2994))
                if cand != int(p_R[idx]):
                    p_E[idx] = cand
                    break

    start_R = p_rec - p_R
    start_E = p_rec - p_E
    require(bool((start_R != start_E).all()), "Identical R and E start found!")
    require(bool((p_R >= 300).all() and (p_R < 2700).all()), "R p_sample out of [300, 2699]")
    require(bool((p_E >= 7).all() and (p_E <= 2993).all()), "E p_sample out of [7, 2993]")
    require(bool((start_R >= 0).all() and (start_R + WINDOW <= npts).all()), "R window needs padding/clipping")
    require(bool((start_E >= 0).all() and (start_E + WINDOW <= npts).all()), "E window needs padding/clipping")
    print(f"[stage1] Generated paired R/E crops: {n_total} pairs, {collisions} initial R==E collisions redrawn, 0 identical starts", flush=True)

    # 4. Screen raw waveforms from waveforms.hdf5 (grouped by HDF5 bucket for fast sequential I/O)
    buckets: dict[str, list[tuple[int, int, int, int]]] = {}
    for idx, rid in enumerate(test_rec["record_id"].astype(str).tolist()):
        m = REF_RE.fullmatch(rid)
        require(m is not None, f"Unexpected record_id format: {rid}")
        bname, row_i, ch, length = m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
        require(ch == 3 and length == int(npts[idx]), f"Shape mismatch in record_id {rid}")
        buckets.setdefault(bname, []).append((row_i, idx, int(start_R[idx]), int(start_E[idx])))

    nonfinite_R = np.zeros(n_total, dtype=bool)
    nonfinite_E = np.zeros(n_total, dtype=bool)
    zerovar_R = np.zeros(n_total, dtype=bool)
    zerovar_E = np.zeros(n_total, dtype=bool)

    with h5py.File(args.waveforms, "r") as hf:
        data_grp = hf["data"]
        for b_idx, (bname, items) in enumerate(sorted(buckets.items())):
            items.sort(key=lambda x: x[0])
            ds = data_grp[bname]
            # Read in chunks of rows if contiguous or direct slice per item
            for row_i, idx, sR, sE in items:
                trace = np.asarray(ds[row_i], dtype=np.float32)  # (3, 12000)
                wR = trace[:, sR : sR + WINDOW]
                wE = trace[:, sE : sE + WINDOW]
                if not np.isfinite(wR).all():
                    nonfinite_R[idx] = True
                elif not (np.ptp(wR, axis=1) > 0).all():
                    zerovar_R[idx] = True
                if not np.isfinite(wE).all():
                    nonfinite_E[idx] = True
                elif not (np.ptp(wE, axis=1) > 0).all():
                    zerovar_E[idx] = True
            if (b_idx + 1) % 20 == 0 or (b_idx + 1) == len(buckets):
                print(f"[stage1] Screened HDF5 bucket {b_idx + 1}/{len(buckets)} ({time.time() - t0:.1f}s)", flush=True)

    excluded = nonfinite_R | nonfinite_E | zerovar_R | zerovar_E
    eligible_mask = ~excluded
    n_elig = int(eligible_mask.sum())
    print(
        f"[stage1] Screening complete: total={n_total}, eligible={n_elig}, excluded={int(excluded.sum())} "
        f"(nonfinite_R={int(nonfinite_R.sum())}, nonfinite_E={int(nonfinite_E.sum())}, "
        f"zerovar_R={int(zerovar_R.sum())}, zerovar_E={int(zerovar_E.sum())})",
        flush=True,
    )

    # 5. Build clean manifest for eligible paired records
    mf = test_rec.loc[eligible_mask, [
        "dataset", "record_id", "event_id", "station_id", "split",
        "p_record_sample", "record_npts", "station_heldout",
        "channel_signature", "trace_start_ns", "reference_P_ns", "role",
    ]].copy().reset_index(drop=True)

    mf["window_id_R"] = ["official_test_R|" + r for r in mf["record_id"].astype(str)]
    mf["window_id_E"] = ["official_test_E|" + r for r in mf["record_id"].astype(str)]
    mf["R_start"] = start_R[eligible_mask]
    mf["R_p_sample"] = p_R[eligible_mask]
    mf["E_start"] = start_E[eligible_mask]
    mf["E_p_sample"] = p_E[eligible_mask]
    mf["core_start_ns_R"] = mf["trace_start_ns"].to_numpy(np.int64) + mf["R_start"].to_numpy(np.int64) * SAMPLE_NS
    mf["core_start_ns_E"] = mf["trace_start_ns"].to_numpy(np.int64) + mf["E_start"].to_numpy(np.int64) * SAMPLE_NS
    mf["p_rel_ns_R"] = mf["reference_P_ns"].to_numpy(np.int64) - mf["core_start_ns_R"].to_numpy(np.int64)
    mf["p_rel_ns_E"] = mf["reference_P_ns"].to_numpy(np.int64) - mf["core_start_ns_E"].to_numpy(np.int64)
    require(np.array_equal(mf["p_rel_ns_R"].to_numpy(np.int64), mf["R_p_sample"].to_numpy(np.int64) * SAMPLE_NS), "R ns mismatch")
    require(np.array_equal(mf["p_rel_ns_E"].to_numpy(np.int64), mf["E_p_sample"].to_numpy(np.int64) * SAMPLE_NS), "E ns mismatch")
    mf["p_rel_s_R"] = mf["p_rel_ns_R"].to_numpy(np.float64) / 1e9
    mf["p_rel_s_E"] = mf["p_rel_ns_E"].to_numpy(np.float64) / 1e9

    mf["r_bin"] = r_bin[eligible_mask]
    e_p = mf["E_p_sample"].to_numpy(np.int64)
    mf["expanded_segment"] = np.where(e_p < 300, "leading", np.where(e_p < 2700, "interior", "trailing"))
    mf["e_bin"] = np.where((e_p >= 300) & (e_p < 2700), (e_p - 300) // 200, -1).astype(np.int64)

    mf["station_seen_in_train"] = mf["station_id"].astype(str).isin(train_stations)
    mf["station_seen_in_train_or_val"] = mf["station_id"].astype(str).isin(train_val_stations)

    # Hierarchical Eq. (1) weights per stratum
    mf["weight_all"] = compute_event_equal_weights(mf["event_id"])
    for col, mask in [
        ("weight_seen", mf["station_seen_in_train"].to_numpy(bool)),
        ("weight_unseen", ~mf["station_seen_in_train"].to_numpy(bool)),
        ("weight_heldout_false", ~mf["station_heldout"].to_numpy(bool)),
        ("weight_heldout_true", mf["station_heldout"].to_numpy(bool)),
    ]:
        w = np.zeros(len(mf), dtype=np.float64)
        w[mask] = compute_event_equal_weights(mf.loc[mask, "event_id"])
        mf[col] = w

    # 6. Overlap integrity checks against train/dev_select/dev_audit (and all non-test)
    used_roles = ["train", "dev_select", "dev_audit"]
    ref_used = rec.loc[rec["role"].isin(used_roles)].copy()
    ref_all_nontest = rec.loc[rec["role"] != "official_test"].copy()

    shared_events_used = len(set(mf["event_id"]) & set(ref_used["event_id"]))
    shared_events_all_nontest = len(set(mf["event_id"]) & set(ref_all_nontest["event_id"]))
    shared_records_all_nontest = len(set(mf["record_id"]) & set(ref_all_nontest["record_id"]))
    require(shared_events_used == 0 and shared_events_all_nontest == 0,
            f"Earthquake overlap detected: used={shared_events_used}, all={shared_events_all_nontest}")
    require(shared_records_all_nontest == 0, f"Record ID overlap detected: {shared_records_all_nontest}")

    # Extracted 30s window intervals in train/dev_select/dev_audit (both A and B windows where used)
    ref_win_rows = []
    for arm in ("A", "B"):
        sub = ref_used.loc[ref_used[f"{arm}_start"].notna(), ["record_id", "event_id", "station_id", "role", "trace_start_ns", f"{arm}_start"]].copy()
        sub["win_start_ns"] = sub["trace_start_ns"].to_numpy(np.int64) + sub[f"{arm}_start"].to_numpy(np.int64) * SAMPLE_NS
        sub["win_end_ns"] = sub["win_start_ns"] + WINDOW_SPAN_NS
        ref_win_rows.append(sub[["record_id", "event_id", "station_id", "role", "win_start_ns", "win_end_ns"]])
    ref_windows_df = pd.concat(ref_win_rows, ignore_index=True)

    mf_check = mf[["record_id", "event_id", "station_id", "trace_start_ns", "record_npts", "core_start_ns_R", "core_start_ns_E"]].copy()
    mf_check["end_ns_R"] = mf_check["core_start_ns_R"] + WINDOW_SPAN_NS
    mf_check["end_ns_E"] = mf_check["core_start_ns_E"] + WINDOW_SPAN_NS
    mf_check["parent_end_ns"] = mf_check["trace_start_ns"] + mf_check["record_npts"] * SAMPLE_NS

    win_overlap_R = count_interval_overlaps(mf_check, ref_windows_df, "core_start_ns_R", "end_ns_R", "win_start_ns", "win_end_ns")
    win_overlap_E = count_interval_overlaps(mf_check, ref_windows_df, "core_start_ns_E", "end_ns_E", "win_start_ns", "win_end_ns")
    require(win_overlap_R["overlap_pairs"] == 0 and win_overlap_E["overlap_pairs"] == 0,
            f"30s extracted window overlap detected! R={win_overlap_R}, E={win_overlap_E}")

    # 120s parent-trace overlaps (logged, not an error unless 30s windows overlap)
    ref_used_p = ref_used[["record_id", "event_id", "station_id", "role", "trace_start_ns", "record_npts"]].copy()
    ref_used_p["parent_end_ns"] = ref_used_p["trace_start_ns"] + ref_used_p["record_npts"] * SAMPLE_NS
    parent_overlap_used = count_interval_overlaps(mf_check, ref_used_p, "trace_start_ns", "parent_end_ns", "trace_start_ns", "parent_end_ns")

    ref_all_p = ref_all_nontest[["record_id", "event_id", "station_id", "role", "trace_start_ns", "record_npts"]].copy()
    ref_all_p["parent_end_ns"] = ref_all_p["trace_start_ns"] + ref_all_p["record_npts"] * SAMPLE_NS
    parent_overlap_all = count_interval_overlaps(mf_check, ref_all_p, "trace_start_ns", "parent_end_ns", "trace_start_ns", "parent_end_ns")

    # Save manifest
    manifest_path = args.out_dir / "window_manifest.parquet"
    mf.to_parquet(manifest_path, index=False)

    # Summary stats per stratum
    def stratum_counts(sub: pd.DataFrame) -> dict:
        seg = sub["expanded_segment"].value_counts().to_dict()
        return {
            "records": int(len(sub)),
            "events": int(sub["event_id"].nunique()),
            "stations": int(sub["station_id"].nunique()),
            "expanded_leading": int(seg.get("leading", 0)),
            "expanded_interior": int(seg.get("interior", 0)),
            "expanded_trailing": int(seg.get("trailing", 0)),
        }

    report = {
        "schema": "crlbd-official-test-integrity-report/1.0",
        "dataset": "CRLBD v1.0.1",
        "split": "official_test",
        "raw_identity": {
            "metadata_sha256": meta_sha,
            "waveforms_bytes": int(hdf_bytes),
            "component_order": "ZNE",
            "sampling_rate_hz": 100,
            "window_samples": WINDOW,
            "padding_or_clipping": False,
        },
        "windowing_protocol": {
            "restricted_rule": "12 equal 2s bins over [3, 27) s (samples [300, 2699]), deterministic SHA-256 rank%12 hash matching windows.py",
            "expanded_rule": "Uniform over [0.07, 29.93] s (samples [7, 2993]), PCG64(2026122201) on sorted record_id, redraw on p_E==p_R",
            "initial_R_eq_E_collisions_redrawn": int(collisions),
            "identical_R_E_starts_final": int((mf["R_start"] == mf["E_start"]).sum()),
            "restricted_bin_counts": {str(int(k)): int(v) for k, v in mf["r_bin"].value_counts().sort_index().items()},
        },
        "screening": {
            "total_official_test_records": int(n_total),
            "excluded_total": int(excluded.sum()),
            "excluded_nonfinite_R": int(nonfinite_R.sum()),
            "excluded_nonfinite_E": int(nonfinite_E.sum()),
            "excluded_zerovar_R": int(zerovar_R.sum()),
            "excluded_zerovar_E": int(zerovar_E.sum()),
            "excluded_seen_in_train": int((excluded & test_rec["station_id"].astype(str).isin(train_stations).to_numpy(bool)).sum()),
            "excluded_unseen_in_train": int((excluded & (~test_rec["station_id"].astype(str).isin(train_stations).to_numpy(bool))).sum()),
            "eligible_paired_records": int(n_elig),
        },
        "strata": {
            "all": stratum_counts(mf),
            "seen_stations": stratum_counts(mf.loc[mf["station_seen_in_train"]]),
            "unseen_stations": stratum_counts(mf.loc[~mf["station_seen_in_train"]]),
            "station_heldout_false": stratum_counts(mf.loc[~mf["station_heldout"]]),
            "station_heldout_true": stratum_counts(mf.loc[mf["station_heldout"]]),
            "train_station_count_reference": len(train_stations),
            "train_or_val_station_count_reference": len(train_val_stations),
        },
        "overlap_audit": {
            "shared_earthquakes_with_train_val_dev": int(shared_events_used),
            "shared_earthquakes_with_all_nontest": int(shared_events_all_nontest),
            "shared_record_ids_with_all_nontest": int(shared_records_all_nontest),
            "extracted_30s_window_overlap_R_with_train_val_dev": win_overlap_R,
            "extracted_30s_window_overlap_E_with_train_val_dev": win_overlap_E,
            "parent_120s_trace_overlap_with_train_val_dev": parent_overlap_used,
            "parent_120s_trace_overlap_with_all_nontest": parent_overlap_all,
        },
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "elapsed_s": round(time.time() - t0, 2),
    }

    report_path = args.out_dir / "integrity_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[stage1] DONE in {report['elapsed_s']}s. Report: {report_path}", flush=True)
    print(json.dumps({
        "screening": report["screening"],
        "strata": report["strata"],
        "overlap_summary": {
            "shared_events": shared_events_all_nontest,
            "30s_overlap_R": win_overlap_R["overlap_pairs"],
            "30s_overlap_E": win_overlap_E["overlap_pairs"],
            "120s_parent_overlap_train_val_dev": parent_overlap_used["overlap_pairs"],
        },
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
