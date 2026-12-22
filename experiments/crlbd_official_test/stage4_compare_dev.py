"""Build side-by-side comparison table: Held-out Dev (7,979 records) vs Official CRLBD v1.0.1 Test
(all, seen_stations, unseen_stations, station_heldout_true) for the 5 primary 40-epoch models.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

PRIMARY_5 = ["C40", "CZ40", "Z40", "PhaseNet_static", "PhaseNet_dynamic"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-summary", type=Path, required=True)
    parser.add_argument("--dev-e10-dir", type=Path, required=True)
    parser.add_argument("--out-csv", type=Path, required=True)
    args = parser.parse_args()

    test_df = pd.read_csv(args.test_summary)
    dev_decomp = pd.read_csv(args.dev_e10_dir / "E10_full_record_additive_decomposition.csv")
    dev_int = pd.read_csv(args.dev_e10_dir / "E10_matched_interior_results.csv")
    dev_std = pd.read_csv(args.dev_e10_dir / "E10_position_standardized_results.csv")
    dev_edge = pd.read_csv(args.dev_e10_dir / "E10_matched_edge_results.csv")

    rows = []
    # 1. Held-out Dev (7,979) rows
    for m in PRIMARY_5:
        d = dev_decomp[(dev_decomp.model == m) & (dev_decomp.seed == "pooled")].iloc[0]
        di = dev_int[(dev_int.model == m) & (dev_int.seed == "pooled")].iloc[0]
        ds = dev_std[(dev_std.model == m) & (dev_std.seed == "pooled") & (dev_std.scheme == "uniform_12bin")].iloc[0]
        de = dev_edge[(dev_edge.model == m) & (dev_edge.seed == "pooled") & (dev_edge.subset == "edge")].iloc[0]
        rows.append({
            "split_stratum": "held_out_dev_7979",
            "model": m,
            "records": int(d["records"]),
            "events": int(d["events"]),
            "stations": int(d["stations"]),
            "Delta_R_s": float(d["Delta_R_all_s"]),
            "Delta_E_s": float(d["Delta_E_all_s"]),
            "I_all_s": float(d["I_all_s"]),
            "I_all_ci_low": float(d["I_all_ci_low_s"]),
            "I_all_ci_high": float(d["I_all_ci_high_s"]),
            "H_L_s": float(d["H_L_s"]),
            "H_I_s": float(d["H_I_s"]),
            "H_T_s": float(d["H_T_s"]),
            "H_edge_s": float(d["H_edge_s"]),
            "share_edge_pct": 100.0 * float(d["share_edge"]),
            "share_edge_ci_low": 100.0 * float(d["share_edge_ci_low"]),
            "share_edge_ci_high": 100.0 * float(d["share_edge_ci_high"]),
            "I_interior_s": float(di["I_interior_s"]),
            "I_interior_std12_uni_s": float(ds["I_standardized_s"]),
            "I_edge_s": float(de["I_rule_s"]),
            "ranking_reversed": bool(d["Delta_R_all_s"] > 0 and d["Delta_E_all_s"] < 0),
        })

    # 2. Official Test strata rows
    for stratum in ("all", "seen_stations", "unseen_stations", "station_heldout_false", "station_heldout_true"):
        for m in PRIMARY_5:
            t = test_df[(test_df.stratum == stratum) & (test_df.model == m) & (test_df.seed == "pooled")].iloc[0]
            rows.append({
                "split_stratum": f"official_test_{stratum}",
                "model": m,
                "records": int(t["records"]),
                "events": int(t["events"]),
                "stations": int(t["stations"]),
                "Delta_R_s": float(t["Delta_R_s"]),
                "Delta_E_s": float(t["Delta_E_s"]),
                "I_all_s": float(t["I_all_s"]),
                "I_all_ci_low": float(t["I_all_ci_low"]),
                "I_all_ci_high": float(t["I_all_ci_high"]),
                "H_L_s": float(t["H_L_s"]),
                "H_I_s": float(t["H_I_s"]),
                "H_T_s": float(t["H_T_s"]),
                "H_edge_s": float(t["H_edge_s"]),
                "share_edge_pct": float(t["share_edge_pct"]),
                "share_edge_ci_low": float(t["share_edge_pct_ci_low"]),
                "share_edge_ci_high": float(t["share_edge_pct_ci_high"]),
                "I_interior_s": float(t["I_interior_s"]),
                "I_interior_std12_uni_s": float(t["I_interior_std12_uni_s"]),
                "I_edge_s": float(t["I_edge_s"]),
                "ranking_reversed": bool(t["ranking_reversed"]),
            })

    out_df = pd.DataFrame(rows)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out_csv, index=False)
    print(f"Saved {args.out_csv} ({len(out_df)} rows)", flush=True)


if __name__ == "__main__":
    main()
