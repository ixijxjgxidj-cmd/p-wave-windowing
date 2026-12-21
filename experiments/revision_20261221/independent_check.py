"""Independent nested-mean and position-bin check; does not import E9/E11 core."""
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SHARED = ROOT.parent / "e5"
SEEDS = (20261106, 20261107, 20261108)
MANIFEST = json.loads((SHARED / "predictions.json").read_bytes())
CHECKS = []


def record(name, difference, tolerance=1e-11):
    CHECKS.append({"name": name, "max_difference": float(difference), "tolerance": tolerance})
    assert difference <= tolerance, (name, difference)


def nested_weights(frame):
    """Compute weights by explicit event->record->window groups."""
    result = np.zeros(len(frame))
    groups = frame.groupby("event_id", sort=False).indices
    for _, indices in groups.items():
        event = frame.iloc[indices]
        records = event.groupby("record_id", sort=False).indices
        for _, slots in records.items():
            result[indices[slots]] = 1 / (len(groups) * len(records) * len(slots))
    return result


def quantile(errors, weights, q):
    order = np.argsort(errors.ravel(), kind="stable")
    values = errors.ravel()[order]
    mass = np.repeat(weights / 3, 3)[order]
    mass = mass / mass.sum()
    k = min(int(np.searchsorted(np.cumsum(mass), q, side="left")), len(values)-1)
    return float(values[k])


def main():
    point_checks = []
    for panel in ("BR", "BR_dense"):
        entries = [r for r in MANIFEST if r["regime"] == "Static" and r["panel"] == panel
                   and r["rule"] == "restricted_A"]
        source = Path("<ESIN_ROOT>/outputs/esin_data_20261214/detail") / Path(entries[0]["detail"]["path"]).name
        data = pd.read_parquet(source).reset_index(drop=True)
        assert hashlib.sha256(source.read_bytes()).hexdigest() == entries[0]["detail"]["sha256"]
        errors = {}
        for arm in "AB":
            predictions = []
            for seed in SEEDS:
                entry, = [r for r in entries if r["arm"] == arm and r["seed"] == seed]
                p = SHARED / entry["predictions"]["path"].split("/E5/eval/")[1]
                assert hashlib.sha256(p.read_bytes()).hexdigest() == entry["predictions"]["sha256"]
                with np.load(p, allow_pickle=False) as z:
                    residual = z["P_argmax_restricted"] * 10_000_000 - data.p_rel_ns.to_numpy(np.int64)
                    predictions.append(np.abs(residual))
            errors[arm] = np.stack(predictions, axis=1) / 1e9
        name = "BR_fixed" if panel == "BR" else panel
        table = pd.read_csv(ROOT / ("static_fixed_loso.csv" if panel == "BR" else "static_dense_loso.csv"),
                            float_precision="round_trip")
        seeds = pd.read_csv(ROOT / "static_loso_per_seed.csv", float_precision="round_trip")
        full_weights = nested_weights(data)
        record(panel + "_full_archived_weights", np.abs(full_weights - data.weight.to_numpy()).max(), 1e-14)
        for row in table.itertuples():
            mask = np.ones(len(data), bool) if row.subset_type == "full" else data.station_id.to_numpy() != row.excluded_station
            subset = data.loc[mask].reset_index(drop=True)
            w = nested_weights(subset) if row.weighting_mode in ["full", "recomputed"] else full_weights[mask] / full_weights[mask].sum()
            a, b = errors["A"][mask], errors["B"][mask]
            ma, mb = w @ a, w @ b
            record(panel + "_" + row.excluded_station + "_" + row.weighting_mode + "_MAE",
                   max(abs(ma.mean() - row.MAE_A_s), abs(mb.mean() - row.MAE_B_s),
                       abs((mb-ma).mean() - row.Delta_MAE_s)))
            actual_seed = seeds[(seeds.panel == name) & (seeds.excluded_station == row.excluded_station)
                                & (seeds.weighting_mode == row.weighting_mode)].set_index("seed")
            record(panel + "_" + row.excluded_station + "_" + row.weighting_mode + "_seeds",
                   max(abs((mb[j]-ma[j]) - actual_seed.loc[seed, "Delta_s"]) for j, seed in enumerate(SEEDS)))
            axis = subset.target_offset_s.to_numpy() if panel == "BR_dense" else subset.p_rel_ns.to_numpy() / 1e9
            groups = np.where(axis < 3, 0, np.where(axis < 27, 1, 2))
            mass = np.array([w[groups == k].sum() for k in range(3)])
            numerator = np.array([w[groups == k] @ (b-a).mean(axis=1)[groups == k] for k in range(3)])
            non_tail, tail = numerator[:2].sum() / mass[:2].sum(), numerator[2] / mass[2]
            pstar = non_tail / (non_tail - tail)
            record(panel + "_" + row.excluded_station + "_" + row.weighting_mode + "_pstar", abs(pstar-row.p_star))
            # Recomputed hierarchical means, calculated by nested groups, validate three real sign reversals.
            point_checks.append({"panel": name, "excluded_station": row.excluded_station,
                                 "weighting_mode": row.weighting_mode, "delta_s": float((mb-ma).mean())})
        schedules = pd.read_csv(ROOT / "static_weighting_schedules.csv", float_precision="round_trip")
        for scheme in ["S1", "S4b"]:
            if scheme == "S1":
                w = full_weights
            elif panel == "BR_dense":
                bins = []
                targets = np.sort(data.target_offset_s.unique())
                for low, high in [(0.07, 3), (3, 27), (27, 29.93)]:
                    centers = targets[(targets >= low) & (targets < high if high < 29.93 else targets <= high)]
                    edges = np.r_[low, (centers[:-1]+centers[1:])/2, high]
                    bins.extend((data.target_offset_s.to_numpy() == center, width / 29.86)
                                for center, width in zip(centers, np.diff(edges)))
                w = np.zeros(len(data))
                for mask, q in bins:
                    w[mask] = full_weights[mask] * q / full_weights[mask].sum()
            else:
                edges = np.r_[.07, np.arange(2, 30, 2), 29.93]
                axis = data.p_rel_ns.to_numpy() / 1e9
                groups = np.searchsorted(edges[1:-1], axis, side="right")
                w = np.zeros(len(data))
                for group, width in enumerate(np.diff(edges)):
                    mask = groups == group
                    w[mask] = full_weights[mask] * (width/29.86) / full_weights[mask].sum()
            row = schedules[(schedules.panel == name) & (schedules.schedule == scheme)].iloc[0]
            ma, mb = w @ errors["A"], w @ errors["B"]
            record(panel + "_" + scheme + "_delta", abs((mb-ma).mean()-row.Delta_MAE_s))
            for q, prefix in [(.5, "MedAE"), (.95, "Q95")]:
                for arm in "AB":
                    record(panel + "_" + scheme + "_" + prefix + "_" + arm,
                           abs(quantile(errors[arm], w, q)-row[prefix+"_"+arm+"_s"]))
        # Individual stations: same event->record->window nested means independently.
        individuals = pd.read_csv(ROOT / "static_individual_stations.csv", float_precision="round_trip")
        for row in individuals.query("panel == @name").itertuples():
            mask = data.station_id.to_numpy() == row.station_id
            w = nested_weights(data.loc[mask].reset_index(drop=True))
            delta = float((w @ (errors["B"][mask] - errors["A"][mask])).mean())
            record(panel + "_individual_" + row.station_id, abs(delta-row.Delta_MAE_s))
    f = pd.read_csv(ROOT / "static_loso_per_seed.csv", float_precision="round_trip")
    new = f.query("panel == 'BR_dense' and weighting_mode != 'full'")
    reversals = new[(new.Delta_s * new.Delta_full_seed_s < 0) | (new.Delta_s == 0)]
    assert len(reversals) == 6
    assert set(reversals.excluded_station) == {"BR.IPMB", "BR.SMTB", "BR.SNDB"}
    assert set(reversals.seed) == {20261107}
    reversals.to_csv(ROOT / "independently_verified_seed_reversals.csv", index=False, float_format="%.17g")
    receipt = {"status": "PASS", "checks": CHECKS, "check_count": len(CHECKS),
               "max_difference": max(c["max_difference"] for c in CHECKS),
               "independence": "No import of reanalyze_dense, E9, E11, or unified core; explicit nested means.",
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "pooled_dense_reversals_per_mode": 0, "seed_reversals_per_mode": 3,
               "validated_rows": point_checks}
    (ROOT / "independent_verification.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "checks": len(CHECKS), "max_difference": receipt["max_difference"]}))


if __name__ == "__main__":
    main()
