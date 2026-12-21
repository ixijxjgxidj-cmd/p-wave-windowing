# Experiment Pipelines (`v1.0.0`)

This directory contains the sanitized scientific analysis, training, checkpoint-selection, resampling, and figure-generation scripts added during the 2026-12-17 through 2026-12-22 expansion of the study. Operational cloud/cluster transfer, backup, and document-formatting utilities have been excluded.

To avoid publishing machine-specific paths or hostnames, absolute directory literals have been replaced with symbolic placeholders (`<ESIN_ROOT>`, `<HPC_PROJECTS_ROOT>`, `<HPC_HOME>`). Set those paths to your local environment before re-running end-to-end training or HPC jobs. For immediate offline numerical verification without external waveforms or GPUs, use `../Reproduction/replay.py` and `../reproduce.py` (see the root [README](../README.md)).

## Pipeline Map

| Directory | Manuscript Sections / Online Resources | Scope |
|---|---|---|
| `e1_pairing_gain/` | Secs. 3.4, 4.4, Table 5, OR5 Table S5.2 | Marginal-geometry vs. pairing-gain decomposition (`ΔM = ΔS - ΔG`) and radial-symmetry checks |
| `e5_phasenet_training/` | Secs. 3.2, 4.1–4.4, OR2, OR3, OR5 | Static and dynamic per-epoch PhaseNet training (268,443 params), exposure logs, and 40-epoch expanded-window checkpoint selection (480 checkpoints) |
| `e7_e3_external_thresholds/` | Secs. 3.3, 4.1, 4.4, Table 4, OR3, OR5 | External PhaseNet transfer (CEED, PNSN, BR) and 14-threshold sensitivity scoring |
| `e8_time_ablation/` | Secs. 3.2, 4.1, OR2, OR5 Table S5.7 | Matched-session explicit-time ablations (`C`, `CZ` without time) and interior-augmented Strategy B (halved edge weight) |
| `e9_e11_weighting_loso/` | Secs. 3.4, 4.2–4.3, Fig. 5, OR4 | Weight simplex grids, unconditional `p*` boundaries, full-record additive decomposition (`E10`), and 312/936-fold BR leave-one-station-out (`E11`) |
| `tcn40_expanded_validation/` | Secs. 3.2, 4.1, Table 3, OR2 Table S2.2, OR5 | Symmetric single-session 40-epoch TCN expanded-window checkpoint selection (18 runs, 720 checkpoints across C/Z/CZ) |
| `revision_20261221/` | Secs. 3.3–4.4, Tables 3–5, Figs. 1–6, OR3–OR5 | Unified 10,000-draw fixed-base-weight crossed resampling, BR 19-position dense-shift reanalysis, dynamic PhaseNet 14-threshold & matched-detection-rate curves, figure builders, and consistency checks |
