# Experiment Pipelines (`v1.1.0`)

This directory contains the sanitized scientific analysis, training, checkpoint-selection, resampling, official CRLBD test evaluation, and figure-generation scripts accompanying the submission release (`2026-12-23`). Operational cloud/cluster transfer, backup, and document-formatting utilities have been excluded.

To avoid publishing machine-specific paths or hostnames, absolute directory literals have been replaced with symbolic placeholders (`<ESIN_ROOT>`, `<HPC_PROJECTS_ROOT>`, `<HPC_HOME>`, `<NOTEBOOK_ROOT>`). Set those paths to your local environment before re-running end-to-end training or inference jobs. For immediate offline numerical verification without external waveforms or GPUs, use `../Reproduction/replay.py` and `../reproduce.py` (see the root [README](../README.md)).

## Pipeline Map

| Directory | Manuscript Sections / Online Resources | Scope |
|---|---|---|
| `crlbd_official_test/` | Secs. 2.1, 3.1, 4.1, Table 3b, `source_data/crlbd_official_test/` | One-time lock-box manifest construction, 30-checkpoint frozen inference, 10,000-draw stratified scoring (all / seen / unseen stations), and dev-vs-test comparison across all 67,727 official CRLBD v1.0.1 test records |
| `revision_20261223/` | Secs. 3.3, 4.1–4.4, Figs. 3, 5, 6, OR3–OR5, Fig. S2 | Complete 10,000-draw fixed-base-weight crossed unification across all remaining supplementary tables, pooled `w_i/3` quantile recomputation, Online Resources synchronization, and final v2 figure rendering |
| `e1_pairing_gain/` | Secs. 3.4, 4.4, Table 5, OR5 Table S5.2 | Independent-marginal L1 geometry vs. pairing MAE reduction (`ΔM = ΔS - ΔG`) and radial-symmetry checks |
| `e5_phasenet_training/` | Secs. 3.2, 4.1–4.4, OR2, OR3, OR5 | Static and dynamic per-epoch PhaseNet training (268,443 params), exposure logs, and 40-epoch expanded-window checkpoint selection (480 checkpoints) |
| `e7_e3_external_thresholds/` | Secs. 3.3, 4.1, 4.4, Table 4, OR3, OR5 | External PhaseNet transfer (CEED, PNSN, BR) and 14-threshold sensitivity scoring |
| `e8_time_ablation/` | Secs. 3.2, 4.1, OR2, OR5 Table S5.7 | Matched-session explicit-time ablations (`C`, `CZ` without time) and interior-augmented Strategy B (halved edge weight) |
| `e9_e11_weighting_loso/` | Secs. 3.4, 4.2–4.3, Fig. 5, OR4 | Weight simplex grids, unconditional `p*` boundaries, full-record additive decomposition (`E10`), and 312/936-fold BR leave-one-station-out (`E11`) |
| `tcn40_expanded_validation/` | Secs. 3.2, 4.1, Table 3a, OR2 Table S2.2, OR5 | Symmetric single-session 40-epoch TCN expanded-window checkpoint selection (18 runs, 720 checkpoints across C/Z/CZ) |
| `revision_20261221/` | Secs. 3.3–4.4, Tables 3–5, Figs. 1–6, OR3–OR5 | Unified 10,000-draw fixed-base-weight crossed resampling, BR 19-position dense-shift reanalysis, dynamic PhaseNet 14-threshold & matched-detection-rate curves, figure builders, and consistency checks |
