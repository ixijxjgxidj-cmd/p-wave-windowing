# How evaluation window placement affects the ranking of training strategies for P-wave picking

[![Software DOI](https://img.shields.io/badge/Software%20DOI-10.5281%2Fzenodo.25299211-blue.svg)](https://doi.org/10.5281/zenodo.25299211)
[![Data DOI](https://img.shields.io/badge/Data%20DOI-10.5281%2Fzenodo.25502197-green.svg)](https://doi.org/10.5281/zenodo.25502197)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-yellow.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)

[中文使用说明](README_ZH.md) · [Models and checkpoints](MODELS.md) · [Provenance and scope](PROVENANCE.md) · [Experiment pipelines](experiments/README.md) · [Online Resources 1–5](Online_Resources/Online_Resources_1_to_5.md)

## Release Identifiers (`v1.0.0`, 2026-12-22)

- **GitHub repository:** [https://github.com/ixijxjgxidj-cmd/p-wave-windowing](https://github.com/ixijxjgxidj-cmd/p-wave-windowing) (tag [`v1.0.0`](https://github.com/ixijxjgxidj-cmd/p-wave-windowing/releases/tag/v1.0.0))
- **Zenodo Software DOI (MIT):** [`https://doi.org/10.5281/zenodo.25299211`](https://doi.org/10.5281/zenodo.25299211)
- **Zenodo Companion Derived Data DOI (CC BY 4.0):** [`https://doi.org/10.5281/zenodo.25502197`](https://doi.org/10.5281/zenodo.25502197)

This release accompanies the revised *Earth Science Informatics* manuscript (5 tables, 6 main figures, Online Resources 1–5 with 22 numbered supplementary tables and 4 supplementary figures). It examines how training- and evaluation-window placement interact across fixed TCN models (conventional `C`, frozen SeisLM-base `Z`, fused `CZ`), matched-session explicit-time and interior-augmented ablations, symmetric 40-epoch TCN expanded-window checkpoint selection, and static/dynamic per-epoch PhaseNet pickers trained from scratch on Corinth Rift (CRLBD) records and transferred without retraining to California (CEED), the Pacific Northwest (PNSN), and Brazil (BR).

All paired differences use **B − A** (expanded minus restricted); negative values favor Strategy B.

## Quickstart 1 — Verify Repository Integrity (Stdlib Only)

```sh
python verify.py
```

## Quickstart 2 — Offline Replay of Revision Additions (15 Checks, No External Downloads)

Requires only `numpy` and `pandas`. Runs strictly offline on the integer-indexed arrays inside [`Reproduction/inputs/`](Reproduction/inputs/) and validates all outputs against [`Online_Resources/Tables/`](Online_Resources/Tables/):

```sh
python -B -X utf8 Reproduction/replay.py --out replay_results
```

Covers unified 10,000-draw fixed-base-weight crossed earthquake-by-station resampling (CRLBD interactions, ablations, BR PhaseNet), BR 14-threshold and matched-detection-rate discrete/continuous curves, BR 19-position dense-shift and 312/936-fold leave-one-station-out checks, unconditional `p*` quantiles, and exact reconstruction of the 126-test Holm multiplicity table. See [`Reproduction/README.md`](Reproduction/README.md).

## Quickstart 3 — Core Baseline Table/Figure & Window-Level Replay

Download `esin-window-data.zip` (and optionally `esin-tcn-heads.zip`) from the companion Zenodo Dataset deposit (`https://doi.org/10.5281/zenodo.25502197`) and place them compressed beside this repository directory:

```sh
python -m pip install -r requirements.txt
python reproduce.py --data ../esin-window-data.zip --intervals figures
```

Running `python reproduce.py` without `--data` reproduces the core baseline tables and figures from the archived summaries in `source_data/` and `resources/`.

## Repository Layout

| Path | Description |
|---|---|
| `windowing/`, `verify.py`, `reproduce.py`, `train.py`, `predict.py`, `check_models.py` | Core portable package for feature extraction, TCN training/inference, baseline replay, and figure rendering (v4 baseline compatible) |
| `Reproduction/` | Self-contained 2026-12-21 offline replay suite (`replay.py`, `threshold_analysis.py`, integer-indexed `.npz` inputs, PCG64 multiplier schedules) |
| `Online_Resources/` | Full Online Resources 1–5 guides (`ESM_1_Guide.md`–`ESM_5_Guide.md`, combined MD), Figs. S1–S4 PNGs, and all 158 full-precision tables under `Tables/OR1`–`OR5` |
| `experiments/` | Sanitized scientific pipelines for E1 (pairing gain), E5 (static/dynamic PhaseNet), E7/E3 (external transfer & 14 thresholds), E8 (same-platform explicit-time & interior-augmented ablations), E9–E11 (weighting, `E10` additive decomposition, 312/936-fold BR LOSO), symmetric 40-epoch TCN expanded validation, and 2026-12-21 revision analyses/figures |
| `metadata/`, `source_data/`, `resources/` | Provenance digests, Fig. 2 RESIF.CL waveform excerpt metadata, and baseline summary tables |
| `LICENSE`, `DATA_LICENSE.md`, `CITATION.cff`, `.zenodo.json` | Dual-license terms (MIT for code; CC BY 4.0 for author-derived data) and citation metadata |

## Companion Zenodo Derived Data Deposit (`https://doi.org/10.5281/zenodo.25502197`)

Large window-level prediction archives and trained checkpoints are stored on Zenodo under CC BY 4.0:

1. `esin-window-data.zip` — 13 Parquet tables (278,663 windows & 76,354 overlapping pairs across CRLBD, CEED, PNSN, BR).
2. `esin-tcn-heads.zip` — 36 locked baseline TCN readout heads (`A/B × C/Z/CZ × 20/40 epochs × 3 seeds`).
3. `esin-online-resources-1-to-5-v1.0.0.zip` — Online Resources 1–5 PDF, Markdown guides, Figs. S1–S4, and all 158 CSV/JSON/MD tables.
4. `esin-revision-replay-inputs-v1.0.0.zip` — Standalone copy of the integer-indexed `Reproduction/inputs/` archive.
5. `esin-phasenet-external-and-dynamic-predictions-v1.0.0.zip` — E7 CEED/PNSN PhaseNet Parquet predictions and E5 dynamic per-epoch PhaseNet Parquet predictions (6 panels).
6. `esin-tcn40-expval-predictions-v1.0.0.zip` — 54 `.npz` prediction files and summary tables for the symmetric 40-epoch TCN expanded-window checkpoint-selection suite (18 runs, 720 checkpoints).
7. `esin-e8-ablation-predictions-and-checkpoints-v1.0.0.zip` — 12 E8 ablation `.npz` prediction files and 13 locally staged E8 `C`/`C_no_time` `.pt` checkpoints.

*Scope note on checkpoints & pretrained references:* California (CEED) pretrained PhaseNet reference results are available at summary level only (`Online_Resources/Tables/OR4/`). Raw seismic waveforms and third-party pretrained model weights (`SeisLM-base`, `SeisBench` PhaseNet original & INSTANCE v2) are excluded and fetched directly from upstream providers. See [MODELS.md](MODELS.md) and [PROVENANCE.md](PROVENANCE.md) for full details.

## License

- Original software: **MIT License** ([LICENSE](LICENSE))
- Author-derived tables, replay arrays, and readout checkpoints: **CC BY 4.0** ([DATA_LICENSE.md](DATA_LICENSE.md))
- Third-party upstream data and pretrained models remain under their respective licenses.
