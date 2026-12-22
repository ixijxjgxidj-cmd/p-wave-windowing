# Effects of evaluation-window placement on MAE rankings of training strategies for P-wave picking

[![Software DOI](https://img.shields.io/badge/Software%20DOI-10.5281%2Fzenodo.25541370-blue.svg)](https://doi.org/10.5281/zenodo.25541370)
[![Data DOI](https://img.shields.io/badge/Data%20DOI-10.5281%2Fzenodo.25541372-green.svg)](https://doi.org/10.5281/zenodo.25541372)
[![Code License: MIT](https://img.shields.io/badge/Code%20License-MIT-yellow.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20License-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)

[中文使用说明](README_ZH.md) · [Models and checkpoints](MODELS.md) · [Provenance and scope](PROVENANCE.md) · [Experiment pipelines](experiments/README.md) · [Online Resources 1–5](Online_Resources/Online_Resources_1_to_5.md)

## Release Identifiers (`v1.1.0`, 2026-12-23)

- **GitHub repository:** [https://github.com/ixijxjgxidj-cmd/p-wave-windowing](https://github.com/ixijxjgxidj-cmd/p-wave-windowing) (tag [`v1.1.0`](https://github.com/ixijxjgxidj-cmd/p-wave-windowing/releases/tag/v1.1.0))
- **Zenodo Software DOI (MIT, `v1.1.0`):** [`https://doi.org/10.5281/zenodo.25541370`](https://doi.org/10.5281/zenodo.25541370) (Concept DOI [`https://doi.org/10.5281/zenodo.25299210`](https://doi.org/10.5281/zenodo.25299210))
- **Zenodo Companion Derived Data DOI (CC BY 4.0, `v1.1.0`):** [`https://doi.org/10.5281/zenodo.25541372`](https://doi.org/10.5281/zenodo.25541372) (Concept DOI [`https://doi.org/10.5281/zenodo.25502196`](https://doi.org/10.5281/zenodo.25502196))

This submission release accompanies the *Earth Science Informatics* manuscript (*Effects of evaluation-window placement on MAE rankings of training strategies for P-wave picking*: Tables 1–6, Figs. 1–6, and Online Resources 1–5 with 22 numbered supplementary tables, 4 supplementary figures, and 167 full-precision UTF-8 tables). Relative to `v1.0.0`, `v1.1.0` adds:

1. **Independent official CRLBD v1.0.1 test evaluation (Table 3b):** one-time frozen inference and stratified 10,000-draw evaluation across all 67,727 official test records (4,176 earthquakes, 118 stations including 32 stations unseen during training) using all 30 primary checkpoints (`experiments/crlbd_official_test/`, `source_data/crlbd_official_test/`, and `esin-crlbd-official-test-v1.1.0.zip` on Zenodo).
2. **Fully unified 10,000-draw Online Resources 1–5:** every supplementary table and figure (`FigS2.png` re-rendered) now uses the single canonical 10,000-draw fixed-base-weight crossed bootstrap and pooled `w_i/3` quantile conventions (`experiments/revision_20261223/`, `Online_Resources/`, and `esin-online-resources-1-to-5-v1.1.0.zip`).
3. **Updated v2 publication figure builder:** `experiments/revision_20261223/render_figures_v2.py` (complete Fig. 3b 2x3 legend, unclipped Fig. 5c title, unified independent-marginal baseline and unconditional 0.5 s success rate terminology in Fig. 6).

All paired differences use **B − A** (expanded minus restricted); negative values favor Strategy B for timing errors, whereas positive values favor Strategy B for hit, detection, and success rates.

## Quickstart 1 — Verify Repository Integrity (Stdlib Only)

```sh
python verify.py
```

## Quickstart 2 — Offline Replay of Revision Additions (15 Checks, No External Downloads)

Requires only `numpy` and `pandas`. Runs strictly offline on the integer-indexed arrays inside [`Reproduction/inputs/`](Reproduction/inputs/) and validates all outputs against [`Online_Resources/Tables/`](Online_Resources/Tables/):

```sh
python -B -X utf8 Reproduction/replay.py --out replay_results
```

## Quickstart 3 — Core Baseline Table/Figure & Window-Level Replay

Download `esin-window-data.zip` (and optionally `esin-tcn-heads.zip`) from the companion Zenodo Dataset deposit (`https://doi.org/10.5281/zenodo.25541372`) and place them compressed beside this repository directory:

```sh
python -m pip install -r requirements.txt
python reproduce.py --data ../esin-window-data.zip --intervals figures
```

To audit the independent official CRLBD test split (Table 3b) directly from archived window-level predictions without waveforms or GPUs, download `esin-crlbd-official-test-v1.1.0.zip` from the companion Zenodo Dataset deposit and run `experiments/crlbd_official_test/stage3_score_and_verify.py` against `window_predictions.parquet` and `window_manifest.parquet`.

## Repository Layout

| Path | Description |
|---|---|
| `windowing/`, `verify.py`, `reproduce.py`, `train.py`, `predict.py`, `check_models.py` | Core portable package for feature extraction, TCN training/inference, baseline replay, and figure rendering |
| `Reproduction/` | Self-contained offline replay suite (`replay.py`, `threshold_analysis.py`, integer-indexed `.npz` inputs, PCG64 multiplier schedules; 15 automated checks) |
| `Online_Resources/` | Unified Online Resources 1–5 guides (`ESM_1_Guide.md`–`ESM_5_Guide.md`, combined MD), Figs. S1–S4 PNGs, and all 167 full-precision tables under `Tables/OR1`–`OR5` |
| `source_data/crlbd_official_test/` | Official CRLBD v1.0.1 test split summary metrics, dev-vs-test comparison, 10,000-draw bootstrap intervals, 5/5 consistency verification, integrity audit, and inference receipt |
| `experiments/` | Sanitized scientific pipelines for official CRLBD test (`crlbd_official_test/`), 2026-12-23 10k SI unification & v2 figures (`revision_20261223/`), E1, E5, E7/E3, E8, E9–E11, symmetric 40-epoch TCN expanded validation, and 2026-12-21 revision analyses |
| `metadata/`, `source_data/`, `resources/` | Provenance digests, Fig. 2 RESIF.CL waveform excerpt metadata, official test summaries, and baseline summary tables |
| `LICENSE`, `DATA_LICENSE.md`, `CITATION.cff`, `.zenodo.json` | Dual-license terms (MIT for code; CC BY 4.0 for author-derived data) and citation metadata |

## Companion Zenodo Derived Data Deposit (`https://doi.org/10.5281/zenodo.25541372`)

Large window-level prediction archives and trained checkpoints are stored on Zenodo under CC BY 4.0 (8 compressed archives):

1. `esin-window-data.zip` — 13 Parquet tables (278,663 evaluation windows & 76,354 overlapping pairs across CRLBD dev, CEED, PNSN, BR).
2. `esin-tcn-heads.zip` — 36 locked baseline TCN readout heads (`A/B × C/Z/CZ × 20/40 epochs × 3 seeds`).
3. `esin-online-resources-1-to-5-v1.1.0.zip` — Unified Online Resources 1–5 PDF, Markdown guides, Figs. S1–S4 (with 10k Fig. S2), and all 167 full-precision CSV/JSON/MD tables.
4. `esin-crlbd-official-test-v1.1.0.zip` — Official CRLBD v1.0.1 test split paired `window_predictions.parquet` (67,727 records × 84 columns across all 30 frozen checkpoints), `window_manifest.parquet`, stratified `summary_metrics.csv`, `dev_vs_test_comparison.csv`, `bootstrap_intervals.json`, `consistency_verification.json`, `integrity_report.json`, and `inference_receipt.json`.
5. `esin-revision-replay-inputs-v1.0.0.zip` — Standalone copy of the integer-indexed `Reproduction/inputs/` archive.
6. `esin-phasenet-external-and-dynamic-predictions-v1.0.0.zip` — E7 CEED/PNSN PhaseNet Parquet predictions and E5 dynamic per-epoch PhaseNet Parquet predictions (6 panels).
7. `esin-tcn40-expval-predictions-v1.0.0.zip` — 54 `.npz` prediction files and summary tables for the symmetric 40-epoch TCN expanded-window checkpoint-selection suite (18 runs, 720 checkpoints).
8. `esin-e8-ablation-predictions-and-checkpoints-v1.0.0.zip` — 12 E8 ablation `.npz` prediction files and 13 locally staged E8 `C`/`C_no_time` `.pt` checkpoints.

*Scope note on checkpoints & pretrained references:* California (CEED) pretrained PhaseNet reference results are available at summary level only (`Online_Resources/Tables/OR4/`). Raw seismic waveforms and third-party pretrained model weights (`SeisLM-base`, `SeisBench` PhaseNet original & INSTANCE v2) are excluded and fetched directly from upstream providers. See [MODELS.md](MODELS.md) and [PROVENANCE.md](PROVENANCE.md) for full details.

## License

- Original software: **MIT License** ([LICENSE](LICENSE))
- Author-derived tables, replay arrays, official-test predictions, and readout checkpoints: **CC BY 4.0** ([DATA_LICENSE.md](DATA_LICENSE.md))
- Third-party upstream data and pretrained models remain under their respective licenses.
