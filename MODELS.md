# Using the models

The saved-prediction replay in [README.md](README.md) runs independently of these tools. The commands here assume Python 3.13 and a working installation of PyTorch. Installation of the optional encoder from its pinned source requires Git.

## Read the inference parameters

```sh
python -m pip install -r requirements-models.txt
python check_models.py --heads ../esin-tcn-heads.zip
```

The check uses synthetic inputs and a small training run. Its MAE values have no scientific interpretation. It reads the 36 archived heads and verifies the exported parameter hashes. `index.csv` in the companion maps each new NPZ to the original checkpoint digest in [selection.csv](resources/ESM_2/selection.csv). Exported heads contain just the 20 tensor arrays of the PyTorch state dictionary. Shared channel means and standard deviations are in `scaler.npz`. No optimizer or training-host state is needed for inference.

## Predict from observed waveforms

Prepare `windows.npy` as a real NumPy array with shape `(N, 3, 3001)` or `(3, 3001)`, in vertical, north, east order, sampled at 100 Hz. Keep both endpoints of each 30 s window. The C features use the original numerical amplitude scale. Supply the observed values before window normalization. Omit windows with nonfinite samples or a constant component. `predict.py` stops on invalid input to preserve the input row order.

```sh
python predict.py windows.npy --heads ../esin-tcn-heads.zip --inputs C --out results/picks.csv
```

The output columns identify training strategy, features, budget and seed. The first window has index 0. Picks are integer sample indices relative to each window start. Multiply by 10,000,000 and add `core_start_ns` to obtain absolute nanoseconds. For each seed take the absolute timing error before averaging across seeds. This is conditional arrival-time estimation. Every window produces one pick.

## Add the upstream models

```sh
python -m pip install -r requirements-external.txt
python predict.py windows.npy --heads ../esin-tcn-heads.zip --inputs C Z CZ --budgets 20 40 --seislm ../seislm-base --phasenet ../phasenet --out results/all_picks.csv
```

Obtain the following files from their original providers. The CLI only reads local files and checks their identities before loading.

- For Z or CZ, place `config.json`, `model.safetensors` and `preprocessing.json` from [SeisLM-base revision a9e9f79](https://huggingface.co/ltlltl2006/seislm-base/tree/a9e9f79af940a3ea28a49ef9fa495ae89b48d576) in `../seislm-base`. The encoder weight SHA-256 is `327b726ed779bab9284dc6a9023d36fa1822a07c6a0a33ed6b25953f17599ce6`. The source revision is pinned in `requirements-external.txt`.
- For the supervised references, place `original.pt.v2`, `original.json.v2`, `instance.pt.v2` and `instance.json.v2` from the [SeisBench mirror](https://seisbench.gfz.de/mirror/models/v3/phasenet/) in `../phasenet`. The expected digests are in [phasenet_sha256.json](metadata/phasenet_sha256.json). Omit `--phasenet` to skip both. The `dense` output uses all samples from 7 to 2993 inclusive. The `250` output uses the TCN candidate centres.

## Prepare the study inputs

[Online Resource 1](resources/ESM_1/Guide.md) defines the catalog, component and quality filters. `windowing.windows.candidate_starts()` returns time-eligible external starts in integer nanoseconds. The origin argument is the CEED parent start or the PNSN earthquake origin. BR uses multiples of 15 s UTC. `brazil_dense_draw()` reproduces the 2,000 sampled records in original shard order. For dense recrops use the target offsets in [br_positions.csv](resources/ESM_1/br_positions.csv), round starts to the nearest sample and score relative to the recorded reference time.

For PNSN, `windowing.resampling.resample_then_zne_fp32()` performs the finite-support FIR step and component rotation. Supply the native array, observed-sample mask, exact 100 Hz start index and orientation fields from StationXML. Use `frozen50_taps(ROOT / 'metadata/taps50.json')` for `taps50` and `windowing.upsample50.native_50_to_100_window` for `old50_adapter`. Only use outputs where the acquisition support is confirmed. The synthetic example in [check_models.py](check_models.py) exercises all six native rates. Retrieval, catalog linkage and provider-specific download services are outside this local package.

## Train the paired models

Obtain the event subset of [CRLBD v1.0.1](https://doi.org/10.5281/zenodo.21620238) and the pinned SeisLM model. The event metadata must contain `trace_P_arrival_sample`. The separate noise collection lacks these event labels. The feature cache requires about 29 GB, in addition to the raw dataset and output. Use new directories for `--cache` in `prepare` and `--out` in `fit`. Both commands default to CPU and accept `--device cuda` on a configured GPU host.

```sh
python train.py prepare --data ../esin-window-data.zip --metadata ../crlbd/metadata.csv --waveforms ../crlbd/waveforms.hdf5 --seislm ../seislm-base --cache ../crlbd-cache
python train.py fit --data ../esin-window-data.zip --cache ../crlbd-cache --out ../trained
python predict.py windows.npy --trained ../trained --inputs C CZ Z --seislm ../seislm-base
```

The preparation step verifies record identity, crop geometry and the archived feature-row order. The A cache has 95,921 training rows followed by 8,306 restricted validation rows. The B cache has 95,921 training rows. Both strategies use the A validation rows and channel statistics fitted on the A training rows. The training path excludes held-out and official test waveforms.

The portable training loop runs 40 epochs continuously for each of 18 combinations of strategy, input and seed. It exports the earliest validation minimum at both budgets, retaining the optimizer and random state across epoch 20 in memory. Historical jobs resumed from a saved epoch-20 state. History files record every validation score. New training runs can differ across hardware, numerical libraries and feature extraction versions. See [Online Resource 2](resources/ESM_2/Guide.md) for the original precision checks and model settings.

---

## Expanded Submission Suite (`v1.1.0`) & Archived Checkpoint Coverage

In addition to the 36 baseline TCN readout heads in `esin-tcn-heads.zip` (`A/B × C/Z/CZ × 20/40 epochs × 3 seeds`), the revised manuscript includes:

- **Matched-session explicit-time and interior-augmented ablations (`experiments/e8_time_ablation/`)**: 12 `C`/`C_no_time` fits and paired `CZ`/`CZ_no_time`/`CZ_matched_count` runs. Thirteen locally staged `C`/`C_no_time` `.pt` checkpoints and 12 `.npz` prediction files are archived in `esin-e8-ablation-predictions-and-checkpoints-v1.0.0.zip` on Zenodo (`https://doi.org/10.5281/zenodo.25541372`).
- **Static and dynamic per-epoch PhaseNet (`experiments/e5_phasenet_training/`, `experiments/e7_e3_external_thresholds/`)**: 6 static and 6 dynamic PhaseNet models (268,443 trainable parameters; SeisBench v0.12.3) trained from scratch on CRLBD for 40 epochs (480 checkpoints scored under both restricted-A and expanded-B validation). Per-window predictions across evaluated panels are archived in `esin-phasenet-external-and-dynamic-predictions-v1.0.0.zip` on Zenodo; full training `.pt` checkpoints are retained in the primary research cloud archive and can be regenerated with the released training scripts and public CRLBD v1.0.1 waveforms.
- **Symmetric 40-epoch TCN expanded-window checkpoint selection (`experiments/tcn40_expanded_validation/`)**: 18 single-session runs (720 checkpoints across C/Z/CZ × A/B × 3 seeds). All 54 prediction `.npz` arrays and summary CSV/JSON tables are archived in `esin-tcn40-expval-predictions-v1.0.0.zip` on Zenodo.
- **Pretrained external references**: Original and INSTANCE v2 PhaseNet weights are fetched directly from SeisBench v0.12.3. Window-level predictions are archived for PNSN (100 Hz grid) and BR (100 Hz & 250-candidate grids); California (CEED) pretrained reference results are available at summary level only (`Online_Resources/Tables/OR4/`).
- **Independent official CRLBD v1.0.1 test evaluation (`experiments/crlbd_official_test/`, Table 3b)**: All 30 frozen 40-epoch primary checkpoints (18 baseline TCN heads from `esin-tcn-heads.zip` plus 12 static/dynamic PhaseNet checkpoints) were applied once without retraining or hyperparameter adjustment to all 67,727 official CRLBD test records (135,454 paired R/E windows; 4,176 earthquakes; 118 stations including 32 stations unseen during training). Complete per-window predictions, paired manifests, SHA-256 checkpoint verification receipts, and stratified 10,000-draw summaries are archived in `esin-crlbd-official-test-v1.1.0.zip` on Zenodo (`https://doi.org/10.5281/zenodo.25541372`), with lightweight summary and audit files mirrored in `source_data/crlbd_official_test/`.
