# Provenance and reuse

## Manuscript snapshot

This distribution (`v1.1.0`, `2026-12-23`) accompanies *Effects of evaluation-window placement on MAE rankings of training strategies for P-wave picking* (*Earth Science Informatics* submission: Tables 1–6, Figs. 1–6, and Online Resources 1–5 with 22 numbered supplementary tables, 4 supplementary figures, and 167 full-precision UTF-8 tables). See `Online_Resources/` for full provenance tables and `source_data/crlbd_official_test/` for the official CRLBD test audit receipts. [Source digests](metadata/source_sha256.json) identify the baseline release artifacts, and `SHA256SUMS.txt` covers every distributed file in this repository (excluding itself). The companion Zenodo dataset deposit (`https://doi.org/10.5281/zenodo.25541372`; concept DOI `https://doi.org/10.5281/zenodo.25502196`) carries its own checksum manifest (`ZENODO_DATA_SHA256SUMS.txt`).

The portable code preserves the scientific routines for feature extraction and the TCN architecture while adapting input handling, training, resampling, and plotting to run without cluster schedulers or local project directories. Historical configuration summaries remain in `resources/`, [historical software evidence](resources/ESM_2/software.csv) and [figure dependencies](resources/ESM_2/figure_environment.csv) describe the baseline build, and [local validation versions](environment-tested.txt) document the portable validation environment.

## Source data

- **Greece (CRLBD v1.0.1):** [CRLBD v1.0.1](https://doi.org/10.5281/zenodo.21620238) (Spingos et al. 2026a, b) with GI-NOA and SL-NKUA manual P picks. Development and training partitions were built from the official training and development splits after reserving 20% of stations by deterministic hash. All 67,727 official test records (4,176 earthquakes, 118 stations including 32 unseen during training) were excluded from training, validation, and model design and evaluated once without retraining or adjustment using the 30 frozen primary checkpoints (`experiments/crlbd_official_test/`, Table 3b).
- **California (CEED 2025):** 2025 subset of [AI4EPS/CEED](https://huggingface.co/datasets/AI4EPS/CEED) downloaded from Hugging Face (Zhu et al. 2025), compiled from [NCEDC](https://doi.org/10.7932/NCEDC) and [SCEDC](https://doi.org/10.7909/C3WD3xH1). Event and station maps in `metadata/` retain the multiplier indices for crossed resampling, including alias-linked earthquake clusters.
- **Pacific Northwest (PNSN):** 2025 UW-contributed picks from [USGS ComCat](https://doi.org/10.5066/F7MS3QZH) paired with [EarthScope waveforms](https://service.earthscope.org/fdsnws/dataselect/1/) and [StationXML](https://service.earthscope.org/fdsnws/station/1/) across 16 primary ground-motion networks.
- **Brazil (BR / RSBR):** 2025–2026 records from the [University of Brasília BR network](https://www.fdsn.org/networks/detail/BR/) via [IAG-USP event](http://moho.iag.usp.br/fdsnws/event/1/), [waveform](http://seisrequest.iag.usp.br/fdsnws/dataselect/1/), and [station](http://seisrequest.iag.usp.br/fdsnws/station/1/) FDSN services. Raw waveform shards stay outside this distribution.

### Figure 2 waveform

The illustration uses a vertical component from the Corinth Rift Laboratory Team and Epos-France (2013), [RESIF network CL](https://doi.org/10.15778/RESIF.CL), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The 100 Hz trace (`CL.PYRG.00.EHZ`, event `crlbd2020pfoj`) has its P reference from CRLBD v1.0.1 and is stored as the demeaned 35–85 s excerpt in [waveform provenance](source_data/Fig2a_waveform_provenance.json). This illustration was not used to produce any prediction or reported statistic.

## Validation scope

All main-text and supplementary uncertainty intervals across Tables 3a–b, 4, 5, Figs. 3–6, and Online Resources 3–5 use the unified 10,000-draw fixed-base-weight crossed earthquake-by-station Poisson(1) bootstrap schedule and pooled `w_i/3` three-seed weighted quantiles (`Online_Resources/ESM_3_Guide.md`, `experiments/revision_20261223/`).

The 13 baseline Parquet tables in `esin-window-data.zip` retain record identifiers, timestamps (signed 64-bit integer nanoseconds), screen results, window membership, weights, and predictions; `esin-crlbd-official-test-v1.1.0.zip` adds the paired 67,727-record official CRLBD test predictions and manifest. Together with this repository, the companion Zenodo dataset reproduces Tables 1–5 and Figs. 1a, 2b, and 3–6 without rerunning waveform inference (Table 6 summarizes the benchmark reporting checklist). Recreating illustrative waveforms (Figs. 1b–c, 2a), broadband vertical SNR in BR, and end-to-end retraining require the public source waveforms and the released code.

## Attribution and release status

The [DKPN signal-processing subset](windowing/dkpn_signal) preserves the [upstream MIT notice](windowing/dkpn_signal/LICENSE.md) from [INGV/DKPN](https://github.com/INGV/DKPN/tree/cbced5a58282ff6ad2703f9c9f41f8728e334bd0). SeisLM-base and SeisBench PhaseNet weights must be obtained separately under their providers' terms.

Original software is released under the MIT License (`LICENSE`). Author-derived evaluation tables, integer-indexed replay inputs, official CRLBD test predictions, and archived readout checkpoints are released under CC BY 4.0 (`DATA_LICENSE.md`). Existing third-party rights and notices remain in force.
