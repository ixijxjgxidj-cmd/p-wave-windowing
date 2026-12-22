# Data License & Third-Party Notices (`CC BY 4.0`)

Copyright (c) 2026 Zhensong Jiang (Jiangxi Normal University) and Wenhao Cheng (Jiangxi University of Water Resources and Electric Power)

All **author-generated** derived evaluation tables, summary CSV/JSON files, integer-indexed replay arrays, official CRLBD test predictions and manifests, figure source data, and trained model readout parameters in this repository and its companion Zenodo Dataset deposit (`https://doi.org/10.5281/zenodo.25541372`; concept DOI `https://doi.org/10.5281/zenodo.25502196`) are licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)** (`https://creativecommons.org/licenses/by/4.0/`).

Original source code authored by the study team is licensed separately under the **MIT License** (see [LICENSE](LICENSE)).

## Third-Party Data and Pretrained Models (Excluded from Relicensing)

Raw source waveforms, catalogs, station metadata, and upstream pretrained foundation/picker weights remain subject to their providers' licenses and terms of use:

1. **Greece — CRLBD v1.0.1**: Spingos et al. (2026a, b), Zenodo `https://doi.org/10.5281/zenodo.21620238` (manual P picks from GI-NOA and SL-NKUA). The illustrative Fig. 2 waveform excerpt (`source_data/Fig2a_waveform_provenance.json`) comes from RESIF network `CL` (`https://doi.org/10.15778/RESIF.CL`, CC BY 4.0).
2. **California — CEED 2025 subset**: Downloaded from Hugging Face (`AI4EPS/CEED`; Zhu et al. 2025), compiled from NCEDC (`https://doi.org/10.7932/NCEDC`) and SCEDC (`https://doi.org/10.7909/C3WD3xH1`).
3. **Pacific Northwest — PNSN**: 2025 picks and waveforms via USGS ComCat (`https://doi.org/10.5066/F7MS3QZH`) and EarthScope (`UW`, `CC`, `PB`, `UO`, and partner operators).
4. **Brazil — BR (RSBR)**: 2025–2026 records (Bianchi et al. 2018, `https://doi.org/10.1785/0220170227`) via IAG-USP FDSN services.
5. **SeisLM-base**: `ltlltl2006/seislm-base` on Hugging Face (Liu et al. 2024, `https://doi.org/10.48550/arXiv.2410.15765`).
6. **PhaseNet (original & INSTANCE v2)**: Retrieved via SeisBench v0.12.3 (Woollam et al. 2022, `https://doi.org/10.1785/0220210324`; Zhu and Beroza 2019; Michelini et al. 2021; Münchmeyer et al. 2022).
7. **DKPN signal-processing subset**: [windowing/dkpn_signal](windowing/dkpn_signal/LICENSE.md) retains the upstream MIT license notice from `INGV/DKPN`.
