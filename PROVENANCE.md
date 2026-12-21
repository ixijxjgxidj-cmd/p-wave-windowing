# Provenance and reuse

## Manuscript snapshot

This distribution accompanies *How evaluation window placement affects the ranking of training strategies for P-wave picking*. The scientific scope follows the 22 December 2026 integrated ESIN revision (5 main tables, 6 main figures, and Online Resources 1–5 with 22 supplementary tables and 4 supplementary figures). See `Online_Resources/` for full provenance tables. [Source digests](metadata/source_sha256.json) identify the English manuscript, the four original supplements, the artwork and selected inputs used for this package. `SHA256SUMS.txt` covers the distributed files, excluding itself. The companion archives have their own manifests.

The portable code preserves the scientific routines for feature extraction and the TCN architecture. It adapts input handling, training, resampling and plotting to run without the original job scheduler, audit utilities or project directories. The historical configuration and comparison results remain in the four resource directories. [Historical software evidence](resources/ESM_2/software.csv) is partial. [Figure dependencies](resources/ESM_2/figure_environment.csv) describe the original figure build. [Local validation versions](environment-tested.txt) document the environment used for this distribution.

## Source data

- Greece uses [CRLBD v1.0.1](https://doi.org/10.5281/zenodo.21620238). Use the event records with GI-NOA and SL-NKUA manual P picks. The official test set was excluded.
- California uses the 2025 subset of [AI4EPS/CEED](https://huggingface.co/datasets/AI4EPS/CEED), revision `14ff42cd316731f41c685858e1d96434ac49ac0f`. The historical web tree returned HTTP 404 during manuscript verification. Current files can differ. Source archives are [NCEDC](https://doi.org/10.7932/NCEDC) and [SCEDC](https://doi.org/10.7909/C3WD3xH1). The event and station maps in `metadata/` retain the original multiplier indices for crossed resampling, including possible catalog aliases.
- The Pacific Northwest sample combines [USGS ComCat](https://doi.org/10.5066/F7MS3QZH) UW-contributed picks with [EarthScope waveforms](https://service.earthscope.org/fdsnws/dataselect/1/) and [StationXML](https://service.earthscope.org/fdsnws/station/1/). Sixteen networks contribute to the primary evaluation.
- Brazil uses the [University of Brasília BR network](https://www.fdsn.org/networks/detail/BR/), the [IAG-USP event service](http://moho.iag.usp.br/fdsnws/event/1/), [waveforms](http://seisrequest.iag.usp.br/fdsnws/dataselect/1/) and [station metadata](http://seisrequest.iag.usp.br/fdsnws/station/1/). Relative shard references in the record table identify historical sources. The waveform shards stay outside this distribution.

### Figure 2 waveform

The illustration uses a vertical component from the Corinth Rift Laboratory Team and Epos-France (2013), [RESIF network CL](https://doi.org/10.15778/RESIF.CL), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The 100 Hz trace comes from the network service. Its event is `crlbd2020pfoj` and its channel is `CL.PYRG.00.EHZ`. The P reference is from CRLBD v1.0.1. The figure data contain the demeaned 35–85 s excerpt. Panel a divides the plotted counts by their absolute peak. This illustration was not used to produce any prediction or reported statistic. See [waveform provenance](source_data/Fig2a_waveform_provenance.json).

## Validation scope

The 13 tables retain record identifiers, timestamps, screen results, window membership, weights and predictions. In window tables, TCN and PhaseNet predictions are sample indices. In pair tables, prediction columns hold the signed difference of the two absolute picks in nanoseconds. Read absolute times as signed 64-bit integers. The replay checks pair membership and reconstructs pair differences from the individual windows. The California pair sample conditions the full record weights on complete pairs. The BR pair sample recomputes equal-event weights.

The resampling implementation preserves the CRLBD paired earthquake draws, the California catalog-component multipliers, the Pacific Northwest 256 random streams and the BR product weights. [Online Resource 3](resources/ESM_3/Guide.md) explains the distinct normalization rules. The BR strategy analyses used 2,000 draws. Results for the incomplete secondary California interval retain their original status. No new endpoint was imputed.

Local checks included 16 real BR windows with 256 archived TCN and PhaseNet sample indices, the 36 exported readout heads, synthetic HDF5 and training checks, and reproduction of the five paper PDFs with the original local plotting environment. Full upstream acquisition, full retraining and full waveform inference were outside this validation. The complete paper replay relies on the supplied derived data.

## Attribution and release status

The [DKPN signal-processing subset](windowing/dkpn_signal) preserves the [upstream MIT notice](windowing/dkpn_signal/LICENSE.md) from [INGV/DKPN](https://github.com/INGV/DKPN/tree/cbced5a58282ff6ad2703f9c9f41f8728e334bd0). The implementation uses the matrix interface with local standard-deviation scaling. SeisLM and PhaseNet files must be obtained separately under their providers' terms. Cite the data services, contributing networks, software and pretrained models used in your analysis.

Original software is released under the MIT License (`LICENSE`). Author-derived evaluation tables, integer-indexed replay inputs, and archived readout checkpoints are released under CC BY 4.0 (`DATA_LICENSE.md`). Existing third-party rights and notices remain in force.
