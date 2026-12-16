# How evaluation window placement affects the ranking of training strategies for P-wave picking

**Merged artwork edition.** This source tree supersedes the code in `p-wave-windowing-reproduction.zip` for Figures 3–5. For a full replay, take `esin-window-data.zip` and `esin-tcn-heads.zip` from that bundle and place them beside this directory. The data, model parameters and statistics are unchanged.

[中文使用说明](README_ZH.md) · [Models and waveform inputs](MODELS.md) · [Provenance and reuse](PROVENANCE.md)

This repository accompanies the ESIN v4 manuscript and its four online resources, assembled on 16 December 2026. It compares two training strategies for locating one reference P arrival in a 30 s seismic window. Strategy A restricts training arrivals to the middle 24 s. Strategy B expands the range toward both edges. All paired differences use **B − A**. Negative differences favor B.

## Reproduce the paper

Use Python 3.13 in a fresh environment. Run the commands from the directory containing this README. The first command checks every distributed file using the standard library. The remaining commands install the analysis dependencies and generate the tables and five figures from the included summaries. Execution after installation is offline and CPU only.

```sh
python verify.py
python -m pip install -r requirements.txt
python reproduce.py
```

Open `results/Tables.md`, `results/figures/Fig1.pdf` through `Fig5.pdf`, or `results/verification.json`. The renderer also writes PNGs. Use `--formats pdf png svg eps tiff` for all five formats or `--no-figures` for a numerical check. Set `--out` to keep separate runs. The PDF layout uses Arial when available. Other fonts and Matplotlib versions can change text metrics and file hashes.

Table 1 reproduces the descriptive source inventory. Table 2 uses the retained sample counts. Table 3 uses the unrounded 40-epoch CZ estimates, archived intervals and native-grid PhaseNet summaries. The renderer checks Tables 2–3 against the text of the English manuscript. The default run checks the published summaries and uses their stored limits.

## Replay from saved predictions

Keep `esin-window-data.zip` beside the repository directory. The complete reproduction bundle includes both companion ZIPs. The program reads the ZIP directly. An extracted `esin-window-data` directory also works. The companion contains 13 Parquet tables. Each table is checked against its recorded SHA-256 before use.

```sh
python reproduce.py --data ../esin-window-data.zip --intervals figures
```

This command rebuilds the CRLBD partitions and both crop draws, checks the BR stratified sample and uses 278,663 evaluation windows and 76,354 complete overlapping pairs. It verifies all 168 strategy comparisons and 504 seed-specific pairs. Recomputed values appear in `results/recomputed_pooled.csv`, `recomputed_by_seed.csv`, `recomputed_phasenet.csv` and `recomputed_intervals.csv`.

| Option | Additional calculation |
| --- | --- |
| `--data PATH` | Window-derived point estimates, seed results, position contributions, repeated picks and available PhaseNet errors |
| `--intervals primary` | Ten paired C and CZ intervals for the two CRLBD evaluation rules and three external fixed grids at 40 epochs |
| `--intervals figures` | 94 paired intervals and 120 individual intervals covering the main C and CZ results, six bins, BR segments, 19 dense offsets and both pair samples |

The full replay checks recomputed estimates against the sources used for rendering. The finer numerical precision in the CSVs matters when rounding differences. In the 40-epoch CZ comparison the restricted and expanded CRLBD windows give +0.033 s and −0.540 s respectively. The fixed-grid differences for California, the Pacific Northwest and Brazil are −0.837 s, −0.621 s and +1.768 s.

**Scope.** California PhaseNet is available at summary level. The companion contains window-level PhaseNet picks for the Pacific Northwest and BR. Paired PhaseNet intervals, sensitivity intervals outside the replay schedule and simulation calibration results remain archived estimates. The lower endpoint of the California Z-only 20-epoch trailing-bin interval was unverified and remains blank. See [Online Resource 3](resources/ESM_3/Guide.md) for the reason.

## Paper map

| Paper section | Implementation | Inputs and definitions |
| --- | --- | --- |
| §§2–3.1, Tables 1–2, Figs. 1–2 | [Window construction](windowing/windows.py), [native-rate filtering and orientation](windowing/resampling.py) | [Online Resource 1](resources/ESM_1/Guide.md) |
| §§3.2–3.3 | [Feature and TCN routines](windowing/core.py), [inference](predict.py), [training](train.py) | [Online Resource 2](resources/ESM_2/Guide.md), [36 selections](resources/ESM_2/selection.csv) |
| §§3.4–3.5, Fig. 3 | [Window and pair scoring](windowing/analysis.py), [resampling](windowing/intervals.py) | [Online Resource 3](resources/ESM_3/Guide.md) |
| §4, Table 3, Figs. 4–5 | [Tables](windowing/tables.py), [figures](windowing/figures.py) | [Online Resource 4](resources/ESM_4/Guide.md), [figure data](source_data) |

Figure 2 includes a demeaned excerpt of a vertical-component trace from [RESIF.CL](https://doi.org/10.15778/RESIF.CL). See [source credits and processing](PROVENANCE.md#figure-2-waveform).

The 32 CSVs in `resources/` retain the published package layout. The BR arm table occurs in both Resources 3 and 4. [Model instructions](MODELS.md) cover the optional `esin-tcn-heads.zip` archive, new waveform predictions and the training workflow. No model weights are needed for the paper replay.
