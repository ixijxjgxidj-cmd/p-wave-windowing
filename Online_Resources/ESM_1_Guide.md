# Online Resource 1: Seismic record selection, quality screening, and P-arrival window placement

This guide documents dataset provenance, waveform quality screening, subset splits, and P-arrival windowing rules across the four seismic archives (Sections 2.1–2.4, 3.1, and 3.4).

## 1. Counting units, window geometry, and pair definitions

Each record pairs one earthquake and one station with a three-component waveform and one cataloged reference P arrival. A single record can supply multiple evaluation windows. Every input window spans 30.00 s at 100 Hz (3,001 samples per component including both endpoints) in vertical-first order. Within-window arrival position equals reference P time minus window start time. Evaluation retains windows with reference arrivals between 0.07 and 29.93 s inclusive. Any window with a nonfinite sample or zero standard deviation in any component is excluded.

Cross-window consistency requires two valid fixed-grid windows from the same record with starts separated by exactly 15 s. Both windows must share the same reference arrival. All 70,562 dual-window California records and all 5,792 dual-window Brazilian records satisfy this requirement. Each dual-window record contributes two windows to timing evaluation and one pair to consistency evaluation. Neither the two Corinth Rift evaluation rules nor the Brazilian dense-shift recrops enter these fixed-grid pair counts.

## 2. Greece: Corinth Rift Laboratory Benchmark Dataset (CRLBD)

We used the public v1.0.1 release of the Corinth Rift Laboratory Benchmark Dataset (Spingos et al. 2026a, b; Zenodo DOI 10.5281/zenodo.21620238). The archive covers June 2018 through December 2024. Manual P arrivals from GI-NOA and SL-NKUA use `trace_P_arrival_sample` relative to `trace_start_time`. Records are indexed by `trace_name` and earthquakes by `source_id`.

Each 120 s record holds 12,000 samples per component at 100 Hz in digital counts (HH, EH and HN channels). We retained the original vertical-first channel order. The 224,573 records cover 13,918 earthquakes, 8 networks and 128 stations. More than 99% are within 100 km hypocentral distance. The reference P picks lie between 50 and 70 s.

The published release assigns whole earthquakes to official training (134,100 records; 8,350 earthquakes), development (22,746 records; 1,392 earthquakes), and test (67,727 records; 4,176 earthquakes) partitions. All 67,727 official test records were excluded from training, validation, and model design and evaluated once without retraining or adjustment using the 30 fixed primary checkpoints (Table 3b). To reserve an independent station subset for future benchmarking, each network–station code was hashed deterministically. Stations whose leading 64-bit integer digest was divisible by five were reserved. This filter removed 38,179 training records and 6,461 development records. The remaining archive contains 95,921 training records (8,350 earthquakes, 91 stations) and 16,285 development records (1,392 earthquakes, 87 stations), totaling 112,206 records across 9,742 earthquakes and 98 stations.

Sorting the 1,392 remaining development earthquakes by a deterministic identifier hash split them evenly. The first 696 earthquakes supply 8,306 validation records (82 stations) for checkpoint selection. The other 696 supply 7,979 held-out evaluation records (77 stations). Earthquakes are disjoint across subsets, whereas stations overlap: training shares 77 stations with validation and 74 with held-out evaluation, and validation shares 72 with held-out evaluation.

Closely spaced earthquakes produced 22 overlapping 120 s parent-record pairs at the same station across subsets. Twelve occurred between training and validation (maximum overlap 13.58 s), and ten occurred between training and held-out evaluation (maximum overlap 10.22 s). Zero parent overlaps occurred between validation and held-out evaluation, and zero extracted 30 s windows overlapped across subsets under any rule.

### 2.1 Restricted and expanded window draws

All sample indices begin at zero. Subtracting the target P sample from the parent P index sets the window start without padding. Both rules fit inside every 12,000-sample parent record.

1. **Restricted rule ($[3,27)$ s, samples 300–2,699):** We ordered training and development records separately by a deterministic hash of the split, earthquake and record identifiers. The zero-based rank modulo 12 assigned each record to a 2 s bin. The training quotas were 7,994 records for each of the first five bins and 7,993 for each of the other seven. A second hash modulo 200 set the sample offset within the bin. We split the development earthquakes after bin assignment.
2. **Expanded rule ($[0.07, 29.93]\text{ s}$, samples 7–2,993):** All 112,206 eligible record identifiers were sorted lexicographically. One NumPy PCG64 generator seeded with `2026120601` drew 112,206 uniform integers in `[7, 2993]` inclusive in one call. Under static single-window training, Strategy A uses one restricted window per training record and Strategy B uses one expanded window. Both strategies share identical restricted validation windows for primary checkpoint selection. Held-out evaluation scores every held-out record under both rules.

### 2.2 Matched held-out CRLBD interior-versus-edge record split

All 7,979 held-out CRLBD records (696 earthquakes, 77 stations) pair 1-to-1 between the restricted ($R$) and expanded ($E$) rules. Each matched pair shares identical record identifiers, reference P times, and event-equal weights ($w_{R,r} = w_{E,r}$). Zero paired records share an identical 30 s crop across rules. The mean absolute arrival shift $|p_{\text{rel},E} - p_{\text{rel},R}|$ is 9.075 s. Partitioning by expanded-rule arrival segment separates records remaining inside the interior under both rules from those placed near an edge under $E$ (Table S1.2).

## 3. California: 2025 California Earthquake Event Dataset (CEED)

We used the January–December 2025 subset of the California Earthquake Event Dataset (Zhu et al. 2025). AI4EPS compiled the release from the Northern California Earthquake Data Center (DOI 10.7932/NCEDC) and Southern California Earthquake Data Center (DOI 10.7909/C3WD3xH1). The 2025 subset was downloaded from Hugging Face (`AI4EPS/CEED`), and provenance records both the Hugging Face dataset release and the two contributing regional earthquake data centers. Catalog events are indexed by data center and identifier, so regional aliases can contribute two catalog events.

All 72,144 records carry `manual` evaluation mode across 20 networks and 1,157 stations. NCEDC contributes 36,798 records (9,463 catalog events), and SCEDC contributes 35,346 records (9,719 catalog events). Each 122.88 s record (12,288 samples at 100 Hz) provides calibrated ground velocity ($\mu\text{m s}^{-1}$; 64,341 records) or ground acceleration ($\mu\text{m s}^{-2}$; 7,803 records). Traces retain upstream ZNE or borehole Z12 horizontal orientations. Arrival eligibility uses `p_phase_time` minus `begin_time`, since rounded `p_phase_index` can differ by up to 5 ms.

Candidate starts at 0, 15, 30, 45, 60, 75, and 92.87 s produce 505,008 candidates, with the final start aligned to the record end. Of 143,563 candidates in 0.07–29.93 s, 1,721 lacked valid three-component support across 864 records. The remaining 141,842 windows cover 71,280 records (718 single-window and 70,562 dual-window) and 1,098 stations. They span 19,108 catalog events, grouped into 19,087 alias-linked clusters for resampling. Because the 92.87 s start yielded no retained windows, all 70,562 dual-window records have 15 s spacing. Roughly 98.7% of unweighted CEED evaluation windows have epicentral distances below 100 km.

## 4. Pacific Northwest: 2025 PNSN multi-network sample

The Pacific Northwest sample spans 8 January through 31 December 2025. It pairs University of Washington origin solutions and manual, reviewed P picks in USGS ComCat (DOI 10.5066/F7MS3QZH) with EarthScope FDSN waveforms and StationXML metadata. Sixteen primary ground-motion networks contributed, led by UW (DOI 10.7914/SN/UW), CC (DOI 10.7914/SN/CC), PB (borehole short-period), and UO (DOI 10.7914/SN/UO). Contributing sensors include broadband, short-period, and strong-motion instruments sampled natively at 40, 50, 100, 125, 200, and 500 Hz.

Traces not sampled at 100 Hz were resampled using a symmetric zero-phase Kaiser-windowed sinc finite-impulse-response filter ($\beta = 5.0$, `scipy.signal.firwin`). Resampling required complete observed-sample support across the 0.10–0.25 s filter half-width without padding or gap interpolation. Upsampled 40 Hz traces retain their 20 Hz Nyquist limit. After resampling, StationXML azimuths and dips rotated all traces to ZNE order, including 3,768 records with 1, 2, Z channels. Waveforms stayed in raw digital counts, and response metadata determined physical input units.

Candidate starts at −50, −20, +10, +40, and +70 s from origin time yielded 393,240 candidates from 78,648 earthquake–station pairs (4,705 earthquakes, 762 stations). Removing 32,168 numerically unusable candidates left 361,072 valid candidates across 72,590 records. Applying the arrival-range screen across all units removed 289,189 windows, leaving 71,883.

Filtering to physical ground motion removed 1,890 voltage windows and 287,674 out-of-range motion windows. This yielded 71,508 primary motion windows (66,904 velocity, 4,604 acceleration; 4,672 earthquakes; 716 stations; ~93.5% below 100 km). The 375 eligible voltage windows at `UW.RATT` form a voltage-channel evaluation subset. The 30 s stride permits at most one window per record.

## 5. Brazil: University of Brasília Seismic Network (BR)

The Brazilian sample spans January 2025 through October 2026 from the University of Brasília network (BR) within the Brazilian Seismographic Network (RSBR; Bianchi et al. 2018). Catalog picks, station metadata, and continuous waveforms come from IAG-USP FDSN web services. Reference picks link uniquely from preferred-origin P arrivals through `pickID`, with manual evaluation mode and unspecified evaluation status. Three northern hemisphere geographic exclusion boxes (32–42° N, 125–114° W; 41–50° N, 127–116° W; 34–42° N, 19–29° E) were applied. Restricting to 100 Hz broadband stations (HHZ, HHN, HHE in digital counts) within 30° epicentral distance yielded 6,244 raw pairs from 1,297 earthquakes across 14 stations. Continuous 150 s segments (−60 to +90 s around each pick) were requested.

### 5.1 Continuous quality screening, `BR.SGC2` exclusion, and `BR.ITTB` diagnostics

Continuous screening required all three channels, native 100 Hz sampling, no gaps or overlaps, finite samples, positive channel variance, and at least 45 s on each side. Across 6,244 raw pairs, 347 records failed: 182 missing channels, 78 gaps or overlaps, 84 zero-variance channels, and 3 insufficient spans. The 5,897 passing records span 13 stations with epicentral distances from 0.77° to 29.99° (median 20.92°). These 5,897 records form the common frame for fixed-grid and dense-shift analyses.

At `BR.SGC2`, 182 records lacked channels and 45 had gaps or overlaps. All 227 records failed screening (Table S1.3).

Second, `BR.ITTB` exhibited intermittent flat-vertical anomalies. In raw screening, 84 of 218 `BR.ITTB` records (38.5%) failed, all from a zero-variance channel. Across the other 12 stations, 0 of 5,799 records failed for zero variance. Short flat HHZ segments also persisted inside passing 150 s `BR.ITTB` traces. On the 15 s UTC grid, 101 of 268 candidate `BR.ITTB` windows (37.7%) failed variance screening. These 101 windows accounted for 100% of all fixed-grid exclusions, compared with 0 of 11,473 on the other stations.

Excluded `BR.ITTB` windows had median vertical SNR of 0.000 dB (IQR 0.000) and STA/LTA peak of 0.000. Their median spectral centroid was 0.000 Hz while horizontals remained live (median three-component SNR 2.162 dB). The 167 surviving `BR.ITTB` fixed windows (85 records, 1.01% weight, 1 sole event) also showed degraded vertical quality. Surviving median vertical SNR was 0.190 versus 2.054 dB (mean 1.165 vs. 3.780 dB), and median spectral centroid was 18.841 versus 2.239 Hz. Median three-component rectilinearity was 1.000 (IQR 0.002) versus 0.904 (IQR 0.167), despite similar distance (2,338.9 vs. 2,326.6 km) and magnitude (4.66 vs. 4.57). Leave-one-station-out results omitting `BR.ITTB` appear in Online Resource 4.

### 5.2 Fixed 15 s UTC grid and 19-position dense shifts

On the fixed 15 s UTC grid, 11,741 candidate windows fell inside 0.07–29.93 s (5,844 dual-window and 53 single-window records). Window-level variance screening removed 101 windows across 52 `BR.ITTB` records. Forty-nine records lost all windows, 56 retained one, and 5,792 retained two. The final fixed grid contains 11,640 windows across 5,848 records, 1,293 earthquakes, and 13 stations, plus 5,792 complete 15 s pairs from 1,292 earthquakes.

For within-record dense shifts, 2,000 records were sampled without replacement from the 5,897 passing continuous records before fixed-window variance exclusions. Proportional stratified sampling crossed station code with three epicentral distance bands (`<=10°`, `(10°, 20°]`, `(20°, 30°]`). Quotas used floor rounding (minimum 1), allocating remainders by largest fractional part with lexicographic station-then-distance tie-breaking. One NumPy PCG64 generator seeded with `20261212` drew the 2,000 records across 963 earthquakes.

Each sampled record was recropped at 19 target positions: 2 leading (1.0, 2.0 s), 11 interior (3.0–26.5 s), and 6 trailing (27.0–29.5 s). Window starts were rounded to the nearest 100 Hz sample, keeping realized arrivals within 5 ms of target. Variance screening removed 285 of 38,000 candidates, all at `BR.ITTB`. Fourteen records lost all 19 positions, one kept 9, and one kept 10 (the only two incomplete records), while 1,984 kept all 19. The final 37,715 valid windows cover 1,986 records (including 32 records and 589 windows at `BR.ITTB`) across 961 earthquakes and 13 stations. Of these 1,986 records, 1,967 also hold a complete fixed-grid pair.

## 6. Summary tables

### Table S1.1 Dataset screening funnel and retained evaluation counts

| Dataset and subset | Earthquakes | Stations | Records | Retained windows | Complete 15 s pairs |
|---|---:|---:|---:|---:|---:|
| CRLBD training (static) | 8,350 | 91 | 95,921 | 95,921 per strategy | — |
| CRLBD validation (shared restricted) | 696 | 82 | 8,306 | 8,306 | — |
| CRLBD held-out evaluation | 696 | 77 | 7,979 | 7,979 per rule | — |
| CEED fixed grid (California) | 19,108 | 1,098 | 71,280 | 141,842 | 70,562 |
| PNSN primary motion grid | 4,672 | 716 | 71,508 | 71,508 | — |
| PNSN `UW.RATT` voltage-channel subset | — | 1 | 375 | 375 | — |
| BR continuous passing records | — | 13 | 5,897 | — | — |
| BR fixed 15 s UTC grid | 1,293 | 13 | 5,848 | 11,640 | 5,792 |
| BR 19-position dense shifts | 961 | 13 | 1,986 | 37,715 | — |

*Note.* California events reflect separate NCEDC and SCEDC indexing (19,087 alias-linked clusters; 19,073 paired events). BR complete 15 s pairs span 1,292 earthquakes.

### Table S1.2 Matched held-out CRLBD record partition by expanded-rule arrival segment

| Matched subset | Records | Record share (%) | Full-sample weight (%) | Earthquakes | Stations | Mean $\lvert p_{\text{rel},E} - p_{\text{rel},R}\rvert$ (s) |
|---|---:|---:|---:|---:|---:|---:|
| All matched records | 7,979 | 100.00 | 100.00 | 696 | 77 | 9.075 |
| Matched interior ($E \in [3, 27)\text{ s}$) | 6,451 | 80.85 | 80.82 | 696 | 76 | 8.025 |
| Matched edge ($E \notin [3, 27)\text{ s}$) | 1,528 | 19.15 | 19.18 | 588 | 59 | — |
| — Leading edge ($E \in [0.07, 3)\text{ s}$) | 735 | 9.21 | 9.26 | 429 | 49 | — |
| — Trailing edge ($E \in [27, 29.93]\text{ s}$) | 793 | 9.94 | 9.91 | 448 | 53 | — |

### Table S1.3 BR station-level quality diagnostics for `BR.SGC2`, `BR.ITTB`, and the other 12 surviving stations

| Station group | Raw pairs | Continuous failures (cause) | Fixed-grid candidate / excluded windows | Surviving fixed windows (weight %) | Surviving median Z-SNR (dB) | Surviving median spectral centroid (Hz) | Surviving median 3C rectilinearity (IQR) |
|---|---:|---|---:|---:|---:|---:|---|
| `BR.SGC2` | 227 | 227/227 (182 missing ch.; 45 gap/overlap) | 0 / 0 | 0 (0.00%) | — | — | — |
| `BR.ITTB` | 218 | 84/218 (84 zero-variance ch.) | 268 / 101 (37.7%) | 167 (1.01%) | 0.190 | 18.841 | 1.000 (0.002) |
| Other 12 BR stations | 5,799 | 36/5,799 (33 gap/overlap; 3 span <45 s; 0 zero-variance ch.) | 11,473 / 0 (0.0%) | 11,473 (98.99%) | 2.054 | 2.239 | 0.904 (0.167) |

*Note.* Excluded `BR.ITTB` fixed windows (101/101) show median vertical SNR 0.000 dB, STA/LTA peak 0.000, spectral centroid 0.000 Hz, and three-component SNR 2.162 dB.

## 7. Accompanying CSV table directory

All accompanying tabular files use UTF-8 encoding with blank cells marking non-applicable stages:

- `screening.csv` and `channels.csv`: selection funnels, exclusion counts, and instrument or physical-unit groupings.
- `restricted_bins.csv` and `fixed_windows.csv`: 12-bin CRLBD sample bounds and single- versus dual-window pair counts.
- `ceed_starts.csv` and `pnsn_units.csv`: California candidate-start funnels and Pacific Northwest unit-screening counts.
- `br_catalog.csv`, `br_strata.csv`, `br_positions.csv`, and `br_support.csv`: BR distance screening, dense-shift strata allocations, 19 target offsets, and fixed-versus-dense support cross-tabulations.
