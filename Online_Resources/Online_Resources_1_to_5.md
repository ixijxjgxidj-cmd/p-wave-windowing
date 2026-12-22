# Supplementary Information (Online Resources 1–5)

**Manuscript:** *Effects of evaluation-window placement on MAE rankings of training strategies for P-wave picking*
**Journal:** *Earth Science Informatics* (Springer Nature)

The five resources follow the analyses in the article. The folders `Tables/OR1` through `Tables/OR5` contain the estimates and interval endpoints. We calculated differences before rounding.

## Contents

- **Online Resource 1:** Datasets, quality screening, window construction, and BR station diagnostics (Tables S1.1–S1.3)
- **Online Resource 2:** Features, models, training and checkpoint selection (Tables S2.1–S2.2)
- **Online Resource 3:** Paired comparisons, interval methods, the 126-test analysis and matched CRLBD records (Tables S3.1–S3.4)
- **Online Resource 4:** External benchmarks, position weights, pick drift and station omissions (Tables S4.1–S4.5; Figs. S1 and S2)
- **Online Resource 5:** Constant picks, marginal risk, threshold comparisons and training design (Tables S5.1–S5.8; Figs. S3 and S4)
- **Supplementary Figures:** High-resolution figures `Fig. S1` through `Fig. S4`

---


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

---


# Online Resource 2: Waveform features, picking models, training schedules, and checkpoint selection

This guide specifies conventional waveform features, frozen SeisLM-base representations, temporal convolutional network (TCN) and PhaseNet architectures, dynamic per-epoch cropping, checkpoint selection, and reproducibility limits (Sections 3.2 and 3.3).

## 1. Waveform normalization and 250-candidate temporal pooling

Each window contains 3,001 samples per component at 100 Hz, including both endpoints. In the formulas $Z,N,E$ denote the vertical and two horizontal input slots. The horizontal slots follow the upstream order except for the rotation in PNSN. For component $c$, let $r_c$ be the raw trace, $\mu_c$ its mean and $\sigma_c$ its population standard deviation. Set $\varepsilon = 10^{-10}$ and $\delta = 10^{-6}$. Then $x_c = (r_c - \mu_c)/(\sigma_c + \varepsilon)$ and $p_c = x_c^2$. Logarithms are natural unless marked $\log_{10}$.

Conventional channels are sampled at the 749 encoder token centers $g = 3 + 4j$ samples for $j = 0, \dots, 748$. For candidates $k = 0, \dots, 248$, each channel averages tokens $3k$, $3k+1$, and $3k+2$, placing candidate center $u_k = 7 + 12k$ samples (0.12 s step). Candidate 249 averages tokens 747 and 748 (samples 2,991 and 2,995), placing its center at sample 2,993 (0.10 s final step). Both conventional channels and frozen encoder representations share this pooling, with nonlinear terms computed before pooling.

## 2. Conventional channels (1–46) and omitted time features

Channels 1–41 are evaluated at each token center $g$, ordering three-component groups as $Z, N, E$:

- **Channels 1–2 (explicit time):** Normalized coordinate $t = 2g / 3000 - 1$ and $t^2$.
- **Channels 3–5 (log amplitude):** $A_c = \ln(\sigma_c + \varepsilon)$ in each record's native numerical scale.
- **Channels 6–14 (local log energy):** $E_c(w) = \ln(1 + \overline{p}_c(g; w))$ over centered windows of width $w \in \{5, 21, 101\}$ samples. Outer boundaries reflect so indices $-1$ and $3001$ map to $0$ and $3000$.
- **Channels 15–23 (before-and-after power ratios):** Let $P_c(a, b)$ be the mean of $p_c$ over $[a, b)$ clipped to $[0, 3001]$, dividing by $\max(1, \text{clipped length})$. Then $D_c(w) = \ln(P_c(g, g+w) + \delta) - \ln(P_c(g-w, g) + \delta)$ for $w \in \{10, 50, 200\}$, with $g$ in the later interval.
- **Channels 24–29 (causal STA/LTA ratios):** $R_c(s, l) = \ln(P_c(g-s+1, g+1) + \delta) - \ln(P_c(g-l+1, g+1) + \delta)$ for $(s, l) \in \{(10, 100), (50, 200)\}$. Both intervals end at $g$.
- **Channels 30–38 (energy–amplitude products):** $E_c(w) \cdot A_c$ for $w \in \{5, 21, 101\}$.
- **Channels 39–41 (energy–time products):** $E_c(21) \cdot t$ for $c \in \{Z, N, E\}$.

Waveform statistics and power terms use float64 precision. Channels 1–14 are cast to float32 before forming products (keeping float64 $A_c$ for amplitude products), giving float32 channels 1–41.

Channels 42–46 compute multiband envelope and polarization features via the DKPN signal processor. Each float32 trace is demeaned and divided by its population standard deviation plus $\varepsilon$. A seven-band forward ObsPy Butterworth filter runs with one corner parameter and band edges $0.375 \times 2^b$ to $0.75 \times 2^b$ Hz ($b = 0, \dots, 6$). Filtering runs without taper, reverse pass, or linear detrend, yielding $y_{cb}(n)$.

Define recursive smoothing $L(v)(n) = v(n)/400 + (399/400)L(v)(n-1)$ with zero initial state. Each band computes $q = y_{cb}^2$ and $H_{cb} = q / (L(\sqrt{L(q^2)}) + \delta)$, zeroing $H_{cb}$ on samples 0–399 while keeping filtered traces intact. At each sample, let $b_c$ be the smallest band maximizing $H_{cb}$, set $b^* = \max(b_Z, b_N, b_E)$, and read $V = y_{Z,b^*}$ and $h = \sqrt{y_{N,b^*}^2 + y_{E,b^*}^2}$. Scaling $S(v) = v / (\text{std}(v) + \varepsilon)$ over all 3,001 samples without demeaning yields:

- **Channels 42–44:** $S(F_c)$, where $F_c = \log_{10}(1 + \max_b H_{cb})$ (zero on samples 0–399).
- **Channel 45:** Unscaled incidence $I = \operatorname{atan2}(V, h) / (\pi / 2)$ when $\max_n h(n) > \max_n V(n) / 1000$, and zero otherwise.
- **Channel 46:** $S(M)$, where $M = \log_{10}(1 + \sqrt{h^2 + V^2})$.

The explicit-time ablations omit five channels: 1-based channels 1, 2, 39, 40, and 41 ($t$, $t^2$, and $E_Z(21)t, E_N(21)t, E_E(21)t$). Omission reduces input width from 46 to 41 for C and from 286 to 281 for CZ, removing 160 projection parameters in each case. Remaining channels reuse the original training-set standardization scalers unchanged.

## 3. Frozen SeisLM-base representation and feature standardization

The Z representation uses the public SeisLM-base encoder (`ltlltl2006/seislm-base`; Liu et al. 2024) with 11,359,568 frozen parameters. Standardized float64 traces $x_c$ are cast to float32 and encoded in evaluation mode without gradients. Two stride-2 convolutions of width 3 establish the 749-token grid, outputting 240 channels pooled identically to C. Fused CZ places the 46 conventional channels before the 240 encoder channels (286 total).

Pooled features were cached in float16 and cast back to float32 before scaling. A 16-record comparison against uncached float32 extraction showed zero difference for C and float16 quantization spacing for Z. Channel-wise means $m$ and scales $d$ were accumulated in float64 over all 95,921 restricted CRLBD training records and 250 candidates equally, replacing $d \le 10^{-6}$ by 1. Stored in float32, $(v - m)/d$ was applied unchanged to both strategies and all evaluation panels without refitting.

## 4. TCN architecture, training ablations, and same-environment comparison

All TCN pickers transpose each $250 \times D$ sequence to channels-first layout. A biased width-1 projection maps $D$ channels to 32 hidden channels followed by exact GELU activation. Eight residual blocks follow with dilations $1, 2, 4, 8, 16, 32, 64$, and $128$. Each block computes $\operatorname{GELU}(h + \operatorname{Conv1D}_3(h))$ with symmetric zero padding equal to its dilation, stride 1, and no dropout or normalization.

The nominal receptive field spans 511 candidates, so symmetric zero padding retains implicit boundary cues even without explicit time features. A biased width-1 linear layer outputs one logit per candidate, and the earliest maximum defines the pick. Total parameters equal $32(D+1) + 8 \times 32(3 \times 32 + 1) + 33$ (Table S2.1).

Gaussian soft targets proportional to $\exp(-0.5((u_k - p)/10)^2)$ over the 250 candidates are trained with event-weighted cross-entropy. Each record weight equals $N / (J n_e)$, where $N = 95{,}921$, $J = 8{,}350$, and $n_e$ counts earthquake $e$'s training records. Optimization uses AdamW (learning rate $0.001$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-8}$, weight decay $0.0001$; foreach, fused, and capturable disabled).

Training uses batch size 64 (1,499 updates per epoch including the final partial batch) and global L2 gradient clipping at 5. Seeds `20261106`, `20261107`, and `20261108` initialize Python, NumPy, PyTorch, and per-epoch row permutations under deterministic float32 settings. Each run continues from epoch 20 through epoch 40 with saved states, selecting the earliest minimum event-equal validation MAE within each budget.

In a repeat of the six C fits without time, only one fit matched both the archived epoch and validation MAE. For the first seed of A, the repeat selected epoch 21 (0.459 s) and the earlier fit selected epoch 27 (0.458 s). We therefore compared full C and C without time within one session.

All 12 models—6 full-feature C and 6 C without time across Strategies A and B and three seeds—were trained from scratch in a single unified session. The runtime used Python 3.13.18, PyTorch 2.14.1, and NumPy 2.4.6. Deterministic algorithms were enabled in float32 precision. All 12 runs used seed-initialized weights and followed all 480 per-epoch permutations of the TCN training schedule. Inference in the training and scoring environments produced identical picks across CRLBD and BR, while verified scoring-environment picks scored CEED and PNSN.

The CZ session covered full CZ, CZ without time and CZ, interior-augmented B (halved edge weight; archived key `CZ_match` / `CZ_matched_count`). That interior-augmented run shared the same A checkpoints. We kept every B crop and added the paired A crop for the 18,868 records with B at an edge. This raised the number of distinct records with an interior crop from 77,053 to 95,921 and the total number of windows to 114,789. With a batch size of 64, updates per epoch rose from 1,499 to 1,794 (+19.7%). Each of the two crops received half the record weight. This halved the weight assigned to edge crops.

## 5. Static and dynamic per-epoch PhaseNet training

We used PhaseNet (Zhu and Beroza 2019) from SeisBench 0.12.3 (Woollam et al. 2022; 268,443 parameters). We standardized each component of the vertical-first input over 3,001 samples using sample standard deviation (correction 1). The classes are noise (N), P and S. The targets have $\sigma = 10$ samples (0.10 s). Where S picks were absent (39,157 training, 3,421 validation and 3,206 held-out records), we used N + S as the non-P probability.

Optimization used Adam (learning rate $0.001$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-8}$, weight decay 0; fused and foreach disabled). Training ran for 40 epochs with batch size 64 (1,499 updates/epoch) and event-weighted cross-entropy in float32 precision. Primary forced picking selects the earliest maximizing P sample in `[7, 2993]`; the secondary decoder searches `[0, 3000]`.

Dynamic per-epoch cropping crossed static versus dynamic training with Strategies A and B across the three paired seeds. Across 95,921 records, 40 epochs, and 6 dynamic models, dynamic training exposed **23,021,040** freshly cropped windows using the identical per-seed record permutation order. Each epoch generated fresh window starts via a PCG64 stream keyed by seed, epoch, and strategy.

Strategy A randomly permuted the exact training bin quotas (7,994 in the first five 2 s bins; 7,993 in the last seven) and sampled uniformly inside each bin. Strategy B drew uniformly in `[7, 2993]` inclusive without clipping or padding. Over 40 epochs, mean distinct starts per record reached **39.68** (diversity 0.9919; 100.00% interior) for Strategy A. Strategy B reached **39.74** distinct starts per record (diversity 0.9935; 80.33% interior, 9.83% leading, 9.84% trailing).

## 6. Symmetric 40-epoch expanded-window checkpoint selection (PhaseNet and TCN)

All 480 saved PhaseNet checkpoints (epochs 1–40 inclusive across all 6 static and 6 dynamic runs) were evaluated on expanded validation windows. Expanded crops for the 8,306 CRLBD validation records changed 8,302 of 8,306 window starts relative to restricted validation. Selecting the earliest minimum event-equal validation MAE shifted the selected epoch in **11 of 12** models (Table S2.2). Only dynamic Strategy B seed `20261107` remained unchanged at epoch 38. Neither held-out nor external records informed selection.

To eliminate the asymmetry between full 40-epoch PhaseNet selection (12 runs, 480 checkpoints) and the earlier two-budget TCN check, we trained a single-session 40-epoch TCN suite covering C, Z and CZ across both strategies and all three canonical seeds (18 runs, 720 saved checkpoints) on deterministic CPU FP32 with identical channel scalers, batch order and AdamW hyperparameters. Every epoch 1–40 was scored on both the 8,306 restricted and 8,306 expanded validation windows using earliest-minimum tie-breaking; held-out evaluation records were never accessed during training or selection (`audit_accessed = 0` across all 720 rows of `TCN_40ep_validation_curves.csv`). Reloading each selected checkpoint from disk reproduced its saved validation MAE exactly across all 18 runs. Compared with the archived `CZ_match` and `CZ_static` single-session runs, batch order matched identically across all 240 epochs, four of six runs were bit-identical across all 40 epochs, and two `CZ` Strategy B runs (`20261106`, `20261108`) differed by 2.9e-5 in epoch-1 training loss from multithreaded FP32 reduction order before diverging on late-epoch validation plateaus.

Full 40-epoch expanded validation changed the selected epoch in all 18 TCN runs (Table S2.2), shifting every Strategy A run to an earlier epoch (C: 34, 13, 27 to 17, 6, 6; Z: 18, 21, 15 to 3, 2, 3; CZ: 9, 19, 24 to 5, 3, 2) and making smaller adjustments to Strategy B (C: 28, 20, 35 to 29, 37, 31; Z: 16, 25, 25 to 10, 18, 27; CZ: 19, 18, 27 to 14, 16, 29). Applying the legacy two-budget rule (comparing only the 20- and 40-epoch restricted winners) inside the same 18 trajectories changed only four of nine two-candidate runs and matched zero of the 18 full 40-epoch optima (`TCN_40ep_checkpoint_selection.csv`). In the earlier baseline archive (`TCN_expanded_validation_selection.csv`), five of 12 C and CZ trajectories reached their 40-epoch minimum by epoch 20 (epochs 12, 13, 20, 14 and 19), leaving 19 distinct checkpoints across 12 runs; expanded validation changed four of seven two-candidate runs, and all eight C and 16 CZ candidate combinations preserved the CRLBD reversal and BR sign.

## 7. Static PhaseNet epoch-1 replay limitation and pretraining metadata comparison

We repeated the first epoch for static PhaseNet A (seed 20261106) twice. Both repeats matched the initial weights, batch order and post-epoch PyTorch random state. Their validation MAEs were 0.425 and 0.396 s; the archived value was 0.422 s. The second repeat gave a training loss of 0.1262, compared with 0.1266 in the archived fit.

The epoch-1 weights differed between fits. We retained the six archived static models. Repeating inference with the six static and six dynamic checkpoints reproduced the saved probabilities and validation scores.

Station overlap between the 23 BR screening sites and current SeisBench metadata was evaluated across all eight SeisLM-base pretraining sources (Liu et al. 2024). No network code, network–station pair, or bare station code matched BR. Among located sites (earth radius 6,371.0088 km), the nearest pretraining station lay approximately 197 km away, with none within 10 km.

Because 25 GEOFON keys and 12 OBST2024 keys lack coordinates and historical 2024 trace lists are unavailable, this finding covers examined metadata only. Regional network overlap exists in the Pacific Northwest (UW, CC, PB, UO; Ni et al. 2023), while all external events postdate the 2024 model release. Baseline TCN runs have partial dependency logs, whereas the same-environment explicit-time ablation, PhaseNet runs, and figure environment carry complete inventories.

## 8. Summary tables

### Table S2.1 Model architectures, input widths, and trainable parameter counts

| Model family | Input channels ($D$) | Trainable parameters | Frozen encoder parameters | Output grid |
|---|---:|---:|---:|---|
| TCN conventional (C) | 46 | 26,369 | 0 | 250 candidates (0.07–29.93 s) |
| TCN conventional without time | 41 | 26,209 | 0 | 250 candidates (0.07–29.93 s) |
| TCN frozen representation (Z) | 240 | 32,577 | 11,359,568 | 250 candidates (0.07–29.93 s) |
| TCN fused (CZ) | 286 | 34,049 | 11,359,568 | 250 candidates (0.07–29.93 s) |
| TCN fused without time | 281 | 33,889 | 11,359,568 | 250 candidates (0.07–29.93 s) |
| PhaseNet (static and dynamic) | 3 (vertical first) | 268,443 | 0 | 3,001 samples (100 Hz) |

### Table S2.2 Full 40-epoch PhaseNet and TCN checkpoint selection under restricted-A versus expanded-B validation

| Regime and strategy | Seed | Restricted-A epoch | Restricted-A val MAE (s) | Expanded-B epoch | Expanded-B val MAE (s) | Epoch changed? |
|---|---:|---:|---:|---:|---:|---|
| Static A | 20261106 | 10 | 0.292 | 9 | 0.807 | Yes |
| Static A | 20261107 | 16 | 0.308 | 9 | 0.762 | Yes |
| Static A | 20261108 | 13 | 0.296 | 3 | 0.709 | Yes |
| Static B | 20261106 | 15 | 0.378 | 16 | 0.461 | Yes |
| Static B | 20261107 | 6 | 0.359 | 7 | 0.437 | Yes |
| Static B | 20261108 | 15 | 0.338 | 10 | 0.451 | Yes |
| Dynamic A | 20261106 | 40 | 0.261 | 12 | 0.725 | Yes |
| Dynamic A | 20261107 | 34 | 0.259 | 10 | 0.729 | Yes |
| Dynamic A | 20261108 | 40 | 0.254 | 28 | 0.691 | Yes |
| Dynamic B | 20261106 | 38 | 0.292 | 40 | 0.373 | Yes |
| Dynamic B | 20261107 | 38 | 0.313 | 38 | 0.395 | No |
| Dynamic B | 20261108 | 19 | 0.316 | 32 | 0.372 | Yes |
| TCN C A | 20261106 | 34 | 0.451 | 17 | 1.141 | Yes |
| TCN C A | 20261107 | 13 | 0.448 | 6 | 1.205 | Yes |
| TCN C A | 20261108 | 27 | 0.436 | 6 | 1.311 | Yes |
| TCN C B | 20261106 | 28 | 0.529 | 29 | 0.662 | Yes |
| TCN C B | 20261107 | 20 | 0.533 | 37 | 0.662 | Yes |
| TCN C B | 20261108 | 35 | 0.541 | 31 | 0.673 | Yes |
| TCN Z A | 20261106 | 18 | 0.294 | 3 | 0.661 | Yes |
| TCN Z A | 20261107 | 21 | 0.290 | 2 | 0.710 | Yes |
| TCN Z A | 20261108 | 15 | 0.295 | 3 | 0.703 | Yes |
| TCN Z B | 20261106 | 16 | 0.347 | 10 | 0.403 | Yes |
| TCN Z B | 20261107 | 25 | 0.341 | 18 | 0.414 | Yes |
| TCN Z B | 20261108 | 25 | 0.348 | 27 | 0.420 | Yes |
| TCN CZ A | 20261106 | 9 | 0.293 | 5 | 0.763 | Yes |
| TCN CZ A | 20261107 | 19 | 0.293 | 3 | 0.749 | Yes |
| TCN CZ A | 20261108 | 24 | 0.296 | 2 | 0.712 | Yes |
| TCN CZ B | 20261106 | 19 | 0.351 | 14 | 0.417 | Yes |
| TCN CZ B | 20261107 | 18 | 0.338 | 16 | 0.404 | Yes |
| TCN CZ B | 20261108 | 27 | 0.334 | 29 | 0.413 | Yes |

*Note.* All 1,200 checkpoints (epochs 1–40 inclusive across 12 PhaseNet runs [480 checkpoints] and 18 single-session TCN runs [720 checkpoints]) were scored on both 8,306-record validation sets (`E5_validation_curves.csv` and `TCN_40ep_validation_curves.csv`). Held-out evaluation records were never accessed during selection.

## 9. Accompanying CSV table directory

Accompanying UTF-8 tables document all model and runtime metadata:

- `features.csv`, `grid.csv`, and `parameters.csv`: 46 channel definitions, 250-candidate token spans, and parameter breakdowns.
- `selection.csv` and `overlap.csv`: per-seed selected epochs, validation MAEs, and SeisLM-base pretraining metadata comparisons.
- `software.csv` and `figure_environment.csv`: software and figure preparation for the original analyses.
- `checkpoint_selection.csv`, `TCN_expanded_validation_selection.csv`, `TCN_40ep_checkpoint_selection.csv`, `TCN_40ep_validation_curves.csv`, `E5_checkpoint_selection.csv`, `E5_validation_curves.csv` and `E5_epoch_exposure_statistics.csv`: retained epochs, full 40-epoch validation curves, validation errors and crop counts.

---


# Online Resource 3: Paired MAE contrasts and uncertainty

`crossed_results.csv` contains the paired changes in Section 4.1. `holm_126_family.csv` contains one row per distinct test. `paired.csv` retains all 144 original rows, including unsupported segments and duplicate labels.

## 1. Scoring conventions, arrival bins, and weighting

Strategy A restricts training P arrivals to $[3, 27)\text{ s}$, whereas Strategy B expands them across $[0.07, 29.93]\text{ s}$. Model inputs include conventional features (C), frozen SeisLM-base representations (Z), fused features (CZ), static PhaseNet, and dynamic per-epoch PhaseNet. All paired comparisons score Strategies A and B on identical windows. Metrics average per-seed errors equally across seeds `20261106`, `20261107`, and `20261108`. Contrasts follow $\Delta = \text{MAE}(B) - \text{MAE}(A)$ in seconds. Negative values favor Strategy B for timing errors, whereas positive values favor Strategy B for hit, detection, and success rates.

Within each evaluation panel, hierarchical event-equal weights assign $w_i = 1 / (E R_e W_{er})$ to window $i$ of record $r$ from earthquake $e$. Every earthquake therefore receives equal weight regardless of station count or dual-window repetition. Reference arrivals fall into six bins: leading edge $[0.07, 3)\text{ s}$, trailing edge $[27, 29.93]\text{ s}$, and four interior intervals. The interior bins span $[3, 4)$, $[4, 8)$, $[8, 12)$, and $[12, 27)\text{ s}$. Conditional bin metrics recompute hierarchical weights strictly within subset $g$. Full-sample additive contributions $K_g = \sum_{i \in g} w_i d_i$ retain original full-sample weights so $\sum_g K_g = \Delta$ exactly.

For 15 s overlapping pairs, each model's two picks map onto a common absolute time axis before taking their absolute difference per seed and averaging across seeds. California renormalizes full-sample record weights across its 70,562 complete pairs. Recomputing strict event-equal pair weights across California's 19,073 paired earthquakes shifts 40-epoch CZ $\Delta$ by only $-0.616\text{ ms}$. Brazil uses strict event-equal pair weights across its 5,792 pairs from 1,292 earthquakes.

## 2. Original comparisons and the 126-test Holm analysis

The two prespecified comparisons concerned C and CZ at 40 epochs on expanded CRLBD windows. They used 5,000 paired samples of 696 earthquakes drawn with replacement. The 1.25th and 98.75th percentiles gave Bonferroni 97.5% limits for each of the two contrasts: C −0.630 s [−0.719, −0.543] and CZ −0.540 s [−0.632, −0.456]. The original restricted-window summaries used the same levels (`pooled_results.csv`).

The later multiplicity analysis was exploratory. Its protocol defined the family after the main results were known and before the supplementary calculation (`PROTOCOL.md`; `Statistics_EN.md`). It compares B with A for C, CZ and Z at 20 and 40 epochs. Expanded CRLBD, CEED, PNSN, BR fixed and BR dense each contribute six models times four contrasts: overall, leading, interior and trailing. Restricted CRLBD contributes six overall comparisons. Its interior duplicates the overall sample and its two edges are empty. Thus $5 \times 6 \times 4 + 6 = 126$ distinct tests enter one family. PhaseNet, the change across rules, the ablations and other endpoints lie outside this family.

For each MAE contrast we tested a zero difference using the centered two-sided bootstrap (Davison and Hinkley 1997). Let $k$ count draws with $|\Delta^* - \Delta| \ge |\Delta|$. The raw probability is $(1+k)/(1+m)$, where $m$ counts valid draws. All 126 tests had $m = 10,000$. We ordered the raw probabilities from smallest to largest. At rank $j$ we multiplied the probability by $127-j$, took the running maximum and capped it at one (Holm 1979). The family-wise level was 0.05. The table gives the two MAEs, difference, pointwise interval, $m$, $k$, raw and adjusted probabilities and decision for every test.

In all, 101 of the 126 adjusted probabilities were at most 0.05. The following counts refer to that family:

- **CRLBD, overall.** All six expanded comparisons met the criterion (adjusted $p = 0.0126$ each), compared with none of the six restricted comparisons ($p = 0.3114$–0.4016). At 40 epochs the expanded pointwise 95% intervals were [−0.663, −0.415] s for CZ and [−0.780, −0.494] s for C. On restricted windows CZ gave +0.033 s [−0.001, +0.080] ($p = 0.4016$) and C gave +0.074 s [+0.024, +0.143] ($p = 0.3264$).
- **External fixed grids.** All 18 overall comparisons met the criterion. Adjusted $p$ was 0.0126 for each PNSN and BR comparison and for five CEED comparisons. It was 0.0310 for CEED C at 40 epochs. In the BR trailing segment CZ at 40 epochs gave −4.074 s [−5.859, −1.585] with adjusted $p = 0.0525$.
- **BR dense grid.** All six overall estimates were positive. Both CZ budgets had adjusted $p = 0.0126$. For C and Z the adjusted values ranged from 0.0924 to 0.4016. The table includes the remaining segment comparisons as well as these overall results.

## 3. Resampling by analysis

For crossed resampling, let $u_e$ and $v_s$ be independent Poisson(1) counts for earthquakes and stations. We shared the counts across all quantities in each paired comparison. CEED has 19,108 catalog keys in 19,087 groups at 1,098 stations. Potential aliases share an earthquake count. Only the 71,508 ground-motion windows enter the primary PNSN estimate. Including 375 voltage-channel windows changed CZ by +1.293 ms [−5.783, +5.752].

**Fixed base weights (unified primary schedule).** We formed $a_i = w_i u_e v_s$ and divided by the sum of $a_i$ over the sample. We defined the sample and calculated $R_e$ and $W_{er}$ before drawing counts. A conditional comparison starts with weights for its own subset; an additive contribution uses the full-panel denominator. For standardized estimates we normalized the draw weights within each supported bin before applying the target shares. A valid draw supplies positive mass for every required denominator and a finite contrast (for $p^*$, draws that fail to cross in $[0, 1]$ are mapped to $>100\%$ or $<0\%$ in the unconditional intervals of Table 5 and Online Resource 4). We kept the valid draws without replacing empty draws and interpolated linearly between ordered values for percentile limits.

**Unified schedule across all main and supplementary tables.** All reported intervals in the main manuscript and Online Resources 3–5 (Tables 3–5, Figs. 3–6, Tables S3.1–S3.3, Table S4.3, Tables S5.2–S5.3, Tables S5.5–S5.7, BR 19-position curves and overlapping pairs in Fig. S2, BR 6-bin position summaries, and the matched-session CZ BR conditional interior check) use the unified 10,000-draw fixed-base-weight crossed schedule so that every network, model, and sensitivity table shares one consistent resampling rule.

**Reading the intervals.** The 95% limits are pointwise percentiles, conditional on the fitted checkpoints. Holm adjustment applies to the test probabilities. The principal schedules are as follows:

- **Unified 10,000 crossed draws with fixed base weights.** All active main-text and supplementary interval tables use canonical PCG64 seeds 2026121701 (CRLBD), 2026121702 (BR), 2026121703 (CEED), and 2026121704 (PNSN), covering the 126-test Holm family, CRLBD development and official-test contrasts (Tables 3a–b, S3.1–S3.2), external contrasts (Table 4, Fig. 3b, Tables S3.2–S3.3, S5.7), BR distance–SNR groups (Fig. S1), reweighting and unconditional $p^*$ intervals (Table 5), station omissions (Fig. 5c), BR 19-position curves and overlapping pairs (Table S4.3, Fig. S2), BR 6-bin position summaries (`br_6bin_positions_unified_10k.csv`), marginal-geometry decompositions (Tables S5.2–S5.3), 14-threshold and matched-detection PhaseNet curves across all five panels (Tables S5.5–S5.6), and the matched-session CZ BR conditional interior check (`cz_match_br_interior_unified_10k.csv`). Each within-station interval uses 10,000 earthquake-only Poisson draws. The 10,000-draw CRLBD comparisons share identical earthquake and station counts across paired evaluation windows.
- **Archived provenance files.** Historical comparison files (`old_vs_crossed_intervals.csv`, `older_E5_event_paired_intervals.csv`, `older_E8_event_paired_intervals.csv`) remain in the table directory for provenance only alongside the unified 10,000-draw outputs.

**Endpoint and coverage checks.**

Alternative interval schemes (crossed multinomial, one-axis Poisson, and two-way cluster variance CGM) appear in `alternative_intervals.csv`. For California 20-epoch Z at $[27, 29.93]\text{ s}$ (23,017 windows, $\Delta = -4.571\text{ s}$), the 10,000-draw lower limit was $-4.774\text{ s}$. Independent 2,000-draw and 100,000-draw resamples yielded a lower limit of $-4.751\text{ s}$ and an interval of $[-4.769, -4.274]\text{ s}$, respectively. All four endpoint $z$ scores stayed below the 160-endpoint threshold of 3.605, attributing the gap to Monte Carlo variance.

Simulation calibration across 300 synthetic datasets on observed earthquake–station graphs (400 inner draws per replicate) assessed nominal-95% coverage. Empirical coverage reached 89.3% in California (`record_donors`), 94.7% in PNSN (`weighted_margin`), and 92.0% for BR centered feature contrasts (`centered_cells`). Conditional descriptive intervals therefore reflect cluster structure and do not guarantee exact 95% coverage on sparse-station panels.

## 4. Matched-record CRLBD interior-versus-edge decomposition (Layers 1–4)

All 7,979 held-out CRLBD records (696 earthquakes, 77 stations) pair 1-to-1 across restricted ($R$) and expanded ($E$) rules with identical event-equal weights ($w_{R,r} = w_{E,r}$). Partitioning by expanded-rule arrival segment yields 6,451 matched interior records ($E \in [3, 27)\text{ s}$; 80.82% weight). The remaining 1,528 matched edge records ($E \notin [3, 27)\text{ s}$; 19.18% weight) comprise 735 leading and 793 trailing records. Four analytical layers decompose the window-rule interaction across all eight evaluated models (Table S3.1):

1. **Interior.** A had lower MAE under both rules in all eight models and all 24 seed comparisons. After recomputing weights on the 6,451 records, the change ranged from −0.025 to +0.021 s. Each interval included zero.
2. **Edges.** For the same 1,528 records, the restricted difference ranged from +0.072 to +0.145 s and the expanded difference from −3.664 to −2.511 s. The paired change ranged from −3.572 to −2.862 s in the five primary models and from −3.810 to −2.598 s in all eight. For the 793 trailing and 735 leading records the ranges were −5.067 to −3.347 s and −2.206 to −0.398 s, respectively.
3. **Standardization.** All 12 bins contained arrivals under both rules: 518–566 records per bin under R and 504–599 under E. Bin weights ranged from 7.73% to 8.98% under R and 7.65% to 9.39% under E. Maximum multipliers were 1.090 for equal weights and 1.077 for the empirical average (effective sample sizes 4,769–4,783). The largest change from uniform standardization was 0.002524 s. Standardized interactions ranged from −0.025 to +0.022 s. All eight intervals included zero and the ranking stayed the same in all 24 seed comparisons.
4. **Full-sample decomposition.** With the full record weights, $H_L + H_I + H_T = I_{\text{all}}$ (Eq. 3). The edge share ranged from 96.33% to 102.86% across models and from 94.81% to 105.31% across individual fits. The interior share ranged from −2.86% to +3.67%. Its interval included zero for each model. Each recrop changes both arrival position and the visible signal.

### Table S3.1 Matched CRLBD comparisons and contributions to the change in ranking

| Model | Interior change [95% interval] (s) | 12-bin change (ms) | Edge change (s) | Leading (%) | Interior (%) | Trailing (%) | Both edges (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C (40 epochs) | +0.005 [−0.076, +0.081] | +2.52 | −3.572 | +31.22 | −0.68 | +69.45 | 100.68 |
| CZ (40 epochs) | +0.018 [−0.033, +0.071] | −0.58 | −2.993 | +11.55 | −2.55 | +91.00 | 102.55 |
| Z (40 epochs) | +0.021 [−0.030, +0.081] | +0.63 | −2.871 | +9.88 | −2.86 | +92.99 | 102.86 |
| Static PhaseNet | −0.025 [−0.079, +0.021] | +0.51 | −2.881 | +30.64 | +3.67 | +65.69 | 96.33 |
| Dynamic PhaseNet | −0.004 [−0.047, +0.039] | −0.68 | −2.862 | +40.10 | +0.56 | +59.33 | 99.44 |
| C (20 epochs) | −0.001 [−0.075, +0.072] | +0.80 | −3.810 | +31.16 | +0.13 | +68.71 | 99.87 |
| CZ (20 epochs) | +0.015 [−0.029, +0.062] | −0.07 | −2.806 | +7.62 | −2.40 | +94.78 | 102.40 |
| Z (20 epochs) | +0.011 [−0.044, +0.073] | +0.20 | −2.598 | +7.76 | −1.91 | +94.15 | 101.91 |

*Note.* The interior and edge columns use separate subsets (6,451 and 1,528 records). The 12-bin column is the standardized minus unstandardized interior interaction in milliseconds. The final four columns divide full-sample contributions by the interaction for all 7,979 records. The interval is pointwise, from 10,000 crossed draws. Totals use unrounded terms.

## 5. Complete static and dynamic PhaseNet external contrasts

We searched samples 7–2,993 and, separately, all 3,001 samples (Table S3.2). The largest change in the strategy contrast was 0.0022 s for dynamic PhaseNet on the fixed BR grid. Static B had lower MAE in each seed in CEED (−0.476, −0.662, −0.515 s) and PNSN (−0.366, −0.540, −0.457 s). In CEED, pooled $w_i/3$ Q95 fell from 10.347 to 5.870 s and the forced 0.5 s hit rate rose from 78.29% to 88.94%. Errors over 5 s fell from 8.95% to 5.44%.

In PNSN, pooled $w_i/3$ Q95 fell from 8.490 to 4.950 s and the hit rate rose from 78.30% to 86.99%. Errors over 5 s fell from 8.91% to 4.98%. All forced-pick quantiles across Online Resources 3 and 4 pool three-seed errors at weight $w_i/3$ (or reweighted $w'_i/3$), and thresholded conditional quantiles pool detected-window errors at equal-seed normalized weights $w_i/(3 D_k)$ (`e7_us_static_phasenet_pooled_quantiles.csv`).

Dynamic cropping lowered MAE for both strategies on CRLBD, CEED and PNSN. The difference narrowed from −0.551 to −0.395 s in CEED and from −0.454 to −0.334 s in PNSN. In BR it widened from +2.260 to +3.214 s on the fixed grid and from +0.715 to +1.662 s on the dense grid.

With static crops, B lowered MAE at both edges in CEED and PNSN. Interior MAE rose by 0.169 and 0.072 s, respectively (Table S3.3). In the four interior bins, in order of increasing arrival time, the differences were +0.466, +0.349, +0.250 and +0.069 s in CEED. In PNSN they were −0.150, +0.027, +0.205 and +0.076 s. At the leading edge, pooled $w_i/3$ Q95 rose from 23.77 to 27.53 s in CEED and from 21.47 to 27.80 s in PNSN. At $\tau = 0.30$, B increased detection, unconditional success and conditional hit rate in both networks and reduced conditional MAE (Table S3.4).

### Table S3.2 Static and dynamic PhaseNet forced-pick MAE across all six panels (s)

| Panel (windows) | Decoder | Static A | Static B | Static $\Delta$ [95% interval] | Dynamic A | Dynamic B | Dynamic $\Delta$ [95% interval] |
|---|---|---:|---:|---|---:|---:|---|
| CRLBD restricted (7,979) | `[7, 2993]` | 0.267 | 0.344 | +0.077 [+0.031, +0.143] | 0.247 | 0.297 | +0.050 [+0.017, +0.092] |
| CRLBD restricted (7,979) | `[0, 3000]` | 0.267 | 0.344 | +0.077 [+0.031, +0.143] | 0.247 | 0.297 | +0.050 [+0.017, +0.092] |
| CRLBD expanded (7,979) | `[7, 2993]` | 0.899 | 0.400 | −0.499 [−0.612, −0.397] | 0.844 | 0.339 | −0.506 [−0.622, −0.401] |
| CRLBD expanded (7,979) | `[0, 3000]` | 0.898 | 0.400 | −0.498 [−0.613, −0.396] | 0.844 | 0.339 | −0.505 [−0.621, −0.401] |
| CEED fixed (141,842) | `[7, 2993]` | 1.494 | 0.944 | −0.551 [−0.635, −0.467] | 1.285 | 0.890 | −0.395 [−0.487, −0.301] |
| CEED fixed (141,842) | `[0, 3000]` | 1.496 | 0.944 | −0.552 [−0.636, −0.467] | 1.286 | 0.891 | −0.395 [−0.487, −0.301] |
| PNSN fixed (71,508) | `[7, 2993]` | 1.320 | 0.866 | −0.454 [−0.581, −0.353] | 1.100 | 0.765 | −0.334 [−0.445, −0.242] |
| PNSN fixed (71,508) | `[0, 3000]` | 1.320 | 0.866 | −0.454 [−0.580, −0.353] | 1.100 | 0.766 | −0.335 [−0.445, −0.242] |
| BR fixed (11,640) | `[7, 2993]` | 7.643 | 9.903 | +2.260 [+1.631, +2.944] | 7.842 | 11.056 | +3.214 [+2.548, +3.987] |
| BR fixed (11,640) | `[0, 3000]` | 7.643 | 9.904 | +2.261 [+1.631, +2.944] | 7.842 | 11.058 | +3.216 [+2.550, +3.989] |
| BR dense (37,715) | `[7, 2993]` | 8.822 | 9.538 | +0.715 [+0.234, +1.166] | 8.675 | 10.337 | +1.662 [+1.220, +2.138] |
| BR dense (37,715) | `[0, 3000]` | 8.822 | 9.538 | +0.716 [+0.234, +1.168] | 8.675 | 10.338 | +1.663 [+1.221, +2.138] |

*Note.* All estimates use restricted validation. Every row uses the unified 10,000-draw crossed earthquake-by-station schedule with fixed Eq. (1) base weights (`Table_S3_2_CRLBD_crossed.csv` for CRLBD; `unified_table_s3_2_10k.csv` for CEED, PNSN, BR fixed and BR dense). Brackets give 95% pointwise intervals.

### Table S3.3 Static PhaseNet segment decomposition on CEED and PNSN (primary `[7, 2993]` decoder)

| Panel | Segment (windows) | Cond. MAE A / B (s) | Cond. $\Delta$ [95% interval] (s) | Global $K_A$ / $K_B$ (s) | Additive $K_g$ (s) |
|---|---|---:|---|---:|---:|
| CEED | Leading $[0.07, 3)$ (10,764) | 5.552 / 2.697 | −2.855 [−3.137, −2.570] | 0.366 / 0.185 | −0.181 |
| CEED | Interior $[3, 27)$ (108,061) | 0.589 / 0.758 | +0.169 [+0.123, +0.218] | 0.494 / 0.620 | +0.126 |
| CEED | Trailing $[27, 29.93]$ (23,017) | 4.296 / 0.912 | −3.383 [−3.634, −3.145] | 0.634 / 0.139 | −0.496 |
| PNSN | Leading $[0.07, 3)$ (5,943) | 6.060 / 2.578 | −3.482 [−3.916, −3.073] | 0.322 / 0.128 | −0.193 |
| PNSN | Interior $[3, 27)$ (57,195) | 0.714 / 0.786 | +0.072 [+0.027, +0.115] | 0.609 / 0.681 | +0.072 |
| PNSN | Trailing $[27, 29.93]$ (8,370) | 3.934 / 0.583 | −3.351 [−3.708, −3.011] | 0.389 / 0.056 | −0.333 |

*Note.* Within each panel, the three additive contributions $K_g$ sum to overall $\Delta$ (−0.551 s in CEED; −0.454 s in PNSN). Conditional $\Delta$ intervals use the unified 10,000-draw crossed schedule with fixed Eq. (1) base weights (`unified_table_s3_3_10k.csv`).

### Table S3.4 Static PhaseNet thresholded picking on CEED and PNSN ($\tau = 0.30$ over `[0, 3000]`)

| Panel (windows) | Metric | Strategy A | Strategy B | $\Delta = B - A$ |
|---|---|---:|---:|---:|
| CEED (141,842) | Detection rate (%) | 75.87 | 88.37 | +12.50 pp |
| CEED (141,842) | Unconditional success $\le 0.5\text{ s}$ (%) | 70.51 | 83.74 | +13.22 pp |
| CEED (141,842) | Conditional hit $\le 0.5\text{ s}$ (%) | 92.94 | 94.75 | +1.82 pp |
| CEED (141,842) | Conditional MAE / MedAE / Q95 (s) | 0.479 / 0.040 / 1.430 | 0.441 / 0.032 / 0.610 | −0.038 / −0.008 / −0.820 |
| PNSN (71,508) | Detection rate (%) | 76.20 | 85.95 | +9.75 pp |
| PNSN (71,508) | Unconditional success $\le 0.5\text{ s}$ (%) | 70.84 | 80.83 | +9.99 pp |
| PNSN (71,508) | Conditional hit $\le 0.5\text{ s}$ (%) | 92.96 | 94.04 | +1.08 pp |
| PNSN (71,508) | Conditional MAE / MedAE / Q95 (s) | 0.433 / 0.050 / 1.190 | 0.429 / 0.040 / 0.890 | −0.004 / −0.010 / −0.300 |

## 6. Error decomposition above 1 s

For 40-epoch CZ on expanded CRLBD windows, the change in $\max(x-1,0)$ was −0.4795 s and the change in $\min(x,1)$ was −0.0602 s. Together they give −0.5397 s. MedAE fell from 0.090 to 0.080 s and Q95 from 4.020 to 0.880 s. On restricted windows, five of the six TCN configurations gave MedAE of 0.080 s for both strategies. In the BR fixed-grid interior the two terms were +2.056 and +0.026 s (total +2.082 s; Fig. S1). Across the BR dense grid they were +0.7102 and −0.0366 s (total +0.6736 s).

## 7. Accompanying CSV table directory

- `unified_table4_primary_10k.csv`, `unified_table_s3_2_10k.csv` and `unified_table_s3_3_10k.csv`: unified 10,000-draw fixed-base-weight crossed intervals for Table 4, Fig. 3b (primary rows), Table S3.2 (external rows) and Table S3.3.
- `paired.csv`, `by_seed.csv` and `holm_126_family.csv`: raw errors, counts, tail measures, contributions and the complete multiplicity analysis. `check.json` gives the original checksums.
- `crossed_results.csv`, `Table_S3_2_CRLBD_crossed.csv`, `per_seed_and_pooled_points.csv` and `old_vs_crossed_intervals.csv`: current CRLBD estimates and earlier intervals. The ablation labels `ablation_H_R` and `ablation_H_E` in the data correspond to $\delta_{\text{time}}$ for the restricted and expanded rules when time channels are removed.
- `E10_all_subsets_summary.csv` and `E10_full_record_additive_decomposition.csv`: matched comparisons and shares. `e7_us_static_phasenet_pooled_quantiles.csv` and `br_6bin_positions_unified_10k.csv` provide unified pooled-$w_i/3$ U.S. static PhaseNet quantiles and canonical 10,000-draw BR 6-bin position intervals. Online Resource 5 contains the joint static and dynamic estimates.
- `pooled_results.csv`, `position_results.csv`, `seed_results.csv`, `BR_C_position_seeds.csv` and `BR_arm_intervals.csv`: original timing estimates by position and seed.
- `alternative_intervals.csv`, `CEED_endpoint_check.csv` and `simulation_checks.csv`: alternative methods, the 100,000-draw check and coverage simulations.

---


# Online Resource 4: External benchmarks, evaluation-weight sensitivity, overlapping consistency, and BR station-level stability

This resource compares the external references, locates the BR error contributions and gives the position and station weights used in Section 4.3. Figures S1 and S2 show the distance–SNR groups and the repeated picks, respectively.

## 1. Pretrained PhaseNet external benchmarks

Two off-the-shelf PhaseNet models (Zhu and Beroza 2019) from SeisBench 0.12.3 (Woollam et al. 2022) provide deterministic external references on identical windows without retraining. They comprise PhaseNet original and PhaseNet INSTANCE (Michelini et al. 2021; Münchmeyer et al. 2022). On the native 100 Hz grid (`[7, 2993]`), overall event-equal MAE equals `0.484 s` (original) and `0.633 s` (INSTANCE) in California (CEED). Corresponding values are `0.526 s` and `0.839 s` in the Pacific Northwest (PNSN) and `6.352 s` and `7.341 s` in BR. Matched 250-candidate grid comparisons also cover CEED and BR; PNSN carries native-grid references only.

Post hoc paired contrasts compare 40-epoch fused CZ Strategy B against each deterministic PhaseNet model across 213,350 western U.S. windows (141,842 CEED, 71,508 PNSN). Four selections—all windows, `[27, 29.93]`, `[4, 8)`, and `[8, 12)` s—yield 24 paired contrasts. On the native grid, fused CZ Strategy B gives higher MAE than PhaseNet original in CEED (`+0.410 s`, 95% interval `[+0.334, +0.463] s`). It also gives higher MAE in PNSN (`+0.210 s`, `[+0.141, +0.283] s`). Against PhaseNet INSTANCE, fused CZ Strategy B incurs higher MAE in CEED (`+0.262 s`, `[+0.217, +0.316] s`) but lower MAE in PNSN (`-0.103 s`, `[-0.171, -0.034] s`). Accompanying calibration simulations use 300 outer replicates and 400 inner draws across 30 blocks in CEED and 300 in PNSN.

## 2. BR additive position contributions and distance-by-SNR stratification

On the 11,640 BR fixed windows, $K_g = \sum_{i \in g} w_i d_i$ retains the original weights and $\sum_g K_g = \Delta$. The rate $K_g/W_g$ preserves relative weights within a segment. Rebuilding the earthquake–record–window hierarchy within that segment can give a different conditional mean.

For 40-epoch fused CZ at the trailing edge `[27, 29.93]` s (`9.78%` full-sample weight), the conditional difference equals `4.083 - 8.157 = -4.074 s`. Under full-sample weights, the trailing-edge contribution equals `0.451 - 0.807 = -0.356 s`, differing from the naive product `0.0978 × -4.074 = -0.399 s`. The four interior bins (`[3, 4)`, `[4, 8)`, `[8, 12)`, `[12, 27)` s) contribute `+0.131`, `+0.578`, `+0.447`, and `+0.538 s`, summing to `+1.694 s` (`80.16%` weight). Adding the leading-edge contribution (`+0.430 s`, `10.06%` weight) and trailing contribution (`-0.356 s`) recovers the overall contrast `+1.768 s` (`7.148` to `8.916 s`). For conventional input C, leading, interior, and trailing contributions equal `+0.176`, `+1.783`, and `-0.296 s`, summing to `+1.662 s`.

The 9,305 BR fixed-grid interior windows (40-epoch CZ) are partitioned into nine groups by distance and signal quality. Groups cross three epicentral distance bands (`<=10°`, `(10°, 20°]`, `(20°, 30°]`) with three unfiltered broadband vertical SNR bands (`<0`, `[0, 6)`, `>=6 dB`). Broadband vertical SNR is computed once per demeaned continuous parent vertical trace (requested as 150 s and screened to retain at least 45 s before P, rather than truncating inside the 30 s evaluation window), comparing signal RMS over `[0, 3)` s against noise RMS over `[-5, -0.5)` s, and is sensitive to ocean microseisms. Across 10,000 crossed resamples, conditional $\Delta$ is positive in all 9 groups, with 7 of 9 unadjusted 95% intervals above zero.

The distant low-SNR group `(20°, 30°], <0 dB` (1,605 windows) gives conditional $\Delta = +2.735\text{ s}$ versus $+2.036\text{ s}$ across the other eight groups (7,700 windows). Their paired contrast is $+0.699\text{ s}$ (95% interval `[-0.014, +1.351] s`). Under full-sample weights, `(20°, 30°], <0 dB` contributes `+0.431 s` (`25.5%` of `+1.694 s`), while `(20°, 30°], [0, 6) dB` contributes `+0.525 s` (Fig. S1).

## 3. Evaluation-weight sensitivity, `S4`/`S4b` standardization, and nonlinear quantile reweighting

For $i$ in segment $g$, assign weight $w'_i = w_i q_g/W_g$. The MAE difference becomes $\Delta(q) = q_L\mu_L + q_I\mu_I + q_T\mu_T$ (Eq. 4). A segment with positive target weight needs observed support. Restricted CRLBD thus enters only schedules supported on the interior. For fixed-grid CZ in BR the rates $K_g/W_g$ were +4.278, +2.113 and −3.638 s. The corresponding conditional differences were +4.639, +2.082 and −4.074 s. Weight concentration is given by $\text{HHI} = \sum_i (w'_i)^2$ and effective sample size by $1/\text{HHI}$.

We fixed $r_L = W_L/(W_L+W_I)$ and $r_I = 1-r_L$. With $\mu_{\text{non-tail}} = r_L\mu_L+r_I\mu_I$, the crossing is $p^* = \mu_{\text{non-tail}}/(\mu_{\text{non-tail}}-\mu_T)$. In resampling draws where $\mu_{\text{non-tail}} > 0$ and $\mu_T \ge 0$, Strategy A remains favored at all trailing weights up to 100%, so no finite crossing exists in $[0, 1]$; discarding those draws biases the 97.5th percentile downward. We therefore map $(\mu_{\text{non-tail}} > 0, \mu_T \ge 0)$ to $>100\%$ ($+\infty$) and $(\mu_{\text{non-tail}} \le 0, \mu_T < 0)$ to $<0\%$ ($-\infty$) and compute unconditional 2.5th and 97.5th percentiles over all 10,000 draws (`unconditional_p_star_e9.csv`, `unconditional_p_star_e11_loso.csv`). On the BR fixed grid, 15 of 10,000 draws (0.15%) for C and 95 (0.95%) for CZ map to $>100\%$, shifting the CZ upper bound from 66.8% (conditional) to 72.1% (unconditional) and the C upper bound from 58.9% to 59.2%; Z and both PhaseNet models have zero non-crossing draws. On the BR dense grid, CZ has 15/10,000 draws above 100% (`[36.73%, 53.69%]` unconditional versus `[36.73%, 53.40%]` conditional). Across all 432 BR leave-one-station-out folds (fixed and dense grids, both weighting modes), at most 185/10,000 draws (1.85%) fail to cross, so every unconditional upper bound remains finite. The archived E9 files retain the earlier conditional-on-crossing intervals alongside `p_star_boot_valid_frac` for provenance. In the full three-weight diagram we computed the shortest $L_1$ and $L_2$ distances to the line $\Delta(q) = 0$.

We compared the observed schedule (S1), interior only (S2), equal segments (S3), uniform time by segment (S4) or finer bins (S4b), and trailing shares of 25%, 50%, 75% and 100% (S5a, S5b, S5c and S6). Only the trailing-share series holds the empirical leading-to-interior ratio fixed as the trailing weight changes. In particular, S3 and S4 have their own ratios.

### 3.1 Uniform time weights and proximity to the transition

The dense grid gives 10.53%, 57.91% and 31.56% of the weight to the leading edge, interior and trailing edge. The fixed grid gives 10.06%, 80.16% and 9.78%. From fixed to dense, the three CZ rates changed from (+4.278, +2.113, −3.638) to (+4.207, +2.395, −3.663) s. The corresponding triples were (+3.618, +2.909, −4.455) and (+3.560, +2.770, −4.004) s for static PhaseNet and (+4.546, +3.864, −3.484) and (+4.270, +3.904, −3.321) s for dynamic PhaseNet.

Under S4, the interior receives $24/29.86 = 80.38\%$ of the weight. Its CZ contribution was +1.698 s in BR, +0.097 s in CEED and +0.024 s in PNSN. For static PhaseNet these values were +2.338, +0.129 and +0.068 s. The leading contribution also changed sign (`common_weight_contributions.csv`). Under S2 all 24 comparisons in expanded CRLBD, CEED and PNSN favored A.

In the original 39 S4 comparisons and the added static PhaseNet dense comparison, only CEED C at 40 epochs changed sign. Its estimate moved from −0.138 s to +0.017 s [−0.048, +0.081]. S4b gave +0.152 s [+0.069, +0.232]. On the fixed-ratio line the estimated crossing was 11.02% [9.03%, 13.05%] versus a trailing share of 15.53%. The three seeds gave 10.65%–12.14%. The margin was −4.52 percentage points. The distances to the zero line were 0.089 and 0.060 in the two norms. The separate matched-session C estimate was −0.015 s on the observed grid. The transition applies to the baseline fit.

### Table S4.1 MAE differences under observed and uniform time weights in BR (s)

| Model | `BR_dense` `S1` (emp.) | `BR_dense` `S4` | `BR_fixed` `S4` | `BR_dense` `S4b` (19-bin) | `BR_fixed` `S4b` (15-bin) | `BR_fixed` `S1` (emp.) | $p^*$ fixed / dense (%) |
|---|---:|---:|---:|---:|---:|---:|---|
| CZ (40 epochs) | +0.674 | +1.978 | +1.761 | +1.752 | +1.751 | +1.768 | 39.29 / 42.19 |
| C (40 epochs) | +0.220 | +1.466 | +1.662 | +1.534 | +1.653 | +1.662 | 41.74 / 35.46 |
| Z (40 epochs) | +0.368 | +1.769 | +1.704 | +1.696 | +1.691 | +1.709 | 33.84 / 37.08 |
| Static PhaseNet | +0.715 | +2.183 | +2.256 | +2.250 | +2.240 | +2.260 | 40.15 / 41.94 |
| Dynamic PhaseNet | +1.662 | +3.231 | +3.210 | +3.284 | +3.190 | +3.214 | 53.07 / 54.39 |

*Note.* S4b weights each bin by its width divided by 29.86 s. The fixed grid has 15 bins with boundaries at even seconds and endpoints 0.07 and 29.93 s. The dense grid uses midpoints between targets within each segment, with boundaries at 3 and 27 s. For static PhaseNet the dense estimate was +2.250 s [+1.595, +2.944] and the fixed estimate +2.240 s [+1.623, +2.912]. The unrounded difference was 9.958 ms. For CZ the difference was 0.903 ms. For static and dynamic PhaseNet the absolute differences under S4 were 73.1 and 20.5 ms, respectively.

### 3.2 Exact nonlinear weighted MedAE and Q95 reweighting

We sorted absolute errors and took the first values at cumulative weights 0.50 and 0.95, using $w'_i/3$ for each seed. Different metrics can change rank at different weights. For example, on the fixed BR grid with 25% trailing weight, CZ had a higher 0.5 s hit rate and lower MedAE under B, while MAE and Q95 favored A. With 100% trailing weight, Q95 still favored A for the three 40-epoch TCNs. The two PhaseNet estimates favored B. On the dense grid at 100%, Q95 favored A for C and Z and B for CZ and both PhaseNet variants.

### Table S4.2 Exact nonlinear MedAE and Q95 reweighting versus linear MAE across BR target schedules

| Panel and model | Schedule ($q_T$) | $\Delta_{\text{MAE}}$ (s) | $\Delta_{\text{MedAE}}$ (s) | $\Delta_{\text{Q95}}$ (s) | $\Delta_{\text{hit@0.5s}}$ (pp) |
|---|---|---:|---:|---:|---:|
| `BR_fixed` `CZ40` ($p^* = 39.29\%$) | `S1` (9.78%) | +1.768 | +1.401 | +4.366 | +0.07 |
| `BR_fixed` `CZ40` | `S5a` (25.0%) | +0.856 | −0.163 | +3.603 | +4.18 |
| `BR_fixed` `CZ40` | `S3` (33.3%) | +0.918 | −1.505 | +3.623 | +8.64 |
| `BR_fixed` `CZ40` | `S5b` (50.0%) | −0.642 | −2.393 | +2.264 | +10.93 |
| `BR_fixed` `CZ40` | `S6` (100%) | −3.638 | −4.204 | +0.881 | +24.45 |
| `BR_fixed` `C40` ($p^* = 41.74\%$) | `S3` (33.3%) | +0.313 | −2.579 | +3.805 | +8.82 |
| `BR_fixed` `C40` | `S6` (100%) | −3.030 | −4.732 | +0.928 | +25.96 |
| `BR_fixed` `Z40` ($p^* = 33.84\%$) | `S3` (33.3%) | +0.359 | −2.872 | +4.003 | +8.40 |
| `BR_fixed` `Z40` | `S6` (100%) | −4.700 | −6.342 | +0.407 | +23.71 |
| `BR_fixed` Static PhaseNet ($p^* = 40.15\%$) | `S1` (9.78%) | +2.260 | +1.392 | +6.080 | +1.36 |
| `BR_fixed` Static PhaseNet | `S5a` (25.0%) | +1.127 | −0.866 | +5.833 | +4.71 |
| `BR_fixed` Static PhaseNet | `S3` (33.3%) | +0.691 | −2.521 | +5.061 | +8.43 |
| `BR_fixed` Static PhaseNet | `S5b` (50.0%) | −0.733 | −4.222 | +5.165 | +10.21 |
| `BR_fixed` Static PhaseNet | `S6` (100%) | −4.455 | −6.170 | −3.051 | +21.21 |
| `BR_fixed` Dynamic PhaseNet ($p^* = 53.07\%$) | `S1` (9.78%) | +3.214 | +3.664 | +5.550 | −1.35 |
| `BR_fixed` Dynamic PhaseNet | `S5a` (25.0%) | +2.084 | +1.230 | +5.510 | +2.87 |
| `BR_fixed` Dynamic PhaseNet | `S3` (33.3%) | +1.642 | −0.580 | +4.445 | +7.81 |
| `BR_fixed` Dynamic PhaseNet | `S5b` (50.0%) | +0.228 | −2.649 | +5.451 | +9.81 |
| `BR_fixed` Dynamic PhaseNet | `S6` (100%) | −3.484 | −3.646 | −5.092 | +23.68 |
| `BR_dense` `CZ40` ($p^* = 42.19\%$) | `S1` (31.56%) | +0.674 | −1.158 | +3.678 | +4.16 |
| `BR_dense` `CZ40` | `S5b` (50.0%) | −0.495 | −2.263 | +3.163 | +8.75 |
| `BR_dense` `CZ40` | `S6` (100%) | −3.663 | −3.899 | −0.414 | +21.21 |
| `BR_dense` `C40` ($p^* = 35.46\%$) | `S1` (31.56%) | +0.220 | −1.423 | +3.560 | +4.62 |
| `BR_dense` `C40` | `S6` (100%) | −3.643 | −4.797 | +0.333 | +25.62 |
| `BR_dense` `Z40` ($p^* = 37.08\%$) | `S1` (31.56%) | +0.368 | −2.185 | +4.021 | +3.63 |
| `BR_dense` `Z40` | `S6` (100%) | −4.200 | −6.025 | +0.358 | +20.06 |
| `BR_dense` Static PhaseNet | S1 (31.56%) | +0.715 | −3.073 | +5.677 | +4.96 |
| `BR_dense` Static PhaseNet | S4 (9.81%) | +2.183 | +0.289 | +5.253 | +0.24 |
| `BR_dense` Static PhaseNet | S4b (9.81%) | +2.250 | +1.131 | +6.079 | +1.05 |
| `BR_dense` Static PhaseNet | S5b (50.00%) | −0.556 | −4.731 | +5.261 | +8.61 |
| `BR_dense` Static PhaseNet | S6 (100.00%) | −4.004 | −5.680 | −2.005 | +18.51 |
| `BR_dense` Dynamic PhaseNet ($p^* = 54.39\%$) | `S1` (31.56%) | +1.662 | −1.161 | +4.645 | +3.12 |
| `BR_dense` Dynamic PhaseNet | `S5b` (50.0%) | +0.319 | −3.167 | +4.836 | +7.66 |
| `BR_dense` Dynamic PhaseNet | `S6` (100%) | −3.321 | −3.614 | −4.191 | +19.95 |

*Note.* Negative timing differences and positive hit-rate differences favor B. For CZ the changes in gross-error rates above 1 and 2 s were −5.34 and −5.12 percentage points on the fixed grid under S5a. On the dense grid under S1 they were −6.31 and −7.15 points. All schedules are in `E9_extended_metrics_reweighted.csv` and `static_weighting_schedules.csv`.

## 4. BR 19-position dense shifts and overlapping-window consistency

We recropped 1,986 BR records at 19 targets (37,715 windows, 961 earthquakes). For CZ, at 1 and 2 s the MAE rose from 13.997 to 18.207 s, a conditional difference of +4.210 s [+1.529, +6.611]. At interior targets (3–26.5 s) it rose from 6.844 to 9.239 s, a difference of +2.395 s [+1.674, +3.115]. At trailing targets (27–29.5 s) it fell from 8.051 to 4.386 s, a difference of −3.665 s [−5.239, −1.517]. Intervals use the unified 10,000 crossed draws (`br_dense_groups_10k.csv`).

Conventional C repeats this profile (`+1.622`, `+2.071`, and `-3.646 s`). Mean signed errors for Strategy B (`CZ40`) show late-window pull. Bias reaches `+18.990 s` at 1.0 s (mean pick `19.990 s`) and `-4.429 s` at 29.5 s (mean pick `25.071 s`). At 20.0 s, signed bias is `-0.188 s` despite `5.898 s` MAE.

For the models in Table S4.3, the average drift fell under B in CEED and rose in BR. The last two rows compare each noncentral crop with the 15 s target on the same record. All 1,986 records have a center crop. The remaining 35,729 windows each contribute one pair.

### Table S4.3 Mean absolute between-window pick drift across overlapping window pairs (s)

| Panel (pairs / events) | Model | Strategy A | Strategy B | $\Delta = B - A$ [95% CI] |
|---|---|---:|---:|---|
| CEED 15 s (70,562 / 19,073) | CZ (40 epochs) | 3.012 | 1.314 | −1.699 [−1.885, −1.580] |
| CEED 15 s (70,562 / 19,073) | C (40 epochs) | 3.122 | 2.703 | −0.420 [−0.554, −0.327] |
| CEED 15 s (70,562 / 19,073) | Static PhaseNet | 2.627 | 1.391 | −1.236 [−1.377, −1.146] |
| CEED 15 s (70,562 / 19,073) | Dynamic PhaseNet | 2.249 | 1.264 | −0.986 [−1.132, −0.888] |
| BR 15 s (5,792 / 1,292) | CZ (40 epochs) | 11.448 | 12.920 | +1.472 [+0.825, +2.133] |
| BR 15 s (5,792 / 1,292) | C (40 epochs) | 10.038 | 11.812 | +1.774 [+1.210, +2.362] |
| BR 15 s (5,792 / 1,292) | Static PhaseNet | 12.716 | 13.056 | +0.340 [−0.041, +0.734] |
| BR 15 s (5,792 / 1,292) | Dynamic PhaseNet | 12.827 | 13.797 | +0.971 [+0.396, +1.621] |
| BR dense (35,729 / 961) | Static PhaseNet | 9.436 | 9.578 | +0.142 [−0.204, +0.498] |
| BR dense (35,729 / 961) | Dynamic PhaseNet | 9.186 | 10.004 | +0.818 [+0.562, +1.109] |

*Note.* Limits are pointwise 95% crossed intervals (10,000 draws across all panels; `br_overlapping_pairs_10k.csv`). PhaseNet uses samples 7–2,993. CEED CZ uses renormalized weights for the complete pairs. Rebuilding event weights on the paired sample changes the contrast by −0.616 ms.

## 5. Thirteen-station BR LOSO stability, individual stations, and `BR.ITTB` omission

We omitted each of the 13 stations from each of the eight models on BR fixed, BR dense and BR pairs. We rebuilt the event weights after omission and repeated the calculation with the original weights normalized on the remaining sample. The largest difference between weighting methods was 0.068 s (CZ, overlapping pairs). The summary counts refer to one weighting method at a time.

All 312 pooled estimates retained their full-sample signs. Of 936 seed-specific estimates, three changed sign under each weighting method. All three came from static PhaseNet, seed 20261107, on the dense grid. With all stations its difference was −0.05480 s. With recomputed weights the differences were +0.06668 s without BR.IPMB, +0.00085 s without BR.SMTB and +0.12329 s without BR.SNDB. The previous 23 comparisons contributed 299 pooled and 897 seed-specific folds, with no reversals. Adding the 13 static dense folds accounts for the three exceptions.

For static PhaseNet on the dense grid, A and B gave MAEs of 8.822 and 9.538 s. Both the station analysis and unified Table S3.2 gave +0.715 s [+0.234, +1.166] with 10,000 fixed-base crossed draws. Omitting BR.ARAG gave the smallest difference (+0.609 s) and omitting BR.SNDB the largest (+0.898 s). The alternative weights gave +0.615 to +0.894 s. The transition was 41.94% [35.40%, 46.82%] (zero non-crossing draws) and ranged from 40.80% to 43.89% across omissions.

With recomputed weights, all 13 intervals for the fixed grid lay above zero for each model. On the dense grid the counts were 13 for both PhaseNet variants, both CZ budgets and Z20, seven for C20, four for C40 and two for Z40. For overlapping pairs the counts were 13 for each TCN and dynamic PhaseNet and two for static PhaseNet. In each panel, omitting BR.SNDB left one zero-mass draw, giving 9,999 valid draws for the difference. The other omissions each gave 10,000. The transition weights exceeded the respective trailing shares in every fixed and dense fold. The smallest margins were 22.16 and 3.32 percentage points, respectively.

The individual-station estimates use equal weights for earthquakes at a site and equal weights for windows of the same earthquake. Their intervals use 10,000 earthquake-only Poisson draws. On the fixed grid BR.GUAJ carried 19.53% of the weight (119 events recorded only there) and BR.SNDB 12.43% (median vertical SNR 4.79 dB). Omitting either station gave the largest increases in the contrast. BR.ARAG (10.54%, 1.65 dB) and BR.SALV (10.07%, 1.82 dB) gave the largest decreases. Table S4.5 reports the changes after removing BR.ITTB.

### Table S4.4 Individual-station sign consistency across the 13 surviving BR stations (within-station weights)

| Model | `BR_fixed` stations > 0 (range, s) | `BR_fixed` 95% CIs > 0 | `BR_dense` stations > 0 | `BR_pairs` stations > 0 |
|---|---|---:|---:|---:|
| C (40 epochs) | 13 / 13 (+0.873 to +3.002) | 13 / 13 | 10 / 13 | 13 / 13 |
| CZ (40 epochs) | 13 / 13 (+0.955 to +2.968) | 13 / 13 | 11 / 13 | 12 / 13 |
| Z (40 epochs) | 13 / 13 (+0.497 to +2.738) | 13 / 13 | 9 / 13 | 10 / 13 |
| Static PhaseNet | 13 / 13 (+0.461 to +3.668) | 13 / 13 | 11 / 13 | 9 / 13 |
| Dynamic PhaseNet | 13 / 13 (+1.775 to +4.512) | 13 / 13 | 13 / 13 | 12 / 13 |
| C (20 epochs) | 13 / 13 (+0.832 to +2.545) | 13 / 13 | 11 / 13 | 13 / 13 |
| CZ (20 epochs) | 13 / 13 (+0.586 to +3.185) | 13 / 13 | 11 / 13 | 12 / 13 |
| Z (20 epochs) | 13 / 13 (+0.746 to +3.578) | 13 / 13 | 9 / 13 | 13 / 13 |

### Table S4.5 Sensitivity of BR strategy contrasts and transition thresholds to omitting `BR.ITTB`

| Model | `BR_fixed` $\Delta$ shift (ms) | `BR_dense` $\Delta$ shift (ms) | `BR_pairs` $\Delta$ shift (ms) | $p^*$ shift (fixed / dense) |
|---|---:|---:|---:|---|
| C (40 epochs) | −15.76 | −20.05 | −46.89 | −0.0060 / −0.0035 |
| CZ (40 epochs) | −1.11 | −6.24 | −7.54 | −0.0031 / −0.0021 |
| Z (40 epochs) | +1.17 | −0.96 | +8.06 | −0.0015 / −0.0002 |
| Static PhaseNet | −9.58 | −18.74 | −21.84 | −0.0022 / −0.0029 |
| Dynamic PhaseNet | −2.68 | −2.55 | −15.80 | −0.0021 / −0.0012 |
| C (20 epochs) | −6.62 | −20.31 | −22.15 | −0.0035 / −0.0032 |
| CZ (20 epochs) | −1.83 | −4.64 | −0.17 | −0.0010 / −0.0010 |
| Z (20 epochs) | −4.54 | +1.86 | −4.71 | −0.0026 / ≈0 |

*Note.* Each change equals the estimate after omission minus the full estimate, the negative of the `Influence` columns. Transition changes are fractions. BR pairs use absolute pick drift. The largest fixed-grid change in $p^*$ was 0.601 percentage points.

## 6. Supplementary figure descriptions

- **Fig. S1** compares nine BR interior groups for 40-epoch CZ (10,000 crossed draws).
- **Fig. S2** shows 40-epoch CZ timing and drift. Panel a uses 10,000 BR draws. Panel b gives signed means. Panel c compares the 15 s pairs in CEED and BR (10,000 draws each). Table S4.3 adds PhaseNet.

## 7. Accompanying CSV table directory

Accompanying UTF-8 files archive all external benchmarks, reweighting tables, and station sensitivity summaries:

- `PhaseNet.csv` and `PhaseNet_paired_details.csv`: pretrained PhaseNet references and 24 paired western U.S. contrasts with simulations.
- `BR_contributions.csv`, `BR_segments.csv`, and `BR_distance_snr.csv`: BR six-bin additive contributions, segment summaries, and distance-by-SNR stratifications.
- `BR_dense_positions.csv`, `BR_dense_groups.csv`, and `overlapping_pairs.csv`: 19-position dense-shift errors, grouped summaries, and overlapping-pair drift tables.
- `unconditional_p_star_e9.csv` and `unconditional_p_star_e11_loso.csv`: unconditional 95% $p^*$ quantile intervals across all 10,000 draws (mapping non-crossing draws to $>100\%$ or $<0\%$) for all E9 panels and all 432 BR LOSO folds.
- `E9_ranking_transition_boundaries.csv`, `E9_bootstrap_transition_intervals.csv`, `E9_predefined_weighting_scenarios.csv` and `E9_ternary_grid_results.csv`: transition weights, historical conditional interval denominators, schedules and the three-weight grid.
- `static_weighting_schedules.csv`, `midpoint_and_fixed_bins.csv` and `static_individual_stations.csv`: the additional static PhaseNet results. `static_dense_loso.csv` contains the 13 omissions under both weight conventions and the full sample.
- `LOSO_312.csv`, `LOSO_936_seed.csv` and `LOSO_sign_changes.csv`: all folds (including both conditional and merged unconditional $p^*$ interval columns), individual seeds and sign changes. Filter by `weighting_mode` before counting. The original E11 files retain the earlier 23 combinations.

---


# Online Resource 5: Marginal L1 position-geometry decomposition, multi-threshold PhaseNet trade-offs, and training-design ablations

This resource gives the constant-pick comparisons, the terms in Eq. (5), the static PhaseNet threshold series on five panels and the dynamic series on BR fixed windows. The last section compares training sessions and checkpoint selection.

## 1. Waveform-independent constant and evaluation-only oracle baselines

Constant predictors map every window to one fixed time $c$, isolating the L1 error achievable from arrival-position geometry alone. Across 95,921 CRLBD training records (8,350 earthquakes), Strategy A medians equal `15.00 s` (event-weighted, matching the center) and `14.99 s` (unweighted). Strategy B medians equal `15.06 s` (event-weighted) and `15.04 s` (unweighted). Table S5.1 compares these constants against the evaluation-only L1 oracle $c^*$ minimizing $R(c) = \sum_j w_j |t_j - c|$. Oracle MAE is reported continuously and snapped onto the 250-candidate grid (`7 + 12k` samples plus `2,993`).

On `BR_fixed`, the 15.00 s center reaches `7.434 s` MAE (MedAE `7.446 s`, Q95 `14.175 s`, 0.5 s hit `3.76%`, gross $>5\text{ s}$ `66.09%`). It matches the evaluation-only oracle (`15.007 s`, `7.434 s` MAE) within `0.003 ms` and outperforms Strategy B across every model. On `PNSN`, origin-anchored windowing shifts the oracle to `22.350 s` (`3.779 s` MAE versus `8.565 s` for 15.00 s). On `BR_dense`, the oracle shifts to `20.000 s` (`9.818 s` versus `10.078 s`). Because $c^*$ is fitted on evaluation labels, it is strictly an evaluation-only reference rather than a deployable baseline, and no single constant generalizes across shifted schedules.

### Table S5.1 Waveform-independent constant and evaluation-only oracle MAE across six panels (s)

| Panel | Fixed 15.00 s (= Train A event) | Train B event (15.06 s) | Train A unwt. (14.99 s) | Train B unwt. (15.04 s) | Eval-only oracle $c^*$ (s) | Oracle MAE (s) | Snapped grid $c^*$ (s) | Best grid MAE (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BR_fixed` | 7.434 | 7.434 | 7.434 | 7.434 | 15.007 | 7.434 | 14.95 | 7.434 |
| `BR_dense` | 10.078 | 10.075 | 10.080 | 10.076 | 20.000 | 9.818 | 19.99 | 9.818 |
| `CRLBD_A` (restricted) | 6.011 | 6.011 | 6.011 | 6.011 | 15.040 | 6.011 | 15.07 | 6.011 |
| `CRLBD_B` (expanded) | 7.388 | 7.388 | 7.388 | 7.388 | 15.200 | 7.387 | 15.19 | 7.387 |
| `CEED` | 7.431 | 7.432 | 7.431 | 7.432 | 14.996 | 7.431 | 14.95 | 7.432 |
| `PNSN` | 8.565 | 8.520 | 8.572 | 8.535 | 22.350 | 3.779 | 22.39 | 3.779 |

*Note.* Largest MAE shift from snapping any of the six constants onto the 250-candidate grid is `0.037 s` (PNSN 15.00 s center).

## 2. Exact marginal L1 geometry versus pairing gain ($\Delta M = \Delta S - \Delta G$)

For one strategy and one seed, the error on the original pairs is $M = \sum_i w_i |p_i - t_i|$. Define $R(c) = \sum_j w_j |t_j - c|$. Independent draws from the pick and arrival distributions give $S = \sum_i w_i R(p_i) = \sum_{i,j} w_i w_j |p_i - t_j|$. The pairing gain $G = S - M$ is zero for a constant predictor. We computed all three quantities for each seed and averaged over seeds. Equivalently, each separate pick carries weight $w_i/3$ and each reference arrival in the marginal distribution carries weight $w_j$. Averaging pick times before taking absolute errors would give a different loss. Subtracting A from B gives

$$\Delta M = M_B - M_A = \Delta S - \Delta G,$$

where $\Delta S = S_B - S_A$ and $\Delta G = G_B - G_A$. On the centisecond grid $c_k = 0.01k\text{ s}$ ($k = 0, \dots, 3000$), define symmetric radial risk $R_{\text{even}}(c) = [R(c) + R(30 - c)] / 2$. Define antisymmetric directional risk as $R_{\text{odd}}(c) = [R(c) - R(30 - c)] / 2$. Here $R_{\text{even}}(c)$ is convex and nondecreasing in $|c - 15|$. Taking expectations gives $\Delta S_{\text{rad}} = \mathbb{E}_B[R_{\text{even}}(P)] - \mathbb{E}_A[R_{\text{even}}(P)]$ and $\Delta S_{\text{dir}} = \mathbb{E}_B[R_{\text{odd}}(P)] - \mathbb{E}_A[R_{\text{odd}}(P)]$. These terms satisfy $\Delta S_{\text{rad}} + \Delta S_{\text{dir}} = \Delta S$ and $\Delta S_{\text{rad}} + \Delta S_{\text{dir}} - \Delta G = \Delta M$ exactly.

On the BR fixed grid the ratio $\Delta S/\Delta M$ was 94.2%–117.9% for the five primary models and 92.7%–117.9% for all 11 rows in Table S5.2. The directional term was about 0.009 s or less. On the dense grid a negative directional term offset part of the radial term. For dynamic PhaseNet the dense-grid ratio was 90.6% and $\Delta G = -0.156$ s. On expanded CRLBD and the two US grids, the additional pairing gain for B exceeded its marginal cost for the primary models. The earlier CEED C fit without time illustrates a different case (Table S5.3).

Prediction position distributions distinguish edge avoidance from constant collapse (Table S5.4). On `BR_fixed`, Strategy A does not collapse near 15 s (`CZ` SD `8.152 s`, mean $|p - 15| = 7.409\text{ s}$). Its central `[10, 20)` share is `28.97%` versus `33.91%` for observed truth. Instead, Strategy A stays inside `[3, 27)` (`98.26%` for `CZ`-A, `99.62%` for `PhaseNet_full`-A, `99.83%` for dynamic PhaseNet-A; trailing $\ge 27\text{ s}$ only `0.76%`, `0.26%`, and `0.11%`). Strategy B places `35.02%` (`CZ`-B), `46.73%` (`PhaseNet_full`-B), and `58.94%` (dynamic PhaseNet-B) of picks at $\ge 27\text{ s}$. For `CZ`, the distance-from-center gap equals `+2.435 s` (`[+1.864, +3.037] s`) and the interior share gap equals `-42.71 pp` (`[-51.20, -34.93] pp`).

The original pairs share the waveform, event, station, crop and signal quality. Independent pairing breaks all these links together. A ratio above 100% means that the difference in pairing gain offsets part of the marginal cost. Small MAE differences make this ratio sensitive to its denominator, as for C and Z on the dense grid.

### Table S5.2 Exact $\Delta M = \Delta S_{\text{rad}} + \Delta S_{\text{dir}} - \Delta G$ decomposition on `BR_fixed` and `BR_dense` (95% CIs, s)

| Panel and model | $\Delta M$ [95% CI] | $\Delta S$ [95% CI] | $\Delta S_{\text{rad}}$ [95% CI] | $\Delta S_{\text{dir}}$ [95% CI] | $\Delta G$ [95% CI] | $\Delta S / \Delta M$ |
|---|---|---|---|---|---|---:|
| `BR_fixed` `CZ` (`CZ40`) | +1.768 [+1.308, +2.312] | +1.726 [+1.342, +2.156] | +1.721 [+1.343, +2.119] | +0.006 [−0.041, +0.069] | −0.042 [−0.313, +0.246] | 97.6% |
| `BR_fixed` `C` (`C40`) | +1.662 [+1.325, +2.031] | +1.578 [+1.371, +1.811] | +1.576 [+1.373, +1.798] | +0.003 [−0.020, +0.030] | −0.084 [−0.279, +0.101] | 95.0% |
| `BR_fixed` `Z` (`Z40`) | +1.709 [+1.255, +2.193] | +1.941 [+1.652, +2.286] | +1.936 [+1.654, +2.265] | +0.006 [−0.039, +0.056] | +0.233 [−0.016, +0.511] | 113.6% |
| `BR_fixed` `CZ_static` | +2.043 [+1.495, +2.573] | +1.939 [+1.582, +2.344] | +1.934 [+1.586, +2.323] | +0.005 [−0.031, +0.051] | −0.104 [−0.429, +0.287] | 94.9% |
| `BR_fixed` `CZ_match` | +2.050 [+1.546, +2.608] | +1.901 [+1.521, +2.321] | +1.895 [+1.524, +2.301] | +0.006 [−0.037, +0.060] | −0.149 [−0.411, +0.137] | 92.7% |
| `BR_fixed` `C_no_time` | +1.858 [+1.548, +2.195] | +1.731 [+1.541, +1.947] | +1.726 [+1.545, +1.926] | +0.005 [−0.033, +0.048] | −0.127 [−0.333, +0.088] | 93.2% |
| `BR_fixed` `CZ_no_time` | +1.611 [+1.069, +2.237] | +1.877 [+1.471, +2.335] | +1.874 [+1.472, +2.316] | +0.004 [−0.031, +0.051] | +0.267 [+0.005, +0.531] | 116.6% |
| `BR_fixed` `PhaseNet_full` | +2.261 [+1.631, +2.944] | +2.666 [+2.137, +3.285] | +2.658 [+2.142, +3.270] | +0.009 [−0.058, +0.082] | +0.406 [+0.193, +0.644] | 117.9% |
| `BR_fixed` `PhaseNet_restricted` | +2.260 [+1.631, +2.944] | +2.665 [+2.136, +3.284] | +2.657 [+2.140, +3.268] | +0.009 [−0.058, +0.082] | +0.405 [+0.193, +0.643] | 117.9% |
| `BR_fixed` `PhaseNet_250` | +2.258 [+1.638, +2.926] | +2.655 [+2.128, +3.271] | +2.646 [+2.133, +3.253] | +0.009 [−0.058, +0.082] | +0.397 [+0.183, +0.635] | 117.6% |
| `BR_fixed` Dynamic PhaseNet (`restricted`) | +3.214 [+2.548, +3.987] | +3.026 [+2.506, +3.632] | +3.018 [+2.510, +3.601] | +0.008 [−0.060, +0.087] | −0.188 [−0.413, +0.015] | 94.2% |
| `BR_dense` `CZ` (`CZ40`) | +0.674 [+0.351, +0.978] | +0.846 [+0.777, +0.915] | +1.370 [+1.078, +1.635] | −0.524 [−0.786, −0.196] | +0.173 [−0.116, +0.456] | 125.6% |
| `BR_dense` `C` (`C40`) | +0.220 [−0.007, +0.460] | +0.908 [+0.848, +0.965] | +1.263 [+1.107, +1.411] | −0.354 [−0.475, −0.208] | +0.688 [+0.461, +0.897] | 413.1% |
| `BR_dense` `Z` (`Z40`) | +0.368 [−0.002, +0.691] | +0.978 [+0.864, +1.098] | +1.509 [+1.281, +1.751] | −0.531 [−0.665, −0.396] | +0.610 [+0.280, +0.941] | 265.5% |
| `BR_dense` Dynamic PhaseNet (`restricted`) | +1.662 [+1.220, +2.138] | +1.506 [+1.263, +1.776] | +2.190 [+1.835, +2.583] | −0.684 [−0.814, −0.566] | −0.156 [−0.415, +0.093] | 90.6% |

*Note.* All intervals use the unified 10,000-draw fixed-base-weight crossed schedule (canonical BR seed 2026121702; `br_marginal_geometry_10k.csv`). For each draw, the marginal risk uses that draw's weights for picks and references. Fixed-grid gains for A and B were 2.591 and 2.549 s for CZ, 1.502 and 1.907 s for static PhaseNet, and 1.650 and 1.462 s for dynamic PhaseNet. Dense dynamic gains were 1.800 and 1.644 s. Archived keys `CZ_static` and `CZ_match` denote Full CZ (matched session) and CZ, interior-augmented B (halved edge weight), respectively.

### Table S5.3 Exact $\Delta M = \Delta S - \Delta G$ decomposition across `CRLBD_B`, `CRLBD_A`, `CEED`, and `PNSN` (s)

| Panel | Model | $\Delta M$ [CI] | $\Delta S$ | $\Delta G$ |
|---|---|---|---:|---:|
| `CRLBD_B` | `CZ` / `C` / `Z` | −0.540 [−0.663, −0.415] / −0.630 [−0.780, −0.494] / −0.493 [−0.617, −0.372] | +0.261 / +0.381 / +0.276 | +0.800 / +1.011 / +0.769 |
| `CRLBD_B` | `CZ_static` / `CZ_match` | −0.562 [−0.692, −0.437] / −0.575 [−0.709, −0.449] | +0.262 / +0.268 | +0.824 / +0.843 |
| `CRLBD_B` | `C_no_time` / `CZ_no_time` | −0.617 [−0.763, −0.478] / −0.408 [−0.519, −0.303] | +0.397 / +0.246 | +1.014 / +0.653 |
| `CRLBD_B` | `PhaseNet_full` / `PhaseNet_restricted` / `PhaseNet_250` | −0.498 [−0.613, −0.396] / −0.499 [−0.612, −0.397] / −0.501 [−0.614, −0.400] | +0.319 / +0.320 / +0.322 | +0.817 / +0.819 / +0.823 |
| `CRLBD_B` | Dynamic PhaseNet (restricted) | −0.506 [−0.622, −0.401] | +0.317 | +0.823 |
| `CRLBD_A` | `CZ` / `C` / `Z` / `PhaseNet_full` / Dynamic PN | +0.033 / +0.074 / +0.048 / +0.077 / +0.050 | +0.039 / +0.070 / +0.046 / +0.049 / +0.039 | +0.005 / −0.004 / −0.002 / −0.028 / −0.011 |
| `CEED` | `CZ` / `C` / `Z` | −0.837 [−0.952, −0.720] / −0.138 [−0.218, −0.060] / −0.728 [−0.828, −0.632] | +0.316 / +0.382 / +0.287 | +1.153 / +0.520 / +1.015 |
| `CEED` | `CZ_static` / `CZ_match` / `CZ_no_time` | −0.805 / −0.792 / −0.601 | +0.328 / +0.311 / +0.264 | +1.133 / +1.103 / +0.864 |
| `CEED` | Earlier `C_no_time` / Dynamic PhaseNet | +0.4545 [+0.349, +0.558] / −0.395 [−0.487, −0.301] | +0.457 / +0.403 | +0.002 / +0.798 |
| `PNSN` | `CZ` / `C` / `Z` | −0.621 [−0.769, −0.504] / −0.367 [−0.513, −0.249] / −0.535 [−0.680, −0.418] | +0.096 / +0.350 / +0.196 | +0.717 / +0.717 / +0.731 |
| `PNSN` | `CZ_static` / `CZ_match` / `C_no_time` / `CZ_no_time` / Dynamic PN | −0.464 / −0.500 / −0.397 / −0.405 / −0.334 | +0.235 / +0.201 / +0.331 / +0.209 / +0.382 | +0.699 / +0.701 / +0.728 / +0.614 / +0.716 |

*Note.* All 95% intervals use the unified 10,000-draw fixed-base-weight crossed schedule (canonical PCG64 seeds 2026121701 for CRLBD, 2026121703 for CEED, and 2026121704 for PNSN; `table_s5_3_unified_10k.csv`). The earlier conventional fit without time differs from the matched C session in Table S5.7. Complete CRLBD contrasts for both PhaseNet decoders and the matched-session analyses appear in `crossed_results.csv` (Online Resource 3). Archived keys `CZ_static` and `CZ_match` denote Full CZ (matched session) and CZ, interior-augmented B (halved edge weight), respectively.

### Table S5.4 Predicted pick position distributions showing edge avoidance versus constant collapse

| Panel | Model and arm | SD (s) | Mean $\lvert p - 15\rvert$ (s) | Interior $[3, 27)$ (%) | Central $[10, 20)$ (%) | Leading $<3$ (%) | Trailing $\ge 27$ (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `BR_fixed` | Observed truth | 8.605 | 7.434 | 80.16 | 33.91 | 10.06 | 9.78 |
| `BR_fixed` | `CZ` A / B | 8.152 / 10.078 | 7.409 / 9.844 | 98.26 / 55.54 | 28.97 / 21.46 | 0.98 / 9.44 | 0.76 / 35.02 |
| `BR_fixed` | `C` A / B | 7.313 / 9.584 | 6.717 / 9.099 | 98.90 / 63.21 | 36.36 / 25.64 | 0.21 / 7.32 | 0.89 / 29.48 |
| `BR_fixed` | `Z` A / B | 7.679 / 10.185 | 6.822 / 9.744 | 98.14 / 55.46 | 35.40 / 21.97 | 1.11 / 10.51 | 0.75 / 34.02 |
| `BR_fixed` | `PhaseNet_full` A / B | 6.320 / 8.457 | 6.168 / 10.304 | 99.62 / 49.99 | 40.27 / 19.48 | 0.12 / 3.28 | 0.26 / 46.73 |
| `BR_fixed` | Dynamic PhaseNet A / B | 6.523 / 8.392 | 6.872 / 11.352 | 99.83 / 37.64 | 33.15 / 15.37 | 0.07 / 3.42 | 0.11 / 58.94 |
| `BR_fixed` | Pretrained PN orig / INST | 10.026 / 9.968 | 9.209 / 9.832 | 61.77 / 54.19 | 23.73 / 23.40 | 12.34 / 7.07 | 25.89 / 38.74 |
| `BR_dense` | Observed truth | 10.650 | 10.078 | 57.90 | 15.79 | 13.15 | 28.95 |
| `BR_dense` | `CZ` A / B | 8.519 / 10.083 | 8.050 / 10.821 | 97.47 / 46.98 | 23.73 / 14.86 | 1.15 / 9.12 | 1.38 / 43.90 |
| `BR_dense` | Dynamic PhaseNet A / B | 6.577 / 8.079 | 7.456 / 12.045 | 99.65 / 31.26 | 27.79 / 10.91 | 0.05 / 3.56 | 0.29 / 65.19 |
| `CRLBD_B` | Observed truth | 8.548 | 7.388 | 80.82 | 34.76 | 9.26 | 9.91 |
| `CRLBD_B` | `CZ` A / B | 8.063 / 8.541 | 7.004 / 7.377 | 88.91 / 80.85 | 36.39 / 35.23 | — | 3.62 / 9.91 |
| `CEED` | Observed truth | 8.485 | 7.431 | 78.25 | 46.69 | 6.21 | 15.53 |
| `CEED` | `CZ` A / B | 7.933 / 8.578 | 6.908 / 7.572 | 90.95 / 77.66 | 46.96 / 44.72 | — | 6.04 / 16.03 |
| `PNSN` | Observed truth | 6.697 | 8.565 | 84.99 | 2.66 | 5.56 | 9.45 |
| `PNSN` | `CZ` A / B | 6.678 / 6.993 | 8.009 / 8.529 | 94.08 / 83.28 | 6.83 / 5.58 | — | 3.01 / 11.01 |

*Note.* Observed-truth segment shares for `BR_dense` (`13.15%` leading, `57.90%` interior, `28.95%` trailing) are binned on realized 100 Hz sample-rounded arrival times (`p_rel_ns`, where $\pm 5\text{ ms}$ rounding splits nominal `3.0 s` and `27.0 s` targets across the `3 s` and `27 s` boundaries), whereas Online Resource 4 (Table S4.2) and main-text Section 4.3 / Fig. 5a–b group `BR_dense` by nominal target offsets (`10.53%` leading, `57.91%` interior, `31.56%` trailing).

## 3. Probability thresholds and timing

We read the earliest full-window P maximum and its probability for each window, strategy and seed. We compared the saved single-precision value with each threshold in the same precision. For seed $k$, let $D_k$ be the weight of accepted picks, $U_k$ the weight accepted within 0.5 s and $A_k$ the weighted sum of absolute errors on accepted picks. Detection and unconditional success are the means of $D_k$ and $U_k$. The conditional hit rate is $\sum_k U_k / \sum_k D_k$. Conditional MAE is the mean of the three ratios $A_k/D_k$. This mean requires a detection in every seed. Conditional medians and Q95 pool detected-window errors across seeds at equal-seed normalized weights $w_i / (3 D_k)$ (Table S3.4). All windows contained a reference arrival.

Table S5.5 gives both training regimes at all 14 thresholds on 11,640 BR windows. For static PhaseNet, B gave higher detection and unconditional success, a lower conditional hit rate and higher conditional MAE at each of the 12 thresholds through 0.70. Under the unified 10,000-draw fixed-base crossed schedule (`br_14threshold_10k_crossed.csv`), detection intervals were positive through 0.70 and unconditional success intervals through 0.60, where the success interval was [+0.13, +0.86] percentage points. At 0.30, the conditional hit difference was −5.42 [−13.97, +0.09] percentage points. Its interval at 0.15 lay below zero ([−10.53, −0.04] percentage points), whereas the interval at 0.45 spanned zero ([−23.92, +0.08] percentage points). Conditional MAE intervals included zero at 0.40 ([−0.018, +2.586] s), 0.45 ([−0.254, +2.882] s), and 0.70 ([−0.271, +10.304] s).

For dynamic PhaseNet the four directions coincided at 0.10, 0.15, and 0.70. At 0.30, B minus A was +0.84 [−1.40, +2.63] percentage points for detection, −0.21 [−1.00, +0.42] for unconditional success, and −6.71 [−16.19, −0.34] for conditional hit rate. The conditional MAE difference was +2.429 s [+1.430, +3.694]. At 0.60, B had a higher conditional hit rate (67.11% versus 66.52%). Only the conditional metrics use detections as their denominator. The fixed-grid pairing gains in Table S5.2 use forced picks, with $\Delta G$ of +0.405 s for static and −0.188 s for dynamic PhaseNet.

For static PhaseNet at 0.30 the interior contributed 9,305 windows. Here the conditional hit rates for A and B were 50.97% and 42.43%, and the conditional MAEs were 2.078 and 3.663 s. B had higher conditional hit rates at the leading edge (10.80% to 35.95%, 1,204 windows) and the trailing edge (26.07% to 50.48%, 1,131 windows).

**Matched-detection-rate operating curves on BR fixed windows.** Because fixed-$\tau$ comparisons mix probability calibration differences with pick quality, we also compared A and B at matched detection rates using both closely matched discrete pairs from the 14-threshold grid (`br_matched_detection_pairs_10k.csv`, 17 pairs) and exact quantile-matched continuous curves across 18 detection levels from $D = 2\%$ to $50\%$ (`br_matched_detection_continuous_10k.csv`, setting each arm’s threshold to the upper $D$-quantile of its three-seed event-weighted peak P probabilities with weights $w_i/3$; 10,000 fixed-base crossed draws). For static PhaseNet, unconditional 0.5 s success and conditional 0.5 s hit rate cross near $D \approx 7.0\%$ (at $D = 7.0\%$, $\Delta$ success = −0.01 percentage points [−0.64, +0.56], $\Delta$ conditional hit = −0.05 percentage points). Above $D \approx 7\%$, static B leads static A in both unconditional success and conditional hit rate at matched detection (for example, discrete `A@0.10` [34.06%] versus `B@0.15` [34.51%]: success 7.84% versus 9.02%, $\Delta = +1.18$ percentage points [+0.07, +2.57]; conditional hit 23.01% versus 26.14%, +3.13 percentage points [−2.40, +6.02]; exact $D = 34.0\%$: +1.15 percentage points [+0.06, +2.53] in success and +3.39 percentage points [−2.17, +6.33] in hit rate; exact $D = 50.0\%$: +1.24 percentage points [+0.04, +2.71] in success), while static B’s conditional MAE remains higher at all 18 levels (+0.295 to +1.785 s; +1.274 s [+0.553, +2.566] for `A@0.10` vs `B@0.15` and +1.213 s [+0.500, +2.488] at $D = 34.0\%$). Only below $D \le 6\%$ (`A@0.40` [4.54%] vs `B@0.50` [4.22%]: success 2.65% vs 2.35%, conditional hit 58.39% vs 55.75%, conditional MAE 1.800 vs 2.611 s) does static A lead on all three metrics. For dynamic PhaseNet, A leads B on all three metrics across the entire 2%–50% range: at matched `A@0.40` vs `B@0.40` (both 4.83% detection), B minus A is −0.19 percentage points [−0.82, +0.31] in success, −3.92 percentage points [−15.00, +3.47] in conditional hit rate and +1.813 s [+0.824, +3.526] in conditional MAE; at $D = 34.0\%$ the gaps reach −1.09 percentage points [−2.44, +0.15], −3.20 percentage points [−9.22, +0.93] and +3.644 s [+2.087, +5.625]; at $D = 50.0\%$ they reach −1.35 percentage points [−2.53, −0.14], −2.71 percentage points [−7.44, +0.62] and +3.707 s [+2.155, +5.615] (Table S5.5c; Fig. 6c).

At 0.80, static A detected four arrivals in two seeds, none within 0.5 s. Static B detected 28 in three seeds. Its unconditional success rate was 0.004%, its conditional hit rate 6.84% and the mean of its seed-specific hit rates 3.76%. Its conditional MAE was 9.944 s. Pooling the detected weights across active seeds instead gives 2.449 s for A and 9.311 s for B. At 0.90, A detected nothing and B detected two arrivals in one seed. Neither was within tolerance. The single active seed gave 17.433 s MAE.

Dynamic A and B had five and seven detections at 0.80, distributed over all three seeds. Neither had a success within 0.5 s. Of 10,000 draws, 6,263 gave a paired conditional hit rate and 1,828 gave a paired conditional MAE. At 0.90 neither strategy detected an arrival. A dash denotes an undefined quantity. Zero denotes an observed rate of zero.

The original E5 decoder summary at 0.30 pooled errors and detected weights, $\sum_k A_k/\sum_k D_k$. For static A and B this gave 2.513 and 3.685 s; for dynamic A and B it gave 2.297 and 4.896 s. Table S5.5 gives each seed equal weight. The two calculations use the same picks (`BR_E5_threshold030_estimand_comparison.csv`).

For static PhaseNet, B had higher detection and unconditional success at all 14 thresholds on CEED, PNSN and expanded CRLBD (Table S5.6). At the highest threshold there were no static A detections in the trailing segment of expanded CRLBD. All timing scores in this section refer to windows containing P. Continuous-stream precision additionally depends on detections in windows without a reference arrival.

### Table S5.5 Detection, timing and matched-detection-rate operating points on the fixed BR grid

*(a) Static PhaseNet*

| $\tau$ | Detection (%) | Success (%) | Hit among detections (%) | Conditional MAE (s) | Detections (active seeds) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 58.39 / 77.98 | 9.49 / 11.76 | 16.25 / 15.08 | 6.393 / 9.212 | 20,360 (3) / 27,742 (3) |
| 0.10 | 34.06 / 51.63 | 7.84 / 10.24 | 23.01 / 19.83 | 5.285 / 7.931 | 12,285 (3) / 18,877 (3) |
| 0.15 | 22.16 / 34.51 | 6.66 / 9.02 | 30.07 / 26.14 | 4.297 / 6.559 | 8,258 (3) / 13,032 (3) |
| 0.20 | 15.72 / 24.28 | 5.79 / 7.89 | 36.83 / 32.47 | 3.541 / 5.431 | 5,951 (3) / 9,436 (3) |
| 0.25 | 11.56 / 18.09 | 4.91 / 6.80 | 42.45 / 37.58 | 3.031 / 4.523 | 4,400 (3) / 7,157 (3) |
| 0.30 | 8.53 / 13.43 | 4.11 / 5.74 | 48.15 / 42.73 | 2.530 / 3.751 | 3,312 (3) / 5,446 (3) |
| 0.35 | 6.21 / 10.34 | 3.33 / 4.90 | 53.62 / 47.36 | 2.086 / 3.142 | 2,442 (3) / 4,265 (3) |
| 0.40 | 4.54 / 7.76 | 2.65 / 3.95 | 58.39 / 50.91 | 1.800 / 2.732 | 1,756 (3) / 3,244 (3) |
| 0.45 | 3.21 / 5.82 | 1.98 / 3.07 | 61.62 / 52.72 | 1.649 / 2.599 | 1,213 (3) / 2,446 (3) |
| 0.50 | 2.17 / 4.22 | 1.37 / 2.35 | 63.21 / 55.75 | 1.222 / 2.611 | 812 (3) / 1,770 (3) |
| 0.60 | 0.77 / 1.68 | 0.495 / 0.92 | 64.34 / 55.08 | 0.841 / 2.959 | 304 (3) / 714 (3) |
| 0.70 | 0.137 / 0.398 | 0.054 / 0.135 | 39.73 / 33.81 | 1.227 / 4.650 | 59 (3) / 169 (3) |
| 0.80 | 0.008 / 0.054 | 0.000 / 0.004 | 0.000 / 6.84 | — / 9.944 | 4 (2) / 28 (3) |
| 0.90 | 0.000 / 0.003 | 0.000 / 0.000 | — / 0.000 | — / — | 0 (0) / 2 (1) |

*(b) Dynamic PhaseNet*

| $\tau$ | Detection (%) | Success (%) | Hit among detections (%) | Conditional MAE (s) | Detections (active seeds) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 55.24 / 77.66 | 10.40 / 10.29 | 18.82 / 13.24 | 6.302 / 10.672 | 19,611 (3) / 27,522 (3) |
| 0.10 | 30.73 / 47.69 | 8.39 / 8.59 | 27.31 / 18.01 | 4.858 / 9.673 | 11,333 (3) / 17,317 (3) |
| 0.15 | 20.63 / 29.49 | 7.06 / 7.16 | 34.24 / 24.30 | 3.948 / 8.309 | 7,824 (3) / 10,890 (3) |
| 0.20 | 15.22 / 19.21 | 6.20 / 5.98 | 40.75 / 31.15 | 3.210 / 6.872 | 5,876 (3) / 7,205 (3) |
| 0.25 | 11.44 / 13.19 | 5.34 / 5.09 | 46.72 / 38.60 | 2.715 / 5.513 | 4,510 (3) / 5,022 (3) |
| 0.30 | 8.76 / 9.60 | 4.48 / 4.27 | 51.15 / 44.44 | 2.280 / 4.709 | 3,451 (3) / 3,648 (3) |
| 0.35 | 6.70 / 6.89 | 3.67 / 3.51 | 54.85 / 50.99 | 1.789 / 3.911 | 2,614 (3) / 2,611 (3) |
| 0.40 | 4.83 / 4.83 | 2.90 / 2.71 | 60.06 / 56.14 | 1.501 / 3.315 | 1,861 (3) / 1,827 (3) |
| 0.45 | 3.29 / 3.23 | 2.17 / 2.02 | 66.01 / 62.55 | 1.347 / 2.540 | 1,286 (3) / 1,236 (3) |
| 0.50 | 2.20 / 2.22 | 1.49 / 1.41 | 67.74 / 63.47 | 1.276 / 2.381 | 846 (3) / 865 (3) |
| 0.60 | 0.73 / 0.83 | 0.483 / 0.56 | 66.52 / 67.11 | 1.052 / 1.853 | 288 (3) / 329 (3) |
| 0.70 | 0.157 / 0.204 | 0.077 / 0.092 | 48.90 / 45.30 | 1.070 / 2.880 | 62 (3) / 84 (3) |
| 0.80 | 0.009 / 0.017 | 0.000 / 0.000 | 0.000 / 0.000 | 1.802 / 4.799 | 5 (3) / 7 (3) |
| 0.90 | 0.000 / 0.000 | 0.000 / 0.000 | — / — | — / — | 0 (0) / 0 (0) |

*(c) Matched-detection-rate operating points on BR fixed windows (10,000 crossed draws)*

| Regime and match | Detection (%) A / B | Success (%) A / B | $\Delta$ success [95% interval] (pp) | Cond. hit (%) A / B | Cond. MAE (s) A / B ($\Delta$) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Static: A@0.10 vs B@0.15 | 34.06 / 34.51 | 7.84 / 9.02 | +1.18 [+0.07, +2.57] | 23.01 / 26.14 | 5.285 / 6.559 (+1.274) |
| Static: A@0.40 vs B@0.50 | 4.54 / 4.22 | 2.65 / 2.35 | −0.30 [−1.11, +0.24] | 58.39 / 55.75 | 1.800 / 2.611 (+0.810) |
| Dynamic: A@0.40 vs B@0.40 | 4.83 / 4.83 | 2.90 / 2.71 | −0.19 [−0.82, +0.31] | 60.06 / 56.14 | 1.501 / 3.315 (+1.813) |
| Dynamic: A@0.45 vs B@0.45 | 3.29 / 3.23 | 2.17 / 2.02 | −0.15 [−0.72, +0.33] | 66.01 / 62.55 | 1.347 / 2.540 (+1.193) |
| Static (exact $D = 4.5\%$) | 4.51 / 4.50 | 2.64 / 2.48 | −0.15 [−0.96, +0.44] | 58.47 / 55.13 | 1.806 / 2.599 (+0.793) |
| Static (exact $D = 7.0\%$) | 7.00 / 7.00 | 3.61 / 3.61 | −0.01 [−0.64, +0.56] | 51.59 / 51.54 | 2.258 / 2.670 (+0.412) |
| Static (exact $D = 20.0\%$) | 20.01 / 20.00 | 6.44 / 7.20 | +0.76 [−0.06, +1.84] | 32.20 / 36.02 | 4.076 / 4.849 (+0.773) |
| Static (exact $D = 34.0\%$) | 34.00 / 34.00 | 7.84 / 8.99 | +1.15 [+0.06, +2.53] | 23.05 / 26.44 | 5.284 / 6.498 (+1.213) |
| Static (exact $D = 50.0\%$) | 50.00 / 50.00 | 8.92 / 10.16 | +1.24 [+0.04, +2.71] | 17.84 / 20.31 | 6.093 / 7.819 (+1.726) |
| Dynamic (exact $D = 4.83\%$) | 4.83 / 4.83 | 2.90 / 2.71 | −0.19 [−0.82, +0.31] | 60.01 / 56.14 | 1.504 / 3.315 (+1.810) |
| Dynamic (exact $D = 20.0\%$) | 20.00 / 20.00 | 6.99 / 6.09 | −0.90 [−2.13, +0.06] | 34.93 / 30.42 | 3.891 / 6.958 (+3.067) |
| Dynamic (exact $D = 34.0\%$) | 34.00 / 34.00 | 8.66 / 7.57 | −1.09 [−2.44, +0.15] | 25.46 / 22.26 | 5.155 / 8.799 (+3.644) |
| Dynamic (exact $D = 50.0\%$) | 50.00 / 50.00 | 10.08 / 8.73 | −1.35 [−2.53, −0.14] | 20.17 / 17.46 | 6.062 / 9.769 (+3.707) |

*Note.* Entries are A / B. Detection and unconditional success use all eligible windows. Conditional hit rate uses the ratio of the two means. Conditional MAE gives equal weight to each of the three seed-specific means. In parts (a)–(b), counts sum the three seeds; parentheses give the number with at least one detection. Rates use event-equal weights. `br_14threshold_10k_crossed.csv` provides the unified 10,000-draw fixed-base crossed limits (PCG64 seed 2026121702) for parts (a)–(b). Part (c) summarizes discrete matched-detection threshold pairs (`br_matched_detection_pairs_10k.csv`) and exact quantile-matched operating levels (`br_matched_detection_continuous_10k.csv`) on the same 10,000-draw schedule; $\Delta$ denotes B minus A (pp = percentage points). A draw enters a contrast only when both arms supply all required denominators. At 0.70, 9,315 static and 9,172 dynamic draws of 10,000 supplied both conditional MAEs.

### Table S5.6 Static PhaseNet on CEED, PNSN and the two CRLBD panels

| Panel (windows) | $\Delta$ Det across `0.05–0.90` | $\Delta$ Succ $\le 0.5\text{ s}$ across `0.05–0.90` | $\Delta$ Cond. hit crossover | $\Delta$ Cond. MAE crossover | Key $\tau = 0.30$ contrasts ($\Delta$ Det / Succ / Cond. MAE) |
|---|---|---|---|---|---|
| CEED (141,842) | B 14/14 (+1.32 to +14.78 pp) | B 14/14 (+1.29 to +14.37 pp) | B 0.05–0.60; A 0.70–0.90 | B 0.05–0.50; A 0.60–0.90 | +12.50 pp / +13.22 pp / −0.038 s |
| PNSN (71,508) | B 14/14 (+1.20 to +10.16 pp) | B 14/14 (+1.17 to +10.04 pp) | B 0.05–0.50; A 0.60–0.90 | B 0.05–0.30 and 0.90; A 0.35–0.80 | +9.75 pp / +9.99 pp / −0.004 s |
| `CRLBD_A` (7,979) | B 0.05–0.60 and 0.90; A 0.70–0.80 | A 0.05–0.45 and 0.70–0.80; B 0.50–0.60 and 0.90 | A 0.05–0.80 (−0.51 to −0.19 pp); B 0.90 | A 0.05–0.80 (+0.024 to +0.063 s); B 0.90 | +0.01 pp / −0.27 pp / +0.029 s |
| `CRLBD_B` (7,979) | B 14/14 | B 14/14 | B 0.05–0.70 and 0.90; A 0.80 (−0.030 pp) | B 14/14 | +11.57 pp / +12.40 pp / −0.050 s |

*Note.* Letters indicate the strategy with the higher rate or lower MAE. Differences use unrounded values; pp denotes percentage points. In both US datasets the 95% intervals for the high-threshold conditional changes favoring A included zero. The US detection and unconditional success intervals were positive at all 14 thresholds. All five panels use the unified 10,000-draw fixed-base-weight crossed schedule (95% pointwise intervals; `e3_14threshold_nonbr_unified_10k.csv` and `br_14threshold_10k_crossed.csv`).

## 4. Training-design ablations and dynamic cropping diagnostics

### 4.1 Single-session explicit-time ablation

We define $\delta_{\text{time}} = \Delta_{\text{no-time}} - \Delta_{\text{full}}$ for fits from the same session. In CEED the conventional C contrast changed by +0.582 s [+0.483, +0.682]. MAE increased by 0.698 s for B and 0.116 s for A. The interior accounted for +0.432 s [+0.353, +0.512] at 78.25% weight. The leading and trailing edges contributed +0.188 and −0.038 s (Fig. S3a).

Full C in the matched session gave −0.015 s [−0.085, +0.052]. With and without time, respectively, the three seed contrasts were −0.046 and −0.124 s, −0.135 and +0.514 s, and +0.137 and +1.311 s. Only the second changed sign. The earlier cross-session estimate was +0.592405 s. It equals the matched shift (+0.581809 s) plus the change in full C (+0.123040 s) minus the change in the reduced model (+0.112444 s).

For CRLBD the rule interaction was −0.728 s [−0.882, −0.585] with time and −0.695 s [−0.841, −0.561] without it. The paired change was +0.033 s [−0.068, +0.134]. All three seeds reversed rank across evaluation rules in both fits. The sum of the two expanded-window edge contributions moved from −0.71346 to −0.68744 s. Its reduction, 100 times one minus the reduced-to-full ratio, was 3.65% [−6.21%, +12.96%]. This calculation uses $K_L + K_T$ under expanded evaluation, distinct from the paired change $H_L + H_T$ in Eq. (3).

### Table S5.7 Single-session explicit-time ablation across five panels (MAE in s)

| Panel | Full C A / B | Full $\Delta$ [95% interval] | No time A / B | No-time $\Delta$ [95% interval] | $\delta_{\text{time}}$ [95% interval] (positive seeds) |
|---|---:|---|---:|---|---|
| `CRLBD_A` | 0.411 / 0.487 | +0.077 [+0.025, +0.147] | 0.426 / 0.504 | +0.079 [+0.028, +0.151] | +0.002 [−0.047, +0.052] (1/3) |
| `CRLBD_B` | 1.282 / 0.630 | −0.651 [−0.804, −0.507] | 1.250 / 0.634 | −0.616 [−0.760, −0.479] | +0.035 [−0.051, +0.125] (2/3) |
| `CEED` | 1.716 / 1.701 | −0.015 [−0.085, +0.052] | 1.832 / 2.399 | +0.567 [+0.447, +0.686] | +0.582 [+0.483, +0.682] (2/3) |
| `PNSN` | 1.599 / 1.227 | −0.372 [−0.524, −0.247] | 1.655 / 1.255 | −0.400 [−0.575, −0.258] | −0.028 [−0.093, +0.030] (2/3) |
| `BR_fixed` | 6.222 / 7.742 | +1.520 [+1.162, +1.915] | 6.046 / 8.242 | +2.196 [+1.838, +2.578] | +0.677 [+0.366, +0.949] (2/3) |

*Note.* All five rows use the unified 95% pointwise crossed schedule (fixed Eq. (1) base weights, 10,000 canonical draws per dataset; `unified_e8_ablation_10k.csv`). Table S5.7 uses the matched C fits throughout. The data field `H_s` stores the quantity denoted here by $\delta_{\text{time}}$.

### 4.2 Dynamic per-epoch PhaseNet cropping, expanded-B checkpoint selection, and CZ ablations

The interaction $I$ is the expanded minus restricted change in the strategy contrast. With restricted validation, static and dynamic PhaseNet gave −0.576 s [−0.706, −0.464] and −0.555 s [−0.671, −0.451]. Their difference $J = I_{\text{dynamic}} - I_{\text{static}}$ was +0.020 s [−0.070, +0.119]. Expanded validation changed 11 of 12 epochs. The interactions were then −0.383 s [−0.491, −0.295] and −0.406 s [−0.506, −0.319], with $J = -0.023$ s [−0.097, +0.060]. All intervals use 10,000 paired crossed draws. Table S5.8 gives the panel-specific contrasts, where $D$ means dynamic minus static within one evaluation rule.

In the unified single-session 40-epoch TCN suite (18 runs, 720 checkpoints; 10,000 canonical crossed draws across all five panels), full 40-epoch expanded validation changed all 18 epochs and preserved the Corinth Rift reversal across C, Z and CZ (`TCN_40ep_crossed_crlbd.csv`). The paired interaction $I$ moved from −0.653 s [−0.808, −0.511] to −0.642 s [−0.782, −0.518] for C (paired shift +0.011 s [−0.100, +0.110]; edge share 101.4%), from −0.472 s [−0.588, −0.364] to −0.298 s [−0.397, −0.209] for Z (+0.174 s [+0.078, +0.275]; edge share 100.6%) and from −0.592 s [−0.724, −0.469] to −0.350 s [−0.457, −0.255] for CZ (+0.242 s [+0.136, +0.341]; edge share 105.0%), mirroring the narrowing in both PhaseNet regimes. On the external grids (`TCN_40ep_panel_contrasts.csv`, `TCN_40ep_per_seed_contrasts.csv`), BR penalties widened for C (+1.409 to +2.208 s, shift +0.798 s [+0.554, +1.037]), Z (+1.527 to +1.842 s, +0.314 s [+0.044, +0.585]) and CZ (+1.693 to +2.901 s, +1.208 s [+0.817, +1.589]), while CZ and Z stayed negative on CEED (−0.383 s [−0.459, −0.308] and −0.247 s [−0.300, −0.196]) and PNSN (−0.262 s [−0.377, −0.167] and −0.117 s [−0.207, −0.039]), and C stayed negative on PNSN (−0.369 s [−0.508, −0.251]). Only near-boundary CEED C reversed sign, moving from −0.217 s [−0.293, −0.146] to +0.172 s [+0.096, +0.247] (paired shift +0.390 s [+0.322, +0.456]; per-seed shifts from −0.213, −0.160 and −0.279 s to +0.173, +0.300 and +0.044 s) as early-stopped A lowered CEED MAE from 1.947 to 1.589 s and the interior contribution (+0.418 s) outweighed the combined edge contribution (−0.246 s). Applying the legacy two-budget rule inside the same 18 trajectories missed all 18 full 40-epoch optima and shifted CEED C in the opposite direction to −0.394 s (`TCN_40ep_legacy_two_budget_comparison.csv`).

For matched CZ, removing time changed the interaction from −0.604 s [−0.733, −0.482] to −0.440 s [−0.548, −0.338]. The difference was +0.164 s [+0.069, +0.258]. CZ, interior-augmented B (halved edge weight; archived key `CZ_match` / `CZ_matched_count`) gave −0.601 s [−0.740, −0.469], a shift of +0.003 s [−0.061, +0.055]. That arm simultaneously increased interior-crop records (77,053 to 95,921), updates per epoch (+19.7%) and halved edge-crop weights (Online Resource 2). Its restricted contrast was positive for two seeds and −0.677 ms for the third. In BR the conditional interior difference moved from +2.606 to +2.566 s (−0.040 s [−0.257, +0.174]; 10,000 crossed draws, `cz_match_br_interior_unified_10k.csv`).

In CEED, PNSN and BR, respectively, the changes from the baseline to the matched full-feature fit were +0.123, −0.004 and −0.142 s for C and +0.032, +0.157 and +0.274 s for CZ (`session_contrasts.csv`). The largest difference between the displayed Table 3 entries is +0.275 s; the unrounded change is +0.274410 s.

### Table S5.8 Dynamic PhaseNet interactions, expanded-B checkpoint selection, and CZ ablations ($\Delta$ in s)

| Comparison | `CRLBD_A` | `CRLBD_B` | `CEED` | `PNSN` | `BR_fixed` | `BR_dense` |
|---|---:|---:|---:|---:|---:|---:|
| Dynamic minus static PhaseNet, $D$ | −0.02747 | −0.00698 | +0.156 | +0.120 | +0.954 | +0.947 |
| Static PhaseNet (expanded-B 40-ep. selection) | +0.050 | −0.332 | — | — | +2.431 | — |
| Dynamic PhaseNet (expanded-B 40-ep. selection) | +0.026 | −0.380 | — | — | +2.930 | — |
| Full CZ (matched session; `CZ_static`) | +0.042 | −0.562 | −0.805 | −0.464 | +2.043 | — |
| CZ without time (`CZ_no_time`) | +0.032 | −0.408 | −0.601 | −0.405 | +1.611 | — |
| CZ, interior-augmented B (halved edge weight; `CZ_match`) | +0.026 | −0.575 | −0.792 | −0.500 | +2.050 | — |
| C (40-ep. session, restricted-A ref.) | +0.062 | −0.592 | −0.217 | −0.354 | +1.409 | — |
| C (40-ep. session, expanded-B 40-ep.) | +0.050 | −0.592 | +0.172 | −0.369 | +2.208 | — |
| Z (40-ep. session, restricted-A ref.) | +0.046 | −0.426 | −0.651 | −0.405 | +1.527 | — |
| Z (40-ep. session, expanded-B 40-ep.) | +0.024 | −0.274 | −0.247 | −0.117 | +1.842 | — |
| CZ (40-ep. session, restricted-A ref.) | +0.036 | −0.556 | −0.824 | −0.490 | +1.693 | — |
| CZ (40-ep. session, expanded-B 40-ep.) | +0.030 | −0.321 | −0.383 | −0.262 | +2.901 | — |
| C (legacy 2-budget baseline check, 9 checkpoints) | +0.074 | −0.639 | — | — | +1.905 | — |
| CZ (legacy 2-budget baseline check, 10 checkpoints) | +0.043 | −0.506 | — | — | +1.885 | — |

## 5. Supplementary figure descriptions

- **Fig. S3** gives the matched C shifts for CEED and BR and the PhaseNet differences by selection rule. Expanded-validation bars refer to dynamic PhaseNet on the three panels evaluated under both rules.
- **Fig. S4** gives detection and conditional MAE for static PhaseNet in CEED and PNSN.

## 6. Accompanying CSV table directory

- `E1_oracle_constant_reference.csv`, `E1_AB_decomposition.csv`, `E1_position_distribution.csv`, `br_marginal_geometry_10k.csv`, `table_s5_3_unified_10k.csv`, and `phasenet_gap_closures.json`: constants, positions, pairing gains, and unified 10,000-draw marginal-geometry intervals (Tables S5.2–S5.3).
- `BR_static_dynamic_14threshold_main.csv`, `BR_static_dynamic_14threshold_per_seed.csv`, `BR_static_dynamic_14threshold_summary.csv`, `br_14threshold_10k_crossed.csv`, and `e3_14threshold_nonbr_unified_10k.csv`: whole-grid, per-seed, and segment estimates with unified 10,000-draw fixed-base crossed limits across all five panels.
- `br_matched_detection_pairs_10k.csv`, `br_matched_detection_pairs_per_seed.csv` and `br_matched_detection_continuous_10k.csv`: discrete matched-detection threshold pairs (pooled and per-seed) and continuous 18-level quantile-matched operating curves on BR fixed windows (10,000 fixed-base crossed draws).
- `E3_multithreshold_summary.csv` and `E3_multithreshold_bootstrap.csv`: static PhaseNet on five panels. `E5_static_dynamic_interactions.csv` and `E5_bootstrap_results.csv` retain the original decoder and pooled-ratio results. Table S5.5 uses the equal-seed conditional MAE.
- `unified_e8_ablation_10k.csv`, `cz_match_br_interior_unified_10k.csv`, `E8_same_platform_ablation.csv`, `session_contrasts.csv`, `expanded_validation_selection.csv`, `TCN_40ep_panel_contrasts.csv`, `TCN_40ep_crossed_crlbd.csv`, `TCN_40ep_per_seed_contrasts.csv` and `TCN_40ep_legacy_two_budget_comparison.csv`: unified 10,000-draw matched C comparisons, historical limits, session differences, legacy two-budget TCN selection and full 40-epoch symmetric TCN expanded-validation contrasts, crossed interactions, per-seed breakdowns and two-budget diagnostics. See Online Resource 3 for the 95% crossed CRLBD limits.

---


# Supplementary Figures (Figs. S1–S4)

![Fig. S1](figures/FigS1.png)

**Fig. S1** Conditional MAE differences (B minus A) for 40-epoch CZ on 9,305 BR interior windows. The nine groups combine epicentral distance and broadband vertical SNR. Bars show pointwise 95% crossed intervals (10,000 draws). The columns give counts of earthquakes, stations, records and windows.

![Fig. S2](figures/FigS2.png)

**Fig. S2** Repeated picks for 40-epoch CZ. **(a)** MAE on 37,715 BR windows at 19 target positions. Bars show 95% pointwise crossed intervals (10,000 draws). **(b)** Mean signed error, pick minus reference, at each position. Targets are equally spaced on the plot. **(c)** Mean absolute drift for pairs 15 s apart in CEED (70,562 pairs, 10,000 draws) and BR (5,792 pairs, 10,000 draws). Bars show 95% pointwise crossed intervals.

![Fig. S3](figures/FigS3.png)

**Fig. S3** Training comparisons. **(a)** Change in the C contrast after removing time coordinates, $\delta_{\text{time}} = \Delta_{\text{no-time}} - \Delta_{\text{full}}$. Bars give the total and the three additive terms for CEED and BR. **(b)** Static and dynamic PhaseNet with restricted validation. Hatched bars give dynamic PhaseNet with expanded validation on restricted CRLBD, expanded CRLBD and BR fixed windows.

![Fig. S4](figures/FigS4.png)

**Fig. S4** Static PhaseNet at 14 thresholds. **(a, b)** Detection in CEED (141,842 windows) and PNSN (71,508 windows). **(c, d)** Conditional MAE on the same grids. Table S5.6 summarizes the directions. `E3_multithreshold_summary.csv` gives the individual rates.
