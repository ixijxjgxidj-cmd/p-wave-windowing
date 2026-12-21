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
