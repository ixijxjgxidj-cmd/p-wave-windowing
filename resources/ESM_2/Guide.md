# Waveform features, P arrival models and checkpoint selection

## Files and conventions

- `features.csv` lists the 46 conventional channels in input order. Channel numbers start at 1. Z, N and E in the component column mean vertical, north and east.
- `grid.csv` maps each candidate to its inclusive token range and waveform sample centres. All indices start at 0. Times are seconds from window start.
- `parameters.csv` gives trainable parameter counts including biases for each temporal convolutional network (TCN).
- `selection.csv` reports the selected epoch, validation mean absolute error (MAE) in seconds, file size in bytes and SHA-256 identities for each strategy, seed and budget.
- `overlap.csv` summarizes the eight pretraining metadata sources and the BR station comparison. Distances are in kilometres.
- `software.csv` lists the versions documented in the original analysis records. `figure_environment.csv` gives the packages and versions used to prepare the figures and supplementary tables.

## Waveform and candidate grid

A window contains 3,001 samples per component at 100 Hz, including both endpoints. For component c, let r_c be the raw waveform, μ_c its window mean and σ_c its population standard deviation. Inputs must be finite with positive σ_c. Let ε = 10⁻¹⁰ and δ = 10⁻⁶. Define x_c = (r_c − μ_c)/(σ_c + ε) and p_c = x_c². All logarithms are natural unless marked otherwise.

Compute the conventional channels at the 749 encoder token centres g = 3 + 4j samples for j = 0 through 748. For candidate k from 0 through 248, average tokens 3k, 3k + 1 and 3k + 2 separately for each channel. The centre is 7 + 12k samples. Candidate 249 averages tokens 747 and 748 at samples 2991 and 2995. Its centre is 2993. The final step is 0.10 s and the preceding steps are 0.12 s. Use the same pooling for both inputs. Compute nonlinear features and products before pooling.

## Conventional channels 1–41

At each g, use the following definitions for the symbols in `features.csv`. Widths are sample counts. Each three-channel group follows Z, N, E order.

- Channels 1–2 give t = 2g/3000 − 1 and t². Channels 3–5 give A_c = ln(σ_c + ε) in the original numerical amplitude scale of the record.
- Channels 6–14 give E_c(w) = ln(1 + mean of p_c over the w samples centred on g) for w = 5, 21 and 101. Reflect across the outer sample edges, so indices −1 and 3001 map to 0 and 3000.
- For the next two groups, let P_c(a,b) be the sum of p_c over [a,b) after clipping both endpoints to [0,3001], divided by the larger of 1 and the clipped interval length.
- Channels 15–23 give D_c(w) = ln(P_c(g,g+w) + δ) − ln(P_c(g−w,g) + δ) for w = 10, 50 and 200. The centre sample belongs to the later interval.
- Channels 24–29 give R_c(s,l) = ln(P_c(g−s+1,g+1) + δ) − ln(P_c(g−l+1,g+1) + δ) for (s,l) = (10,100) and (50,200). Both intervals include g.
- Channels 30–38 multiply each E_c(w) by A_c. Channels 39–41 multiply E_c(21) by t.

The implementation uses float64 waveform statistics and power calculations. It casts channels 1–14 to float32 before forming products, using the float64 log amplitude for the amplitude products. The assembled 41 channels are float32.

## Multiband channels 42–46

The DKPN signal processor uses its matrix interface at revision `cbced5a58282ff6ad2703f9c9f41f8728e334bd0`. It demeans each float32 component and divides by its population standard deviation plus ε. For band b from 0 to 6, filter each normalized component with a forward ObsPy Butterworth bandpass using one corner parameter and edges 0.375 × 2ᵇ and 0.75 × 2ᵇ Hz. There is no taper, reverse pass or additional linear detrend. Denote the filtered sample by y_cb(n).

For any series v define L(v)(n) = v(n)/400 + (399/400)L(v)(n−1), with state zero before sample 0. For each component and band compute q = y_cb² and H_cb = q / (L(sqrt(L(q²))) + δ). Set H_cb to zero at samples 0 through 399 after filtering. Keep the filtered waveforms available for motion features throughout the window.

At each sample let b_c be the smallest band index maximizing H_cb for component c. Take b* = max(b_Z,b_N,b_E) and read all three filtered components from that same band. Write V = y_Z at b* and h = hypot(y_N,y_E) at b*. Define S(v) = v/(population standard deviation of v + ε) over all 3,001 samples without subtracting the mean. Cast the five feature series to float32 before this scaling.

- Channels 42–44 give S(F_c) where F_c = log10(1 + max over bands of H_cb).
- Channel 45 gives I = atan2(V,h)/(π/2) if the window maximum of h exceeds the window maximum of V divided by 1000. Otherwise the entire incidence series is zero. I receives no S scaling.
- Channel 46 gives S(M) where M = log10(1 + hypot(h,V)).

Sample the five series at g, then pool. The first 400 samples of the three characteristic functions are zero. This rule does not zero the incidence and modulus channels.

## Frozen representation and scaling

The Z input uses SeisLM-base from `ltlltl2006/seislm-base` with model file SHA-256 `327b726ed779bab9284dc6a9023d36fa1822a07c6a0a33ed6b25953f17599ce6`. The encoder has 11,359,568 frozen parameters. Compute x in float64, cast to float32 and encode in evaluation mode with gradients disabled. Two convolutions of width 3 and stride 2 establish the token spacing. The encoder returns 749 vectors of width 240. Pool each channel as above. CZ places the 46 conventional channels before the 240 encoder channels.

Pool in float32, store in float16 and return to float32 for scaling. Restricted training used cached features. In a 16-record comparison with a fresh extraction, the maximum absolute difference was zero for C and 0.001953125 for Z. The Z comparison exceeded the initial absolute threshold of 0.0001 and passed the subsequent check based on float16 spacing with a separate near-zero bound.

Fit one mean m and scale d per channel over the 95,921 restricted CRLBD training records and all 250 candidates, weighting each entry equally. Accumulate the first two moments in float64. Use d = sqrt(max(mean of squared values − m², 0)), replacing d with 1 when d ≤ 10⁻⁶. Store both statistics in float32. Apply (value − m)/d to both strategies and all evaluations without refitting.

## Network and optimization

Transpose each 250 by D sequence to channels first. The biased width-1 input convolution maps D channels to 32 followed by exact GELU. Each residual block computes GELU of its input plus a biased width-3 convolution of that input. Dilations are 1, 2, 4, 8, 16, 32, 64 and 128. Pad each side with as many zeros as the dilation. Stride is 1 throughout. There is no dropout or normalization layer. The nominal receptive field spans 511 candidates. A biased width-1 linear output convolution gives one logit per candidate. The earliest maximum determines the pick. Add its time to the window start for the absolute pick.

The projection has 32(D + 1) parameters. Each block has 32(3 × 32 + 1) parameters and the output has 33. The totals are 26,369 for C, 32,577 for Z and 34,049 for CZ.

Strategy A restricts training positions to samples 300–2699. Strategy B expands them to samples 7–2993 with crop seed 2026120601. Both use the same 8,306 restricted validation records. For reference sample p and candidate centre u_k, normalize exp(−0.5((u_k − p)/10)²) across candidates to obtain target probabilities. Multiply the cross-entropy against the log softmax by N/(J n_e), where N is the training record count, J the training earthquake count and n_e the record count for earthquake e. Average weighted losses over the actual batch size.

Use batches of 64 including the final partial batch. Clip the global gradient L2 norm at 5 before each update. AdamW uses a constant learning rate of 0.001, betas 0.9 and 0.999, epsilon 10⁻⁸ and weight decay 0.0001. The foreach, fused and capturable options are disabled.

Each run seeds Python, NumPy and PyTorch including all CUDA devices with 20261106, 20261107 or 20261108. A NumPy default generator initialized with the same seed permutes training rows each epoch. PyTorch uses one intra-op and one inter-op thread, float32 with highest matrix multiplication precision, deterministic algorithms and deterministic cuDNN. cuDNN benchmarking, automatic mixed precision and TF32 are disabled. The cuBLAS workspace setting is `:4096:8`.

Continue from the final epoch-20 model, optimizer, random states and selection history through epoch 40. After each epoch average absolute errors within earthquake and then across earthquakes. Select the earliest minimum within each budget, counting epochs from 1. The full checkpoint digest in `selection.csv` comes from the selection record. The local file columns identify the verified evaluation copies. Z uses compact exports retaining the selected head and scaler. C and CZ use full checkpoints.

## Pretraining metadata coverage

The station audit compares 23 BR network sites in the screening inventory with current SeisBench metadata for eight published sources. A station key combines network, station code, latitude and longitude, so a station with several reported locations can contribute several keys. Compare network codes, network and station pairs, and bare station codes separately. None matched BR. For located keys, compute great-circle distances using a radius of 6371.0088 km and coordinates tabulated to five decimal degrees. The nearest site was about 197 km away. No site was within 10 km. Extra digits in the table preserve the calculation from rounded coordinates.

GEOFON and OBST2024 lack coordinates for 25 and 12 keys respectively. The INSTANCE comparison uses InstanceCounts. The exact mixture of INSTANCE records used during pretraining is uncertain. PNW shares regional networks including UW, CC, PB and UO with the 2025 Pacific Northwest sample. CRLBD and CEED do not appear by name among the eight sources. Shared stations remain possible, as do shared events during the CRLBD period. The external events postdate the 2024 model release. The historical trace list and exact metadata snapshots used for training are unavailable, so the BR finding is limited to the examined metadata.

## Software evidence and limits

The software table separates training records, statistical analysis snapshots, a Brazil inference pilot, a preparation host inventory and a reference requirements file. Several analyses may share an environment. An omitted package has no confirmed version for that scope. A registry entry describes the host, and the reference requirements describe an audited installation. Neither establishes which packages a particular job imported.

The original runs have partial dependency records. The Z-only training, external inference and statistical analyses lack complete run-specific inventories of direct and transitive dependencies. The figure environment is recorded separately. Its versions apply to the preparation of the present figures and accompanying tables.
