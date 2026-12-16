# Seismic record selection and P arrival window placement

## Counting records, windows and pairs

A record links one earthquake and station to a three-component waveform and a reference P arrival. The same record can supply several windows. Each window contains 3,001 samples per component in vertical, north and east order at 100 Hz, including both endpoints of 30 s. We subtract the window start from the reference time and retain positions from 0.07 through 29.93 s. A nonfinite sample or zero population standard deviation in any component disqualifies a window.

For cross-window consistency we require two valid fixed-grid windows of the same record with the same reference time and starts exactly 15 s apart. All 70,562 California and 5,792 Brazilian dual-window records satisfy this test. Each contributes two windows to timing evaluation and one pair to consistency evaluation. Neither the two Greek evaluation rules nor the Brazilian dense shifts enter these pair counts.

## Greece

The Corinth Rift Laboratory Benchmark Dataset (CRLBD) v1.0.1 covers June 2018 through December 2024 (Zenodo DOI 10.5281/zenodo.21620238). GI-NOA and SL-NKUA supplied manual P arrivals. We use `trace_P_arrival_sample` relative to `trace_start_time`, with `trace_name` as the record key and `source_id` as the earthquake key. Each 120 s record has 12,000 samples per component. The HH, EH and HN families represent broadband velocity, short-period velocity and strong-motion acceleration instruments. Waveforms remain in digital counts.

The release assigns whole earthquakes to training, development and test partitions. We set aside all 67,727 test records. For each station we join network and station codes with a period, prepend `D3|station|` and compute SHA-256 over UTF-8 bytes. We reserve the station when the first 16 hexadecimal digits interpreted as an integer give remainder zero on division by five. This removes 38,179 training and 6,461 development records. The remaining subsets share stations.

We sort the 1,392 remaining development earthquake identifiers by ascending SHA-256 of `D3-C4-select|` followed by the identifier. The first 696 supply 8,306 validation records and the other 696 supply 7,979 held-out records. Training uses 95,921 records. The official test partition remains unused.

### Reproducing the two draws

All sample indices start at zero. Subtract the target sample from the parent P index to obtain the window start. Both rules fit without padding.

For the restricted rule, rank training and development separately before dividing development by earthquake. To hash a list, append its compact ASCII-escaped JSON representation to the indicated prefix, with commas and no spaces. Compute SHA-256 over the UTF-8 bytes and interpret the full digest as a nonnegative hexadecimal integer. Use the literal split strings `train` and `dev`.

1. Sort by increasing hash of `D3|position-order|` followed by `[20261105,split,false,event_id,record_id]`. The Boolean denotes a station outside the reserved set.
2. Divide the zero-based rank by 12 and take the remainder as the bin index.
3. Hash `D3|p-within-bin|` followed by `[20261105,split,event_id,record_id,bin_index]`. Add the remainder modulo 200 to 300 plus 200 times the bin index. Each bin contains 200 possible samples. Validation and held-out counts can differ within a bin because the event division follows bin assignment.

For the expanded rule, sort all 112,206 eligible record identifiers together in lexicographic order. Use NumPy Generator with PCG64 seed 2026120601 to draw 112,206 signed 64-bit integers uniformly from 7 through 2,993 inclusive in one call. Validation identifiers occupy their places in this sequence. Both strategies use only the restricted validation windows for checkpoint selection. Training uses one window per record per strategy and held-out evaluation uses one per record under each rule.

## California

The AI4EPS California Earthquake Event Dataset (CEED) sample covers January through December 2025. The Hugging Face dataset `AI4EPS/CEED` has changed since revision `14ff42cd316731f41c685858e1d96434ac49ac0f`. The historical revision link returned HTTP 404 during source verification. The regional archives are NCEDC (DOI 10.7932/NCEDC) and SCEDC (DOI 10.7909/C3WD3xH1). Count identifiers separately by data center. A regional alias can therefore contribute two catalog events.

All 72,144 records have `p_phase_evaluation_mode` equal to `manual`. Use `p_phase_time` relative to `begin_time` for eligibility. The rounded `p_phase_index` can differ by up to 5 ms. The 12,288 samples per component represent calibrated velocity in micrometres per second or acceleration in micrometres per second squared. The instrument field supplies the two-letter channel family.

Starts at 0, 15, 30, 45, 60, 75 and 92.87 s from record onset yield 505,008 candidates. The last window ends at the final sample. Of 143,563 candidates in the time range, 1,721 lack common waveform support across 864 records. The record-level exclusions combine waveform and label checks and do not identify a separate physical cause for each failed window. The remaining 141,842 windows cover 718 single-window and 70,562 dual-window records. The 17.87 s final step contributes no pair.

## Pacific Northwest

This sample spans 8 January through 31 December 2025. The University of Washington contributed origin solutions and P picks to USGS ComCat (DOI 10.5066/F7MS3QZH). We use the QuakeML arrival link `pickID` to recover the P pick time, requiring `evaluationMode` of `manual` and `evaluationStatus` of `reviewed`. EarthScope FDSN dataselect and station services supplied waveforms and StationXML. The sample is defined by the service records and dates.

The 16 primary networks include broadband, short-period and strong-motion instruments. PB contributed borehole short-period records. Native rates were 40, 50, 100, 125, 200 and 500 Hz. We used StationXML azimuth and dip to orient the three components, including 3,768 records with 1, 2 and Z components. Finite-impulse-response resampling used observed samples without padding. Waveforms remain in digital counts. The response input quantity determines eligibility.

Starts at −50, −20, 10, 40 and 70 s from origin time yield 393,240 candidates for 78,648 catalog pairs. Of these candidates, 32,168 lack usable numerical inputs. The remaining 361,072 windows cover 72,590 records. Across all input quantities, 289,189 windows fall outside the arrival range, leaving 71,883. Applying the motion filter first removes 1,890 voltage windows, then the arrival range removes 287,674 motion windows. The primary sample contains 66,904 velocity and 4,604 acceleration windows. The 375 eligible voltage windows at UW.RATT form a separate sensitivity sample. The 30 s spacing permits at most one eligible window per record.

## Brazil

The University of Brasília network (BR) sample covers January 2025 through October 2026. IAG-USP supplied QuakeML through the moho event service and station metadata and waveforms through the seisrequest FDSN services. We require a unique link from a preferred-origin P arrival through `pickID` to a P pick and use its time. The catalog reports manual evaluation mode and leaves evaluation status unspecified.

The catalog screen excludes earthquake regions bounded by 32–42° N and 125–114° W, 41–50° N and 127–116° W, and 34–42° N and 19–29° E. Restriction to BR stations with three 100 Hz channels and epicentral distances up to 30° leaves 6,244 pairs from 14 stations. We request 60 s before to 90 s after each pick. Broadband velocity channels HHZ, HHN and HHE retain their digital counts.

Continuous screening requires all three channels, native 100 Hz sampling, no gaps or overlaps, finite values, positive variance per channel and at least 45 s on each side. Failures comprise 182 missing channels, 78 gap or overlap cases, 84 records with a constant channel and three with insufficient span. All 5,897 passing records from 13 stations supply the sampling frame for both analyses. Short flat intervals in BR.ITTB HHZ can still invalidate individual windows.

### Fixed UTC grid

Starts on multiples of 15 s UTC yield 11,741 time-eligible windows from 5,844 dual-window and 53 single-window records. The variance check removes 101 windows across 52 records. Of the original 5,897 records, 49 lose all windows, 56 retain one and 5,792 retain two. The 11,640 retained windows represent 1,293 earthquakes.

### Dense shifts

Sample 2,000 records before fixed-window variance exclusions. Cross station code with epicentral distance in degrees using the labels `<=10`, `(10,20]` and `(20,30]`. For each nonempty cell multiply its size by 2,000 divided by 5,897. Round down with a minimum of one. Allocate remaining places in descending order of the unrounded quota minus the assigned count, skipping full cells. Break ties by lexicographic station code and then literal distance label.

Visit cells in the same lexicographic order. Within each cell preserve the original waveform file order and then the record index within each file. Use a single NumPy PCG64 generator seeded with 20261212 and call `choice` once per cell without replacement. The selected records span 963 earthquakes. Exact identifier replay requires the original record order.

For each target, round the start to the nearest 100 Hz sample on the continuous record. The realized position can differ by up to 5 ms. The first two targets cover the leading edge, the next 11 the interior and the last six the trailing edge. The variance check removes 285 of 38,000 windows. Fourteen records lose every position, one retains nine and one retains ten. The remaining 1,984 retain all 19. The 37,715 valid windows cover 1,986 records from 961 earthquakes. Position-specific comparisons therefore have slightly different record sets. Of these 1,986 records, 1,967 also have a complete fixed-grid pair.

## Table directory

All CSV files use UTF-8. Counts refer to distinct entities within each row. Events and stations can recur across rows. Blank window counts mark record-level stages.

- `screening.csv` gives earthquake, station, record and window counts for each selection or exclusion group.
- `channels.csv` groups records by network, code and input quantity. Codes are CRLBD and CEED families, PNSN catalog pick channels and the BR triplet. Counts cover the full Greek and California event samples, primary Pacific Northwest records and continuous BR records passing screening. CEED uses `micro m/s` and `micro m/s^2` for calibrated amplitudes.
- `restricted_bins.csv` gives inclusive sample bounds and restricted Greek counts by subset.
- `fixed_windows.csv` counts records with zero, one or two primary windows and pairs separated by exactly 15 s.
- `ceed_starts.csv` gives candidate, in-range, excluded and retained counts by start sample at 100 Hz.
- `pnsn_units.csv` separates numerical availability, time eligibility and primary use by input quantity.
- `br_catalog.csv` follows the initial catalog pairs through the distance screen.
- `br_strata.csv` gives nonempty cell sizes, allocations, records retaining any or all positions and valid windows.
- `br_positions.csv` gives targets in seconds, realized position extrema in nanoseconds from window start and counts at each target.
- `br_support.csv` cross-tabulates valid fixed and dense window counts per sampled record, including zero counts.
