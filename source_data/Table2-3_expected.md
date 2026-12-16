| Dataset and use | Earthquakes | Stations | Records | Evaluation windows |
|---|---:|---:|---:|---:|
| Greece, CRLBD training | 8,350 | 91 | 95,921 | — |
| Greece, CRLBD validation (checkpoint selection) | 696 | 82 | 8,306 | — |
| Greece, CRLBD held-out evaluation | 696 | 77 | 7,979 | 7,979 per rule |
| California, CEED fixed grid | 19,108 | 1,098 | 71,280 | 141,842 |
| Pacific Northwest, PNSN fixed grid | 4,672 | 716 | 71,508 | 71,508 |
| Brazil, BR fixed grid | 1,293 | 13 | 5,848 | 11,640 |

| Dataset | Strategy A MAE (s) | Strategy B MAE (s) | B − A (95% descriptive interval, s) |
|---|---:|---:|---|
| California, CEED | 1.731 | 0.894 | −0.837 [−0.934, −0.781] |
| Pacific Northwest, PNSN | 1.357 | 0.736 | −0.621 [−0.707, −0.545] |
| Brazil, BR | 7.148 | 8.916 | +1.768 [+1.321, +2.302] |

| Dataset | PhaseNet original MAE (s) | PhaseNet INSTANCE MAE (s) |
|---|---:|---:|
| California, CEED | 0.484 | 0.633 |
| Pacific Northwest, PNSN | 0.526 | 0.839 |
| Brazil, BR | 6.352 | 7.341 |
