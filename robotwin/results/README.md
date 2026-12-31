# RoboTwin-50 results (2026-12-31)

| File | Content |
|---|---|
| `episodes.csv` | one row per finished episode of every model |
| `table.txt` | success of every model, and differences on the same episodes against `ta4b` and `base4b` (95 % intervals, tasks resampled) |
| `retrain_A_vs_ta4b.txt` | three seeds of retraining arm A against `ta4b`, episodes 4-9, rule fixed beforehand |
| `retrain_R_vs_ta4b.txt` | the same comparison for arm R (one seed, trained on RoboTwin rows only) |
| `calls.txt` | model calls per episode, successes and failures apart |

Models were run on different episode ranges (0-3, 4-9 or 0-9), so compare them only on shared episodes, not by their overall success rates.
`dump_bin_bigbin` episodes 4 and 9 and `put_bottles_dustbin` episode 2 gave no result for any model that ran them.
