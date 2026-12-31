# Retraining on parts of the public teacher data

One more pass of LoRA training of TinyAstral-4B on a chosen part of `kehong/TinyAstral-SFT` (CC BY-NC-SA 4.0, not included here). Every arm has the same number of rows unless noted. No benchmark task of LIBERO-PRO is used for training.

| File | What it does |
|---|---|
| `train_rows.py` | trains on a list of row ids; `--state N` saves every N steps so a stopped run resumes |
| `pick3.py` | twice as many random rows |
| `pick4.py` | rows of one benchmark only |
| `pick5.py` | every row that follows a negative or uncertain report of the harness, the rest random, same benchmark mix |
| `report_rows.py` | counts how the teacher reacts to such reports |
| `rt_cmp.py` | paired comparison on RoboTwin, tasks resampled |

Rules (which comparison counts, what interval is needed) are fixed before each run.
