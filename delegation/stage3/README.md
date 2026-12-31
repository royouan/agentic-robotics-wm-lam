# Stage 3: only the report changes

Does a wrong harness report, by itself, make the planner undo a finished task? The logs show that it re-grasps after a false `OFF_TARGET` much more often than after `OK`, but those are different scenes. Here the planner continues from the same restored state and sees `ok`, `off` or `unseen`.

| File | Content |
|---|---|
| `report_swap.py` | one episode: freeze after a place, continue once per report |
| `run_swap.py`, `swap_lane.sh` | many episodes; servers for one GPU |
| `analyze_swap.py` | paired tables and the gate |
| `test_swap.py` | checks without a GPU |

```bash
. $TA_ROOT/bench/tools/env_rt.sh && $PY test_swap.py
./swap_lane.sh 0                      # waits until stage 2 has finished; touch $OUT/STOP to end early
PLANNERS="ta4b base4b" ./swap_lane.sh 0
REPORTS="ok off unseen off_nohint" OUT=$TA_ROOT/runs/stage3_hint ./swap_lane.sh 0
$PY analyze_swap.py $TA_ROOT/runs/stage3
```

Use a new `OUT` whenever the planners, reports or repeats change. Two lanes may share one `OUT` with the same settings.

## Rules (confirmed by the user on 2026-12-30, before the first run)

- Primary: `solved` states, `off - ok`, share of runs that grasp or push the same object again within 4 calls and before `done`. Effect if the 95 % interval is above 0.
- Second: final success, `off - ok`, interval below 0. Without it, the false report costs calls but not success.
- Everything else (`unseen`, `lost`, `missed` states) is descriptive.
- 40 `solved` states per planner; no decision before that.
- Development seeds and the 35 development tasks only.

## Control: is it distillation? (written 2026-12-31, before this run)

`PLANNERS="ta4b base4b" CROSS=1 KINDS=solved QUOTA=20 REPORTS="ok off off_nohint" OUT=$TA_ROOT/runs/stage3_control ./swap_lane.sh 0`

20 `solved` states reached by each planner; both planners continue all 40.

- Control test: `(off - ok)` redo of ta4b minus the same of base4b, same states. Interval above 0: the distilled model follows the false report more. Below 0: less. Contains 0: undecided, and no claim about distillation is made. That is not evidence that they are equal.
- base4b's own `off - ok` redo, interval above 0: the undistilled model follows the false report too.
- `off - off_nohint` (does the "re-grasp" sentence matter?), final success, and the split by source planner are descriptive.
- No states are added after seeing the result. The first run (`runs/stage3`) is not pooled with this one.
- Limits: 40 states only show a large difference. Half of the states continue the other planner's conversation. The two models differ in all of their training, not only in how they treat reports.

## What it cannot show

- Only states with empty grippers are used, because grip contacts cannot be saved.
- The restore test of stage 1/2 did not meet its original rule (9 of 12, needed 10). All reports start from the restored state, so the comparison is still like with like, but runs repeated from one state are not identical. One state in ten is repeated to measure this.
- Only one report is replaced. Later `verify`, `locate` and `done` calls measure the real scene and may contradict it, or be wrong themselves. The harness's own memory keeps the real measurement.
- `off` always claims 5 cm, in a direction fixed per state. Real false alarms vary, and some say that the object fell over.
- In `missed` states the simulator only says that the whole task is not solved, so the place itself may have been fine.
- RoboTwin only. LIBERO-PRO has no state restore here.
