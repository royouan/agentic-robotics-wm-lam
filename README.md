# agentic-robotics-wm-lam

Experiments on small tool-using robot agents: does the planner know what its next tool call will do, and would a different call have worked?
Built on the [TinyAstral](https://github.com/Garfield-kh/TinyAstral) harness and [Guava](https://github.com/hdacnw/guava-release) MuJoCo tasks.

| Path | Content |
|---|---|
| `microg/` | Microgravity mode for the Guava scenes, and tools that measure contact and motion instead of assuming gravity |
| `patches/` | Our changes to TinyAstral |
| `scripts/` | Servers, episode collection, outcome-prediction probe, alternative-action test |
| `tinyrl/` | Raising TinyAstral-4B on LIBERO-PRO: GRPO, layer reuse, self-exploration |
| `robolab/` | Runs the unchanged TinyAstral planner and tools in [RoboLab](https://github.com/NVlabs/RoboLab) (Isaac Sim, DROID robot) |
| `robotwin/` | RoboTwin-50 (bimanual) evaluation of all trained models with the unmodified TinyAstral harness |
| `delegation/` | Adaptive delegation: at which decision points should the harness decide instead of the planner? Results: [delegation/RESULTS.md](delegation/RESULTS.md) (Korean) |
| `viewer/` | Browse all episodes by failure type, step by step |
| `tests/sim_test.py` | Tool test without a GPU or a model |

## Experiments

| Experiment | Question | Code | Status |
|---|---|---|---|
| Outcome prediction | Does the planner know what its next tool call will do? | `scripts/probe.py` | run |
| Alternative actions | Would a different tool call have worked in the same state? | `scripts/alt.sh` | run |
| Microgravity | Does the harness still work without gravity? | `microg/` | pilot run |
| RoboLab | Do the TinyAstral tools run in another simulator and robot? | `robolab/` | one task checked |
| LIBERO-PRO reproduction | Does the released 4B reach its reported success rate here? | `tinyrl/grpo/run_fast.sh` | run on two machines |
| Repeated attempts | How often does the unchanged 4B succeed at least once in 8 tries? | `tinyrl/grpo/signal.sh` | run on two machines |
| Vanilla GRPO | Does plain GRPO with LoRA raise the success rate? Two learning rates | `tinyrl/grpo/loop.py`, `train.py` | evaluated on two machines |
| Layer reuse, untrained | Does running some middle layers twice help without training? | `tinyrl/mkloop.py`, `grpo/loopB.sh` | run |
| Layer reuse, trained | Do repeated layers that start as an exact copy of the original output help after training on the model's own successes? | `grpo/loopB.sh`, `train_sft.py` | evaluated: no clear gain |
| Self-exploration | Does training on its own successes, then exploring again, turn "sometimes solved" into "solved"? | `grpo/climb.sh` | running |
| Focused GRPO | Does GRPO work better on 16 tasks than on 150? | `grpo/focus.sh` | running |
| Hints, LIBERO-90 | Does the 4B succeed more often when it sees its own successful attempt, as a whole or one next call at a time? | `grpo/l90.sh`, `hint90.sh` | code ready |
| Changing one call | Return to the same moment, run other calls of the same 4B, confirm the chosen one on fresh runs: how much does one better call help? | `tinyrl/branch/branch.py` | run; results after publication |
| Per-call credit | GRPO plus a loss on calls whose success rate was measured | `tinyrl/branch/train_call.py` | trainer ready, not evaluated |
| GRPO on LIBERO-90 | 72 training tasks, 18 development tasks never trained on, two seeds | `tinyrl/grpo/patch_loop90.py` | two seeds evaluated; results after publication |
| Grasp and place together | Does choosing the grasp and the place jointly find more than choosing the grasp alone, at the same number of trials? | `tinyrl/branch2/branch2.py` | run; no conclusion under the rule fixed beforehand |
| What a call does physically | Label recorded calls by replaying them, then test whether the frozen 4B tells good calls from bad ones on unseen tasks | `tinyrl/physics/labels.py`, `feats.py`, `probe.py` | run; did not meet the rule fixed beforehand |
| New training tasks | Make hundreds of new, physically checked tasks from the LIBERO-90 scenes, none sharing a goal, sentence or layout with the evaluation, and run GRPO on new ones every round | `tinyrl/variants/make.py`, `check.py` | run, one seed; did not help, stopped by the rule fixed beforehand |
| RoboTwin-50 evaluation | Do the models trained on LIBERO also do better on 50 two-arm tasks they never trained on? Same episodes for every model | `robotwin/rt.py`, `stage1c.sh` | run; results after publication |
| Delegation, stage 0 | At which decision points (placing, recovery, ending) do logged episodes fail, and what could the harness have seen? | `delegation/stage0/` | run; results after publication |
| Delegation, stage 1 | Save an episode in the middle, restore it, go on: does it continue like the original? | `delegation/stage1/` | run three times; the last two did not meet the rule fixed beforehand (10 of 12 states); [results (Korean)](delegation/RESULTS.md) |
| Delegation, stage 2 | From the same restored state, does it help if the harness decides instead of the planner, and does distillation change the answer? | `delegation/stage2/` | run on the development seeds; did not meet the rules fixed beforehand; part of the states still to come; [results (Korean)](delegation/RESULTS.md) |
| Delegation, stage 3: report swap | Does a wrong harness report, by itself, make the planner undo a finished task? Same restored state, only the text of the report differs | `delegation/stage3/` | run; [results (Korean)](delegation/RESULTS.md) |
| Delegation, stage 3: control | Does the distilled 4B follow a false report more often than the original 4B? | `delegation/stage3/README.md` | run; undecided under the rule fixed beforehand; [results (Korean)](delegation/RESULTS.md) |

The GRPO, layer reuse and self-exploration runs so far train on LIBERO-PRO tasks (other initial states than the evaluation). TinyAstral itself uses only LIBERO-90 for training, so these runs are not a like-for-like comparison with it. The next experiments train on LIBERO-90.

Evaluation rules for LIBERO-PRO: training uses initial states 10-39 only. Methods are compared on states 2 and 3. The official states 0 and 1 are kept for the final test. Trained models are compared with the original model served the same way (with an all-zero LoRA), because the serving path alone can change the score.

## Setup

```bash
scripts/setup.sh
```

Then add the weights (not included): `weights/4b` from [kehong/TinyAstral-weights](https://huggingface.co/kehong/TinyAstral-weights) and `weights/sam3.pt` from [facebook/sam3](https://huggingface.co/facebook/sam3). The planner weights we used have these SHA-256 sums: `39315bd6c60cc5eb6f00d10fe72c1d4ab46e6b0dd8b19537c8c23ae9060e1d63` (`model-00001-of-00003`), `9132529e66cac3079a828b70ff720888e735b62dcc8a839f7c42730ef896d42c` (`model-00003-of-00003`). Set `ENVS` to the folder with the Python environments (see `scripts/env.sh`).

## Run

```bash
scripts/servers.sh
scripts/collect.sh
python3 scripts/probe.py runs/probe.jsonl "runs/wm/*/*/episode.json"
python3 scripts/probe_score.py runs/probe.jsonl
scripts/alt.sh
python3 scripts/alt_score.py "runs/alt/*.jsonl"
```

To browse the episodes:

```bash
ln -s ../runs/wm viewer/runs && python3 viewer/build.py && python3 -m http.server 8766 --bind 127.0.0.1 --directory viewer
```

`MICROG=0|still|drift` selects gravity, `MICROG_TOOLS=1` the measured-physics tools.

## RoboLab

Needs one RTX GPU with RT cores. `$R` (default `~/robolab_ws`) holds `RoboLab` with its `.venv`, `tinyastral/repo`, `env-llm` (vLLM), `env-sam` with `sam3src` (SAM3), `extra` (transforms3d) and `weights`.

```bash
G=0 robolab/servers.sh
G=0 robolab/run.sh $PWD/runs/banana BananaInBowlTask
```

Add `--calls $PWD/robolab/banana_calls.json` to test the tools without the model. The planner sees one camera; scene, time limit and success check are RoboLab's own. Checked so far on `BananaInBowlTask` only (one episode).

## LIBERO-PRO training (`tinyrl/`)

The work folder needs `weights/4b`, `weights/sam3.pt`, `pp/vv` (vLLM environment), `pp/sam` (SAM3 environment), `trainenv` (PyTorch, transformers, peft), `libero/` (`venv`, `LIBERO`, `motormind`, `RoboDawn`, installed as in TinyAstral's `docs/benchmarks/libero_pro.md`), `guava/`, and `repo_fast`:

```bash
cp -r repo repo_fast
python3 tinyrl/grpo/patch_temp.py repo_fast/harness/single_arm/planner.py
python3 tinyrl/grpo/patch_rec.py repo_fast/harness/single_arm/planner.py
```

Every step resumes where it stopped. One GPU per `LANE`.

```bash
export LANE=0; . tinyrl/grpo/env_grpo.sh; bash tinyrl/grpo/up.sh
python3 -u tinyrl/grpo/loop.py signal pilot1n_sig --par 12
python3 -u tinyrl/grpo/loop.py train grpo --rounds 8 --lr 1e-4 --ranks 1 --par 12
python3 -u tinyrl/grpo/loop.py eval grpo --model r8 --states 2 3 --par 12
bash tinyrl/grpo/loopB.sh
cp -r repo_fast repo_l90 && python3 tinyrl/grpo/patch_l90.py repo_l90/harness/adapters/env_libero.py
bash tinyrl/grpo/l90.sh      # tries on LIBERO-90, one fixed scene per state
bash tinyrl/grpo/hint90.sh   # no hint / whole attempt / next call
bash tinyrl/grpo/climb.sh
```

`loopB.sh`, `climb.sh` and `focus.sh` read the recorded attempts from `runs/pilot1n_sig` (the output of the `signal` step). `climb.sh` runs after `loopB.sh`.

## RoboTwin and delegation (`robotwin/`, `delegation/`)

`TA_ROOT` is the work folder of the section above; RoboTwin goes to `$TA_ROOT/bench`. The scripts expect this repository's `robotwin/` as `$TA_ROOT/bench/tools`.

```bash
for p in code env curobo assets; do bash robotwin/setup.sh $p; done
LANE=0 bash robotwin/stage1c.sh 0-3 13                 # all models, episodes 0-3
python3 delegation/stage0/extract.py --root $TA_ROOT   # logs -> decision points
cp -r delegation/stage2/{harness,eval,tests} $TA_ROOT/bench/repo/   # new files only, nothing is overwritten
cd $TA_ROOT/bench/repo && python tests/test_fork.py    # no GPU needed
```

Stage 2 uses development seeds (50000-59999) and 35 tasks; the other 15 tasks and the official evaluation episodes stay unseen. States with an object in a gripper are skipped, because grip contacts cannot be saved. Both options always start from the restored state, never from the original run. The restore test of stage 1 stayed below its rule (9 of 12 states, 10 needed); the pilot was run with a rule changed after seeing that result.

Stage 3 (rules, control run and limits: [delegation/stage3/README.md](delegation/stage3/README.md)) needs the stage 2 files in `$TA_ROOT/bench/repo`.

## Licences

Weights, datasets and Guava code are not redistributed. See [NOTICE](NOTICE).
