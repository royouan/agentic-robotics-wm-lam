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
| `delegation/` | Adaptive harness: when should the harness decide, report or ask for a check? Plan: [below](#연구-목표와-앞으로-할-일). Results: [delegation/RESULTS.md](delegation/RESULTS.md) (Korean) |
| `viewer/` | Browse all episodes by failure type, step by step |
| `tests/sim_test.py` | Tool test without a GPU or a model |

## 연구 목표와 앞으로 할 일

> **하네스를 동적으로 깎는다.**
> 모델과 상황에 따라 하네스의 보고, 확인 요구, 종료 판정을 그때그때 바꾸면, 가장 좋은 고정 하네스 하나보다 로봇이 작업을 더 많이 성공하는가?
>
> *RQ: Does a harness that adapts its reports, checks and stopping rule to the model and the situation beat the best single fixed harness?*

하네스는 모델의 호출을 로봇 동작으로 실행하고, 결과를 측정해 글로 알려주는 프로그램입니다. 기준선은 모든 모델에 같은 하네스를 쓰는 [TinyAstral](https://github.com/Garfield-kh/TinyAstral)입니다. 모델의 가중치는 학습하지 않고 하네스만 바꿉니다.

### 지금까지 알아낸 것

| 결과 ([자세히](delegation/RESULTS.md)) | 다음 방향에 주는 의미 |
|---|---|
| 틀린 "빗나감" 보고 하나가 이미 끝난 일을 다시 하게 만든다 (다시 한 비율 1.2% → 50.0%) | **보고 방식**을 바꿀 이유가 있다 |
| 증류 전후 두 모델이 모두 크게 속는다. 둘의 차이는 미결정 | 모델마다 다른 하네스가 필요한지는 **아직 모른다** |
| 하네스가 대신 행동하는 규칙은 기준 미달 (+1.6점, 기준 +5점) | **"누가 행동하나"를 바꾸는 방향은 접는다** |

그래서 깎을 대상을 **하네스의 행동**에서 **보고, 확인 요구, 종료 판정**으로 옮깁니다.

| 깎을 부분 | 지금 (고정) | 바꾸려는 것 (동적) |
|---|---|---|
| 보고 | 측정값을 항상 단정해서 알림 | 측정이 불확실하면 "확인 필요"로 알림 |
| 확인 요구 | 모델이 알아서 확인 | 보고와 화면이 어긋날 수 있을 때만 다시 보게 함 |
| 종료 판정 | 누구에게나 같은 거절 규칙 | 측정의 확실성과 모델에 따라 거절하거나 통과시킴 |

### 할 일

앞 단계를 통과해야 다음 단계로 갑니다. 판정 기준의 세부 수치는 각 단계를 시작하기 전에 확정합니다.

- [ ] **1. 하네스는 자기 측정이 틀릴 때를 미리 알 수 있는가** (기존 로그로 확인, 새 에피소드 불필요)
  - 실제 에피소드에서 틀린 보고가 얼마나 자주 나오는지 셉니다. 지금까지의 실험은 틀린 보고를 일부러 넣은 것입니다.
  - 물체가 가려진 정도, 카메라 사이의 불일치 같은 신호로 틀린 보고를 가려낼 수 있는지, 규칙을 만들 때 쓰지 않은 작업에서 시험합니다.
  - **중단 조건:** 틀린 보고가 드물거나 미리 가려낼 수 없으면 이 방향을 접습니다.
- [ ] **2. 어떤 보고가 언제 도움이 되는가** (같은 상태에서 보고만 바꿔 비교)
  - 보고 방식: 단정 / 확인 필요 / 다시 보기 강제 / 그대로 통과
  - 상태: 이미 성공한 상태와 **정말 빗나간 상태를 함께** 모읍니다. 불필요한 재작업은 줄이고 필요한 재작업은 남겨야 합니다.
  - 모델: `base4b`(증류 전 4B), `ta4b`(증류한 4B), 27B. 앞의 둘로 증류 전후를, `base4b`와 27B로 크기의 차이를 봅니다.
  - **갈림길:** 모델마다 좋은 보고 방식이 다르면 모델과 상황에 모두 맞추고, 같으면 상황에만 맞춥니다.
- [ ] **3. 동적 하네스 만들기**
  - 측정의 확실성과 모델을 입력으로 받아 보고 방식을 고르는 가벼운 규칙을 만듭니다.
  - 개발용 작업에서만 만들고, 최종 평가 전에 고정합니다.
- [ ] **4. 최종 평가** (개발에 쓰지 않은 RoboTwin 작업 15개, LIBERO-PRO의 최종 평가용 장면)
  - 기본 하네스, 가장 좋은 고정 하네스, 동적 하네스를 같은 장면에서 비교합니다.
  - 모델별로 규칙이 다르면 서로 바꿔 끼워, 자기에게 맞춘 것이 가장 좋은지 확인합니다.
  - 틀린 보고를 섞었을 때 성공률이 덜 떨어지는지도 봅니다.

**먼저 보완할 것**

- [ ] 상태 복원 시험이 원래 기준(12개 중 10개)에 못 미친 원인을 찾아 고치고 다시 시험하기 (2단계 전)
- [ ] 틀린 보고가 최종 성공률까지 떨어뜨리는지 새 장면에서 재확인하기 (첫 실험에서는 하락, 대조 실험에서는 미결정)
- [ ] Stage 2에서 아직 합치지 못한 에피소드 350개의 결과 합치기

### 목표로 하는 결과

아직 나온 결과가 아니라, 가설이 맞다면 나와야 하는 그림입니다.

1. **현상:** 같은 보고라도 모델과 상황에 따라 득이 되기도 하고 해가 되기도 한다.
2. **해결:** 처음 보는 작업에서 동적 하네스가 가장 좋은 고정 하네스를 이긴다. 같은 장면끼리 비교한 차이의 95% 신뢰구간이 0보다 크고, 목표는 +5%p 이상이다.
3. **이유:** 틀린 보고가 섞여도 동적 하네스는 끝난 일을 다시 하지 않아 성공률이 덜 떨어진다.

**지금은 하지 않는 것:** 하네스 코드를 자동으로 고쳐 나가는 self-evolving 방식. 비용이 크고, 어떤 신호를 기준으로 고쳐야 하는지부터 알아야 합니다. 1–4단계가 성공한 뒤의 확장으로 남겨 둡니다.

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
