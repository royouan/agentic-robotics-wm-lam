# agentic-robotics-wm-lam

Experiments on small tool-using robot agents: does the planner know what its next tool call will do, and would a different call have worked?
Built on the [TinyAstral](https://github.com/Garfield-kh/TinyAstral) harness and [Guava](https://github.com/hdacnw/guava-release) MuJoCo tasks.

| Path | Content |
|---|---|
| `microg/` | Microgravity mode for the Guava scenes, and tools that measure contact and motion instead of assuming gravity |
| `patches/` | Our changes to TinyAstral |
| `scripts/` | Servers, episode collection, outcome-prediction probe, alternative-action test |
| `viewer/` | Browse all episodes by failure type, step by step |
| `tests/sim_test.py` | Tool test without a GPU or a model |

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

## Licences

Weights, datasets and Guava code are not redistributed. See [NOTICE](NOTICE).
