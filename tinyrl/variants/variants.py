"""Task numbers 2000+i = entry i of VARIANTS/tasks.json, shown to the harness as one more LIBERO suite, "libero_var".  Copied beside env_libero.py by patch_var.py
LIBERO joins its own folder with problem_folder and the file name; an absolute problem_folder therefore leads straight to our files and nothing of LIBERO changes."""
import json, os

FIRST, LO, HI, NAME = 2000, 10, 39, "libero_var"


def tasks(): return json.load(open(os.environ["VARIANTS"] + "/tasks.json"))


def check(suite, seed):
    if suite == NAME and not LO <= int(seed) <= HI: raise ValueError(f"start state {seed} refused: the new tasks have {LO}-{HI} only")


def register():
    from libero.libero.benchmark import BENCHMARK_MAPPING, Benchmark, Task
    if NAME in BENCHMARK_MAPPING: return NAME
    import numpy as np
    d, K = os.path.abspath(os.environ["VARIANTS"]), tasks(); assert [k["number"] for k in K] == list(range(FIRST, FIRST + len(K))), "tasks.json is not in order"

    class LIBERO_VAR(Benchmark):
        def __init__(self, task_order_index=0):
            super().__init__(task_order_index); self.name = NAME; self.n_tasks = len(K)
            self.tasks = [Task(name=k["id"], language=k["language"], problem="Libero", problem_folder=d + "/bddl", bddl_file=k["id"] + ".bddl", init_states_file=k["layout"] + ".npy") for k in K]

        def get_task_init_states(self, i): return np.load(f"{d}/init/{self.tasks[i].init_states_file}")

    BENCHMARK_MAPPING[NAME] = LIBERO_VAR; return NAME


def order(seed):
    """training order: one task per scene in turn, so that every round covers all scenes; each task once before any comes back"""
    import random
    g, S = random.Random(f"order {seed}"), {}
    for k in tasks(): S.setdefault(k["scene"], []).append(k)
    for j, v in enumerate(S.values()):                         # two single goals, then a pair; the scenes start at different points of this, so every round has about a third pairs
        g.shuffle(v); one, two = ([k["number"] for k in v if k["goals"] == n] for n in (1, 2)); v[:] = [(two if (i + j) % 3 == 2 and two or not one else one).pop() for i in range(len(v))]
    O, L = [], list(S.values())
    while any(L): g.shuffle(L); O += [v.pop(0) for v in L if v]
    return O
