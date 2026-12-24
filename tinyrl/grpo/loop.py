"""Vanilla GRPO on LIBERO-PRO.   loop.py train RUN --rounds 8 [--first SIGNAL_DIR] | loop.py eval RUN --model r8|base --states 2 3
Training pairs: 150 tasks x initial states 10-39 only. Greedy evaluation uses the unchanged official settings."""
import argparse, collections, glob, json, os, queue, random, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
T = os.environ.get("TA_ROOT", os.getcwd()); NG = int(os.environ.get("TA_GPUS", 4)); P0 = int(os.environ.get("TA_PORT0", 8500)); CODE = os.environ.get("TA_CODE", T + "/tinyrl/grpo"); DONE = ("model_done", "done_after_rejections")
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("run"); ap.add_argument("--rounds", type=int, default=8); ap.add_argument("--first")
ap.add_argument("--groups", type=int, default=16); ap.add_argument("--G", type=int, default=8); ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--steps", type=int, default=2)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--model", default="base"); ap.add_argument("--states", type=int, nargs="+", default=[2, 3]); ap.add_argument("--par", type=int, default=32); ap.add_argument("--ranks", type=int, default=4); ap.add_argument("--tag", default=""); ap.add_argument("--greedy", type=int, default=1); ap.add_argument("--tasks"); ap.add_argument("--pairs"); ap.add_argument("--tstep", type=int, default=1)   # eval: every TSTEP-th task

a = ap.parse_args(); TASKS = json.load(open(a.tasks)) if a.tasks else None      # --tasks: train and evaluate on these tasks only, all of them every round
RUN = f"{T}/runs/{a.run}"; os.makedirs(RUN + "/logs", exist_ok=True)
say = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)
def post(port, path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"}); return urllib.request.urlopen(r, timeout=120).read().decode()
def served(port): return [m["id"] for m in json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=20))["data"]]
def serve(ad):                                                # put adapter AD of this run on the four servers, drop this run's older ones (another run may share the servers)
    if ad == "base": return "qwen"
    name = f"{a.run}.{ad}"
    for g in range(NG):
        have = served(P0 + g)
        if name not in have: post(P0 + g, "/v1/load_lora_adapter", {"lora_name": name, "lora_path": f"{RUN}/adapters/{ad}"})
        for o in have:
            if o != name and o.startswith(a.run + "."): post(P0 + g, "/v1/unload_lora_adapter", {"lora_name": o})
        assert name in served(P0 + g)
    return name
def episodes(jobs, model, temp):                              # jobs: (out dir, task, state); 8 at a time per GPU; one retry if no result
    slots = queue.Queue(); [slots.put(i % NG) for i in range(a.par)]
    def one(j):
        d, t, s = j; f = f"{d}/t{t}_s{s}/result.json"; g = slots.get()
        try:
            for k in range(2):
                if os.path.exists(f): return
                if k: subprocess.run(["rm", "-f", f"{d}/t{t}_s{s}/rec.jsonl"])      # partial recording of the failed attempt
                env = {**os.environ, "MODEL": model}; env.pop("ROLL_T", None)
                if temp: env["ROLL_T"] = str(temp)
                with open(f"{RUN}/logs/ep.txt", "a") as l: subprocess.run(["bash", f"{CODE}/one.sh", d, str(t), str(s), str(g)], env=env, stdout=l, stderr=l)
        finally: slots.put(g)
    with ThreadPoolExecutor(a.par) as ex: list(ex.map(one, jobs))
def res(d): return json.load(open(d + "/result.json")) if os.path.exists(d + "/result.json") else None
ok = lambda r: bool(r and r["success"] and r["end_reason"] in DONE)
def summary(rs):
    r = [x for x in rs if x]; return dict(n=len(rs), missing=len(rs) - len(r), success=round(100 * sum(map(ok, r)) / max(1, len(r)), 1), timeouts=sum(x["end_reason"] == "budget" for x in r), calls=round(sum(x["calls"] for x in r) / max(1, len(r)), 1), sec=round(sum(x["seconds"] for x in r) / max(1, len(r)), 1))
if a.mode == "eval":
    m = serve(a.model); D = f"{RUN}/eval_{a.model}{a.tag}"; J = [(D, t, s) for s in a.states for t in (TASKS or range(0, 150, a.tstep))]; J = [(D, t, s) for t, s in json.load(open(a.pairs))] if a.pairs else J; random.Random(0).shuffle(J); say("eval", a.model, "states", a.states); episodes(J, m, None)
    say("EVALDONE", a.model + a.tag, summary([res(f"{d}/t{t}_s{s}") for d, t, s in J])); sys.exit()
if a.mode == "signal":                                        # 60 training pairs x (8 at temperature 1 + 1 greedy), original model, no training
    from pairs import P
    if a.pairs: P = json.load(open(a.pairs))
    if not a.greedy: m = serve(a.model); episodes([(f"{RUN}/r{i}{a.tag}", t, s) for t, s in P for i in range(a.G)], m, 1.0); say("SIGNALDONE"); sys.exit()
    serve("base"); q = [(f"{RUN}/r{i}", t, s, 1.0) for t, s in P for i in range(a.G)] + [(f"{RUN}/greedy", t, s, None) for t, s in P]
    with ThreadPoolExecutor(2) as ex:                         # greedy ones share the servers: 7/8 + 1/8 of the slots
        n = a.par; f = [ex.submit(lambda: (setattr(a, "par", n - n // 8), episodes([x[:3] for x in q if x[3]], "qwen", 1.0)))]; time.sleep(1); a.par = n // 8; f.append(ex.submit(episodes, [x[:3] for x in q if not x[3]], "qwen", None)); [x.result() for x in f]
    say("SIGNALDONE"); sys.exit()
SF = RUN + "/state.json"; st = json.load(open(SF)) if os.path.exists(SF) else dict(round=0, order=[], skip=[], just_skipped=[], used=[])
def pick(r):
    g = random.Random(1000 * a.seed + r); out = []
    if TASKS:                                                 # fixed task set: every task each round, always at a state not used before
        for t in TASKS: s = g.choice([x for x in range(10, 40) if [t, x] not in st["used"]]); st["used"].append([t, s]); out.append((t, s))
        return out
    while len(out) < a.groups:
        if not st["order"]: st["order"] = g.sample(range(150), 150)
        t = st["order"].pop(0)
        if t in st["skip"]: st["skip"].remove(t); st["just_skipped"].append(t); continue      # solved 8/8 last time: skipped once, then visited again
        s = g.choice([x for x in range(10, 40) if [t, x] not in st["used"]]); st["used"].append([t, s]); out.append((t, s))
    return out
SEC = {}                                                      # mean episode seconds per task in the original model's official run; only orders the queue
for t in range(150):
    v = [res(f"{T}/runs/{os.environ.get('TA_BASE300', 'base300')}/t{t}_s{s}") for s in (0, 1)]; v = [x["seconds"] for x in v if x]; SEC[t] = sum(v) / max(1, len(v))
while os.path.exists(f"{T}/logs/HOLD"): time.sleep(2)
while st["round"] < a.rounds:
    r = st["round"] + 1; cur = f"r{r-1}" if r > 1 else "base"; t0 = time.time()
    if r == 1 and a.first:                                   # the signal run: same policy, same sampling, recorded -> on-policy data of round 1
        from pairs import P; pairs = P; D = a.first; dirs = [[f"{D}/r{i}/t{t}_s{s}" for i in range(a.G)] for t, s in pairs]; st["used"] += [list(p) for p in pairs]
    else:
        pf = f"{RUN}/pairs_{r}.json"
        if os.path.exists(pf): pairs, st = json.load(open(pf))
        else: pairs = pick(r); json.dump([pairs, st], open(pf, "w"))
        m = serve(cur); D = f"{RUN}/roll/{r}"; episodes([(f"{D}/e{i}", t, s) for t, s in sorted(pairs, key=lambda p: -SEC.get(p[0], 0)) for i in range(a.G)], m, 1.0); dirs = [[f"{D}/e{i}/t{t}_s{s}" for i in range(a.G)] for t, s in pairs]
    # (episodes are queued slowest task first, which only shortens the tail)
    assert len(dirs) == len(pairs) and all(len(set(g)) == a.G for g in dirs) and all(d.startswith(D + "/") and d.endswith(f"/t{t}_s{s}") for (t, s), g in zip(pairs, dirs) for d in g), "groups do not match this round's episodes"
    R = [[res(d) for d in g] for g in dirs]; k = [sum(map(ok, g)) for g in R]; t1 = time.time()
    st["skip"] += [t for (t, s), n in zip(pairs, k) if n == a.G and t not in st["just_skipped"]]; st["just_skipped"] = [t for t in st["just_skipped"] if t not in [p[0] for p in pairs]]
    say(f"round {r} rollouts", summary([x for g in R for x in g]), "mixed", sum(0 < n < a.G for n in k), "of", len(k), f"{(t1-t0)/60:.1f} min")
    json.dump(dirs, open(f"{RUN}/groups_{r}.json", "w")); out = f"{RUN}/adapters/r{r}"
    cmd = [f"{T}/trainenv/bin/python", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(a.ranks), f"{CODE}/train.py", "--groups", f"{RUN}/groups_{r}.json", "--out", out, "--base", T + "/weights/4b", "--lr", str(a.lr), "--steps", str(a.steps), "--seed", str(a.seed)] + (["--adapter", f"{RUN}/adapters/{cur}"] if r > 1 else [])
    with open(f"{RUN}/logs/train_{r}.txt", "w") as l: p = subprocess.run(cmd, stdout=l, stderr=l, env={**os.environ, "OMP_NUM_THREADS": "4", "TRITON_CACHE_DIR": T + "/tmp/triton", "TMPDIR": T + "/tmp", "HF_HUB_OFFLINE": "1"})
    if p.returncode or not os.path.exists(out + "/info.json"): say("TRAINFAIL round", r); sys.exit(1)
    i = json.load(open(out + "/info.json")); say(f"round {r} update", dict(kl=round(i["post"]["kl"], 5), up=round(i["post"]["dlogp_success"], 4), down=round(i["post"]["dlogp_fail"], 4), mismatch=round(i["mismatch"]["mean_abs"], 4), grad=[round(x["grad_norm"], 2) for x in i["steps"]]), f"{(time.time()-t1)/60:.1f} min")
    if i["mismatch"]["mean_abs"] > 0.1: say("STOP: trainer and server disagree"); sys.exit(1)
    st["round"] = r; json.dump(st, open(SF, "w"))
say("TRAINDONE", a.rounds, "rounds")
