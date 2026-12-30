"""RoboTwin-50 for many models on one GPU: the paper's unmodified harness, the same episodes for every model, jobs of all models mixed so that the serving speed is the same for all. resumable
rt.py run --models NAME=PORT:SERVED ... --episodes 0-1 --par 10 [--tasks a,b | even | odd]      rt.py table [--ref ta4b]"""
import argparse, collections, glob, json, os, random, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
BW = os.environ["BW"]; REPO = BW + "/repo"; OUT = BW + "/rt_runs"; SAM = [int(x) for x in os.environ.get("SAMS", "8141,8157").split(",")]
TASKS = sorted(os.path.basename(f).split("__")[0] for f in glob.glob(REPO + "/harness/data/robotwin_seedcache/*.json"))
def rng(s): return [k for p in s.split(",") for a, _, b in [p.partition("-")] for k in range(int(a), int(b or a) + 1)]
def res(m, t, k):
    try: return json.load(open(f"{OUT}/{m}/{t}/shard_{k}/results.json"))["episodes"][0]
    except Exception: return None
CONN = ("Connection refused", "URLError", "Connection reset", "RemoteDisconnected", "HTTP Error 5", "BadStatusLine", "timed out")
bad = lambda r: r is None or r["finished_reason"] == "invalid_model_output" and any(c in str(r.get("error") or "") for c in CONN)
def run(a):
    M = dict(x.split("=") for x in a.models); J = [(m, t, k) for m in M for t in (TASKS[a.tasks == "odd"::2] if a.tasks in ("even", "odd") else a.tasks.split(",") if a.tasks else TASKS) for k in rng(a.episodes)]; J.sort(key=lambda j: (j[2], random.Random(f"{j[1]}{j[2]}").random(), j[0]))
    J = [j for j in J if bad(res(*j))]; print(len(J), "episodes to run", time.strftime("%H:%M"), flush=True); n = [0]
    def one(j):
        m, t, k = j; port, name = M[m].split(":"); L = f"{OUT}/{m}/_logs"; os.makedirs(L, exist_ok=True); i = n[0]; n[0] += 1; t0 = time.time()
        env = {**os.environ, "TINYASTRAL_OUT": OUT, "PERC_SAM3": f"http://127.0.0.1:{SAM[i % len(SAM)]}"}
        for e in ("HARNESS_MEMORY", "HARNESS_NO_OBJECT_LIST"): env.pop(e, None)
        for _ in range(2):
            with open(f"{L}/{t}_{k}.log", "w") as l:
                try: rc = subprocess.run([sys.executable, "harness/run.py", "robotwin", "--task", t, "--episode", str(k), "--lane", m, "--url", f"http://127.0.0.1:{port}/v1", "--model", name, "--thinking", "1"], cwd=REPO, env=env, stdout=l, stderr=l, timeout=2400).returncode
                except subprocess.TimeoutExpired: rc = "timeout"
            r = res(m, t, k)
            if not bad(r): break
        print(time.strftime("%H:%M:%S"), m, t, k, "rc", rc, "whole %.0fs" % (time.time() - t0), {x: r[x] for x in ("success", "finished_reason", "seconds", "model_calls")} if r else "NO RESULT", flush=True)
    with ThreadPoolExecutor(a.par) as ex: list(ex.map(one, J))
def table(a):
    ms = [m for m in sorted(os.listdir(OUT)) if m != "smoke" and not m.startswith("_")]; R = {m: {(t, k): r for t in TASKS for k in range(10) for r in [res(m, t, k)] if not bad(r)} for m in ms}; B = R[a.ref]
    for m in ms:
        r = R[m]; K = [x for x in r if x in B]; T = sorted({t for t, _ in K}); v = list(r.values())
        if not v: continue
        f = lambda tt: (lambda d: 100 * sum(d) / len(d))([r[x]["success"] - B[x]["success"] for t in tt for x in K if x[0] == t]); g = random.Random(0); q = sorted(f(g.choices(T, k=len(T))) for _ in range(2000)) if K else [0] * 2000
        print(f"{m:10s} n {len(v):3d} success {100 * sum(x['success'] for x in v) / len(v):5.1f} | same {len(K)} episodes: {f(T) if K else 0:+5.1f} [{q[50]:+.1f}, {q[1949]:+.1f}] vs {a.ref} | calls {sum(x['model_calls'] for x in v) / len(v):.1f} sec {sum(x['seconds'] for x in v) / len(v):.0f} | {dict(collections.Counter(x['finished_reason'] for x in v))}")
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--models", nargs="+", default=[]); ap.add_argument("--episodes", default="0-1"); ap.add_argument("--tasks", default=""); ap.add_argument("--par", type=int, default=10); ap.add_argument("--ref", default="ta4b"); a = ap.parse_args(); dict(run=run, table=table)[a.mode](a)
