"""Runs fork_pilot.py episodes until every (source planner, decision point) has its states. Two lanes (GPUs) share OUT through claim files; resumable.
env: OUT, URLS="base4b=..,ta4b=..", SAMS, PAR, QUOTA, EPISODES, FORK_SEEDS"""
import collections, json, os, random, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(HERE + "/../bench/repo"); OUT = os.environ["OUT"]; Q = int(os.environ.get("QUOTA", 50)); PAR = int(os.environ.get("PAR", 6))
SAMS = os.environ["SAMS"].split(","); URLS = os.environ["URLS"].split(","); SRC = [u.split("=")[0] for u in URLS]; PTS = ("DP2_place", "DP3_grasp", "DP4_done"); lock = threading.Lock(); n = [0]
def quota():
    try: return json.load(open(f"{OUT}/quota.json"))
    except Exception: return {}
def full(s): q = quota(); return all(q.get(f"{s}|{p}", 0) >= Q for p in PTS)
def jobs():
    J = []
    for f in sorted(os.listdir(os.environ["FORK_SEEDS"])):
        if f.endswith("__demo_randomized__seed0.json"):
            t = f.split("__")[0]; J += [(t, e, s) for e in range(len(json.load(open(f"{os.environ['FORK_SEEDS']}/{f}"))["seeds"])) for s in SRC]
    return sorted(J, key=lambda j: (j[1], random.Random(f"{j[0]}-{j[1]}").random(), j[2]))      # both sources play the same scenes; all tasks before the next scene
def one(j):
    t, e, s = j; c = f"{OUT}/claims/{t}-{e}-{s}"
    if os.path.exists(f"{HERE}/STOP") or full(s): return
    try: os.close(os.open(c, os.O_CREAT | os.O_EXCL))
    except FileExistsError: return
    with lock: sam = SAMS[n[0] % len(SAMS)]; n[0] += 1
    t0 = time.time()
    with open(f"{OUT}/logs/{t}-{e}-{s}.log", "w") as l:
        try: rc = subprocess.run([sys.executable, "harness/bimanual/fork_pilot.py", "run", "--task", t, "--episode", str(e), "--source", s, *[x for u in URLS for x in ("--planner", u)], "--out", OUT, "--quota", str(Q)], cwd=REPO, env={**os.environ, "PERC_SAM3": f"http://127.0.0.1:{sam}"}, stdout=l, stderr=l, timeout=14400).returncode
        except subprocess.TimeoutExpired: rc = "timeout"
    open(c, "w").write(str(rc)); print(time.strftime("%H:%M:%S"), t, e, s, "rc", rc, f"{time.time() - t0:.0f}s", quota(), flush=True)
for d in ("claims", "logs"): os.makedirs(f"{OUT}/{d}", exist_ok=True)
J = jobs(); print(len(J), "source episodes available", flush=True)
with ThreadPoolExecutor(PAR) as ex: list(ex.map(one, J))
