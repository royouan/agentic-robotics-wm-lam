"""Runs report_swap.py episodes until every source planner has QUOTA states of each kind in STOP_ON. Resumable; two lanes may share OUT.
env: OUT, URLS="ta4b=http://..", SAMS=8274,8275, FORK_SEEDS, PAR, QUOTA, REPORTS, KINDS, STOP_ON, REPS, CROSS=1, TA_REPO.   A file OUT/STOP ends it after the running episodes."""
import json, os, random, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE, OUT, E = Path(__file__).resolve().parent, Path(os.environ["OUT"]), os.environ
REPO = E.get("TA_REPO", str(Path(E.get("TA_ROOT", ".")) / "bench/repo"))
Q, PAR = int(E.get("QUOTA", 40)), int(E.get("PAR", 6))
SAMS, URLS = E["SAMS"].split(","), E["URLS"].split(",")
KINDS, REPORTS = E.get("KINDS", "solved missed").split(), E.get("REPORTS", "ok off unseen").split()
STOP_ON = E.get("STOP_ON", "solved").split()                               # the other kind is collected along the way
SRC, lock, turn = [u.split("=")[0] for u in URLS], threading.Lock(), [0]


def quota():
    try: return json.loads((OUT / "quota.json").read_text())
    except (OSError, ValueError): return {}


def jobs():
    J = []
    for f in sorted(Path(E["FORK_SEEDS"]).glob("*__demo_randomized__seed0.json")):
        t = f.name.split("__")[0]
        J += [(t, e, s) for e in range(len(json.loads(f.read_text())["seeds"])) for s in SRC]
    return sorted(J, key=lambda j: (j[1], random.Random(f"{j[0]}-{j[1]}").random(), j[2]))      # all tasks before the next scene of any task


def one(j):
    t, e, s = j
    q = quota()
    if (OUT / "STOP").exists() or all(q.get(f"{s}|{k}", 0) >= Q for k in STOP_ON): return
    c = OUT / "claims" / f"{t}-{e}-{s}"
    try: os.close(os.open(c, os.O_CREAT | os.O_EXCL))
    except FileExistsError: return
    with lock: sam = SAMS[turn[0] % len(SAMS)]; turn[0] += 1
    cmd = [sys.executable, str(HERE / "report_swap.py"), "run", "--task", t, "--episode", str(e), "--source", s, *[x for u in URLS for x in ("--planner", u)],
           "--out", str(OUT), "--quota", str(Q), "--reps", E.get("REPS", "1"), "--reports", *REPORTS, "--kinds", *KINDS] + (["--cross"] if E.get("CROSS") == "1" else [])
    t0 = time.time()
    with open(OUT / "logs" / f"{t}-{e}-{s}.log", "w") as l:
        try: rc = subprocess.run(cmd, cwd=REPO, env={**E, "PERC_SAM3": f"http://127.0.0.1:{sam}"}, stdout=l, stderr=l, timeout=14400).returncode
        except subprocess.TimeoutExpired: rc = "timeout"
    c.write_text(str(rc))
    print(time.strftime("%H:%M:%S"), t, e, s, "rc", rc, f"{time.time() - t0:.0f}s", quota(), flush=True)


if __name__ == "__main__":
    for d in ("claims", "logs"): (OUT / d).mkdir(parents=True, exist_ok=True)
    J = jobs()
    print(len(J), "source episodes available", flush=True)
    with ThreadPoolExecutor(PAR) as ex: list(ex.map(one, J))
