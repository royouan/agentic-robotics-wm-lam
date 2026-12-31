"""Runs confirm.py over the development tasks. Resumable; two lanes may share OUT.
env: OUT, URLS="base4b=http://..,ta4b=http://..", SAMS=8294,8295, FORK_SEEDS, PAR, EPISODES="7 8 9 10 11", REPEAT=10 (one scene in REPEAT is played twice), TA_REPO
YIELD = pattern of other jobs on the card: no new episode starts while one is running.
A file OUT/STOP ends it after the running episodes."""
import json, os, random, subprocess, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE, E = Path(__file__).resolve().parent, os.environ
SAMS, URLS, lock, turn = E.get("SAMS", "").split(","), dict(u.split("=", 1) for u in E.get("URLS", "").split(",") if u), threading.Lock(), [0]


def jobs(seeds, episodes, planners, repeat):
    J = []
    for f in sorted(Path(seeds).glob("*__demo_randomized__seed0.json")):
        t, n = f.name.split("__")[0], len(json.loads(f.read_text())["seeds"])
        for e in episodes:
            r = random.Random(f"step0-{t}-{e}")
            order, plays = r.random(), 1 + (r.random() < 1 / repeat)
            if e < n: J += [(e, order, t, p, k) for p in planners for k in range(plays)]
    return [(t, e, p, k) for e, _, t, p, k in sorted(J, key=lambda j: (j[4], *j))]      # both planners get the same scenes; repeats come last


def wait_for_others():
    while E.get("YIELD") and not (Path(E["OUT"]) / "STOP").exists() and subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", E["YIELD"]], stdout=subprocess.DEVNULL).returncode == 0:
        time.sleep(20)


def one(j):
    wait_for_others()
    t, e, p, k = j; OUT = Path(E["OUT"]); c = OUT / "claims" / f"{t}-{e}-{p}-{k}"
    if (OUT / "STOP").exists(): return
    try: os.close(os.open(c, os.O_CREAT | os.O_EXCL))
    except FileExistsError: return
    with lock: sam = SAMS[turn[0] % len(SAMS)]; turn[0] += 1
    cmd = [sys.executable, str(HERE / "confirm.py"), "--task", t, "--episode", str(e), "--planner", f"{p}={URLS[p]}", "--rep", str(k), "--out", str(OUT)]; t0 = time.time()
    with open(OUT / "logs" / f"{t}-{e}-{p}-{k}.log", "w") as l:
        try: rc = subprocess.run(cmd, cwd=E["TA_REPO"], env={**E, "PERC_SAM3": f"http://127.0.0.1:{sam}"}, stdout=l, stderr=l, timeout=9000).returncode
        except subprocess.TimeoutExpired: rc = "timeout"
    c.write_text(str(rc)); print(time.strftime("%H:%M:%S"), t, e, p, k, "rc", rc, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    for d in ("claims", "logs"): (Path(E["OUT"]) / d).mkdir(parents=True, exist_ok=True)
    J = jobs(E["FORK_SEEDS"], [int(x) for x in E.get("EPISODES", "7 8 9 10 11").split()], sorted(URLS), int(E.get("REPEAT", 10)))
    print(len(J), "episodes planned", flush=True)
    with ThreadPoolExecutor(int(E.get("PAR", 6))) as ex: list(ex.map(one, J))
