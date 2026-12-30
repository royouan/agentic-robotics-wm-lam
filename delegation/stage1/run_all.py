"""Runs restore_test.py over picks.json until WANT states per decision point were saved and finished; spares replace skipped ones. Resumable. env: URL, SAMS"""
import json, os, subprocess, sys, threading
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); WANT, PAR = int(os.environ.get("WANT", 4)), int(os.environ.get("PAR", 4)); SAMS = os.environ["SAMS"].split(","); picks = json.load(open(f"{HERE}/picks.json")); lock = threading.Lock(); used = [0]
has = lambda i, f: os.path.exists(f"{HERE}/out/{i}/{f}.json")
def job(mode, i):
    with lock: sam = SAMS[used[0] % len(SAMS)]; used[0] += 1
    os.makedirs(f"{HERE}/out/{i}", exist_ok=True)
    with open(f"{HERE}/out/{i}/{mode}.log", "w") as l:
        try: subprocess.run([sys.executable, f"{HERE}/restore_test.py", mode, i, "--url", os.environ["URL"]], cwd=f"{HERE}/../bench/repo", env={**os.environ, "TINYASTRAL_OUT": f"{HERE}/out/_harness", "PERC_SAM3": f"http://127.0.0.1:{sam}"}, stdout=l, stderr=l, timeout=7200)
        except subprocess.TimeoutExpired: json.dump({"error": "over 2 hours"}, open(f"{HERE}/out/{i}/error_{mode}.json", "w"))
def lane(q, good):
    while True:
        with lock:
            if len(good) + lane.busy[id(q)] >= WANT or not q: return
            i = q.pop(0); lane.busy[id(q)] += 1
        if not has(i, "controls"): job("run", i)
        if has(i, "controls") and not has(i, "fresh"): job("fresh", i)
        with lock:
            lane.busy[id(q)] -= 1
            if has(i, "controls"): good.append(i)
        print(i, "ok" if has(i, "controls") else "not used", flush=True)
lane.busy = {}
for dp in ("DP2", "DP3", "DP4"):                       # one point after the other, PAR states at a time
    q, good = [p["id"] for p in picks if p["id"].startswith(dp)], []; lane.busy[id(q)] = 0
    while q and len(good) < WANT:
        with ThreadPoolExecutor(PAR) as ex: [ex.submit(lane, q, good) for _ in range(PAR)]
    print(dp, len(good), "states", flush=True)
