"""Chooses logged ta4b states for the restore test -> picks.json. DP2/DP3: right after the call of the event; DP4: right before the logged `done`. Non-holding only, the episode must go on afterwards,
mixed: events with and without a logged problem. Several spares per point, because a replay can drift from the log."""
import os
import json, random, sys
import pandas as pd
ROOT = (os.environ.get("TA_ROOT", os.path.expanduser("~/y/microg"))); N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
e = pd.read_csv(f"{ROOT}/stage0/out/events.csv"); e = e[(e.model == "ta4b") & (e.bench == "robotwin") & (e.snapshot_eligible == 1)]
split = pd.read_csv(f"{ROOT}/stage0/out/dp4_split.csv"); gave = set(split[(split.model == "ta4b") & (split.kind == "GAVE_UP")].episode_id)
rnd, out = random.Random(0), []
for dp in ("DP2_release", "DP3_recovery", "DP4_termination"):
    pool = {0: [], 1: []}
    for r in e[(e.dp_type == dp) & (e.is_first == 1)].itertuples():
        if r.episode_id in gave: continue
        ep = json.load(open(r.path)); rows = [json.loads(l) for l in open(r.path.replace("episode.json", "model_requests.jsonl"))]
        n = r.step if dp.startswith("DP4") else r.step + 1               # number of replies replayed before the save
        if n >= len(ep["steps"]) or not 1 <= n <= 22: continue
        texts = [m["content"] for m in rows[-1]["body"]["messages"] if m["role"] == "assistant"]
        if len(texts) < n: continue
        ev = e[(e.episode_id == r.episode_id) & (e.dp_type == dp)]
        pool[int(ev.symptom.max())].append(dict(dp=dp, task=r.task, episode=int(ep["episode_index"]), n=int(n), texts=texts[:n], logged_success=bool(ep["success"]), logged_problem=bool(ev.symptom.max()),
                                                logged_results=[s["result"] for s in ep["steps"][:n]], logged_next=ep["steps"][n].get("call"), id=f"{dp[:3]}_{r.task}_{ep['episode_index']}"))
    for p in pool.values(): rnd.shuffle(p)
    mix = [x for pair in zip(pool[1], pool[0]) for x in pair]; mix += [x for p in pool.values() for x in p if x not in mix]
    used, sel = {o["task"] for o in out}, []
    for x in mix:
        if x["task"] not in used: used.add(x["task"]); sel.append(x)
    out += sel[:N]; print(dp, "available", {k: len(v) for k, v in pool.items()}, "taken", len(sel[:N]), [(x["task"], x["n"], x["logged_problem"]) for x in sel[:N]][:5])
json.dump(out, open(f"{ROOT}/stage2/picks.json", "w"))
