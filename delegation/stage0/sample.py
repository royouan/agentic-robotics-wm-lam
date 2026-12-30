"""For a person to check the detectors: per DP 3 successful + 3 failed episodes with a symptom, and 1 + 1 without.   sample.py [--model ta4b] [--bench robotwin]  -> OUT/samples_<bench>_<model>.md"""
import argparse, csv, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import normalize
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.expanduser("~/y/microg/stage0/out")); ap.add_argument("--model", default="ta4b"); ap.add_argument("--bench", default="robotwin"); ap.add_argument("--n", type=int, default=3); a = ap.parse_args()
V = [v for v in csv.DictReader(open(a.out + "/events.csv")) if v["model"] == a.model and v["bench"] == a.bench]; o = [f"# Detector check: {a.bench} {a.model}\n\n`>>` marks the decision point. sim = simulator success after the call (the model never sees it).\n"]
for d in sorted({v["dp_type"] for v in V}):
    o.append(f"\n## {d}\n")
    for bad, n in ((1, a.n), (0, 1)):
        for ok in (1, 0):
            P = [v for v in V if v["dp_type"] == d and int(v["symptom"]) == bad and int(v["strict_success"]) == ok]; random.Random(0).shuffle(P); seen = set(); pick = []
            for v in P:
                if v["episode_id"] not in seen and len(pick) < n: seen.add(v["episode_id"]); pick.append(v)
            o.append(f"\n### symptom={bad}, episode {'succeeded' if ok else 'failed'}: {len(P)} events, {len(pick)} shown\n")
            for v in pick:
                e = normalize.episode(v["path"], v["bench"], v["model"], v["task"], v["episode_id"]); i = int(v["step"]); o.append(f"\n**{v['episode_id']}** step {i}, `{v['detail']}`, ended {e['end']}  \n{e['instruction']}  \n{v['path']}\n```")
                for s in e["steps"][max(0, i - 2): i + 4]:
                    o.append(f"{'>>' if s['i'] == i else '  '} {s['i']:2d} {json.dumps(s['call'], ensure_ascii=False)[:230]}\n        -> {' | '.join(p['code'] + ' ' + str(p['res'].get('why', ''))[:130] for p in s['parts'])}  sim={int(s['ok_after'])} held={s['hold'] or '-'}")
                o.append("```")
f = f"{a.out}/samples_{a.bench}_{a.model}.md"; open(f, "w").write("\n".join(o) + "\n"); print(f)
