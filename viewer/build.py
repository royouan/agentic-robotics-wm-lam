"""Collect finished episodes into data.json for index.html.   usage: build.py [ALT_GLOB]   (reads runs/<condition>/<episode>/)"""
import glob, json, os, sys, collections
os.chdir(os.path.dirname(os.path.abspath(__file__)))
alt = collections.defaultdict(dict)
for f in glob.glob(sys.argv[1] if len(sys.argv) > 1 else "../runs/alt/*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        if not r.get("error"): alt[(r["cond"], r["task"], r["seed"], r["k"])][r["option"]] = {"ok": r["success"], "log": r["log"]}
def state(res):
    if res.get("ok") is False or res.get("all_pass") is False or res.get("code") not in (None, "OK"): return "bad"
    return "good" if res.get("ok") or res.get("all_pass") else "info"
E = []
for f in sorted(glob.glob("runs/*/*/episode.json")):
    e = json.load(open(f)); d = os.path.dirname(f); cond = f.split("/")[1]; steps = []
    for s in e["steps"]:
        r, c = s.get("result") or {}, s.get("call") or {}
        steps.append({"k": s["k"], "img": s.get("image"), "tool": c.get("name"), "args": c.get("arguments"), "res": r, "st": state(r) if c else "bad",
                      "say": (s.get("raw") or s.get("error") or "").split("</think>")[0].replace("<think>", "").strip(), "alt": alt.get((cond, e["task"], e["seed"], s["k"]))})
    x = next((s for s in steps if s["st"] == "bad" and s["tool"] not in ("verify", "done")), None)
    end = "ok" if e["success"] else "false_done" if e["end_reason"] in ("model_done", "done_after_rejections") else e["end_reason"]
    E.append({"id": f"{cond}/{os.path.basename(d)}", "dir": d, "cond": cond, "task": e["task"], "seed": e["seed"], "ins": e["instruction"], "success": e["success"], "end": end,
              "sec": e["seconds"], "first": f"{x['tool']}:{x['res'].get('code') or 'FAIL'}" if x else None, "checks": (e.get("scorer_final") or {}).get("checks"), "steps": steps})
json.dump(E, open("data.json", "w"), ensure_ascii=False, separators=(",", ":"))
print(len(E), "episodes,", sum(not e["success"] for e in E), "failed,", os.path.getsize("data.json") // 1024, "KB")
