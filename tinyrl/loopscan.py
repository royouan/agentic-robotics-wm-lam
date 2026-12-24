"""Offline check of one served model on recorded decisions of the stock 4B (runs/wm).
usage: loopscan.py OUT.jsonl URL [lat]
next : regenerates each decision (thinking on, as in the harness): parsable call? same tool / same arguments as recorded? tokens, seconds
prob : forced yes/no on whether the recorded call will succeed (label = real tool result), as in probe.py"""
import glob, json, os, re, sys, time
from concurrent.futures import ThreadPoolExecutor
ARGS = sys.argv[1:]
URL = ARGS[1]
sys.argv = ["probe.py", "/dev/null", "/nonexistent", URL]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe.py")).read().split("\njobs = []")[0]; exec(src)
OUT, URL = ARGS[:2]; LAT = len(ARGS) > 2      # third argument: latency only, one request at a time
def call(t):
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", t, re.S)
    try: c = json.loads(m[1]); return c["name"], c.get("arguments") or {}
    except Exception: return None
def sig(c):
    return None if not c else (c[0], json.dumps({k: v for k, v in sorted(c[1].items()) if not isinstance(v, (int, float)) and k != "xy"}, sort_keys=True))
def schema(system):
    """tool -> (allowed, required) argument names, from the '- name(a: t, b: t = x)' lines of the system prompt"""
    o = {}
    for n, a in re.findall(r"^- (\w+)\(([^)]*)\)", system, re.M):
        ps = re.findall(r"(\w+)\s*:\s*[^,=]+(=)?", a); o[n] = ({p for p, _ in ps}, {p for p, d in ps if not d})
    return o
def legal(c, sc):
    return bool(c) and c[0] in sc and set(c[1]) <= sc[c[0]][0] | {"xy"} and sc[c[0]][1] <= set(c[1])
def run(j):
    f, k = j; e = json.load(open(f)); s = e["steps"][k]; r = s.get("result") or {}; rc = s["call"]
    m = [{"role": "system", "content": e["system"]}] + build(os.path.dirname(f), e["steps"], k)
    t0 = time.time(); a = post({"model": "qwen", "messages": m[:-1], "temperature": 0, "max_tokens": 2048, "chat_template_kwargs": {"enable_thinking": True}})
    dt = time.time() - t0; x = a["choices"][0]["message"]; txt = (x.get("reasoning") or x.get("reasoning_content") or "") + "</think>" + (x.get("content") or ""); c = call(txt)
    o = dict(ep=f.split("/")[-2], cond=f.split("/")[-3], task=e["task"], seed=e["seed"], k=k, tool=rc["name"], ok=r.get("ok"), code=r.get("code"), valid=bool(c), legal=legal(c, schema(e['system'])), same_sig=bool(c) and sig(c) == sig((rc['name'], rc['arguments'])),
             same_tool=bool(c) and c[0] == rc["name"], same_call=bool(c) and c[0] == rc["name"] and c[1] == rc["arguments"], new=c, tokens=a["usage"]["completion_tokens"], sec=round(dt, 2))
    if rc["name"] in ACT and "ok" in r and r.get("code") not in ("BAD_ARG", "UNKNOWN_TOOL"):
        o["p"] = ask(m, Q["succeed"])[0]; o["pf"] = ask(m, Q["fail"])[0]
    return o
jobs = [(f, k) for f in sorted(glob.glob("runs/wm/*/*/episode.json")) for k, s in enumerate(json.load(open(f))["steps"]) if s.get("raw") and (s.get("call") or {}).get("name")]
if LAT: jobs = jobs[::len(jobs) // 24][:24]
with ThreadPoolExecutor(1 if LAT else 12) as ex, open(OUT, "w") as o:
    for r in ex.map(run, jobs): o.write(json.dumps(r) + "\n"); o.flush()
print(len(jobs), OUT)
