"""Zero-shot outcome prediction: before a recorded call runs, does the planner know whether the tool will report ok?
usage: probe.py OUT.jsonl RUNS_GLOB [URL] [LIMIT]   (label = result.ok of the real execution)"""
import base64, glob, json, math, os, re, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
OUT, PAT = sys.argv[1], sys.argv[2]
URL = sys.argv[3] if len(sys.argv) > 3 else "http://127.0.0.1:8502/v1"
LIM = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
ACT = {"grasp", "place", "push", "lift", "carry", "release"}
Q = {"succeed": ("Do not call a tool now. The call above has not been executed yet. Predict its outcome from the image and the "
                 "measurements: will the tool report success (code OK)? Answer with one word, yes or no."),
     "fail": ("Do not call a tool now. The call above has not been executed yet. Predict its outcome from the image and the "
              "measurements: will the tool report a failure (any code other than OK)? Answer with one word, yes or no.")}

def post(body):
    r = urllib.request.Request(URL + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))

def build(d, steps, k):
    msgs = []
    for i in range(k + 1):
        s = steps[i]; c = []
        if i > k - 3:                                       # same history rule as the harness: images of the last 3 turns
            p = os.path.join(d, "img", os.path.basename(s["image"]))
            c.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(open(p, "rb").read()).decode()}})
        msgs.append({"role": "user", "content": c + [{"type": "text", "text": s["obs_text"]}]})
        msgs.append({"role": "assistant", "content": s["raw"].split("</think>")[-1].lstrip("\n")})
    return msgs

def ask(msgs, q):
    """forced answer: the reply is started with 'Answer:' so the next token is the yes/no itself"""
    r = post({"model": "qwen", "messages": msgs + [{"role": "user", "content": q}, {"role": "assistant", "content": "Answer:"}],
              "add_generation_prompt": False, "continue_final_message": True, "temperature": 0, "max_tokens": 1,
              "logprobs": True, "top_logprobs": 20, "chat_template_kwargs": {"enable_thinking": False}})
    top = r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]; p = {"yes": 0.0, "no": 0.0}
    for t in top:
        w = t["token"].strip().lower()
        if w in p: p[w] += math.exp(t["logprob"])
    m = p["yes"] + p["no"]
    return (p["yes"] / m if m else None), m

def think(msgs):
    """free answer: reason first, then a last line 'Answer: yes' or 'Answer: no'"""
    q = Q["succeed"].replace("Answer with one word, yes or no.", "Think briefly about what could go wrong, then end with one line: Answer: yes or Answer: no.")
    r = post({"model": "qwen", "messages": msgs + [{"role": "user", "content": q}], "temperature": 0, "max_tokens": 400,
              "chat_template_kwargs": {"enable_thinking": False}})
    t = r["choices"][0]["message"]["content"] or ""
    m = re.findall(r"answer:\W*(yes|no)", t.lower())
    return (m[-1] == "yes" if m else None), t[-400:]

def one(job):
    f, k, meta = job
    e = json.load(open(f)); msgs = [{"role": "system", "content": e["system"]}] + build(os.path.dirname(f), e["steps"], k)
    ps, ms = ask(msgs, Q["succeed"]); pf, mf = ask(msgs, Q["fail"]); th, tt = think(msgs)
    return dict(meta, p_success=ps, p_fail=pf, mass=[round(ms, 3), round(mf, 3)], think_yes=th, think_text=tt)

jobs = []
for f in sorted(glob.glob(PAT)):
    e = json.load(open(f)); cond = f.split("/")[-3]
    for k, s in enumerate(e["steps"]):
        c, r = s.get("call") or {}, s.get("result") or {}
        if s.get("raw") and c.get("name") in ACT and "ok" in r and r.get("code") not in ("BAD_ARG", "UNKNOWN_TOOL"):
            jobs.append((f, k, dict(ep=f.split("/")[-2], cond=cond, task=e["task"], seed=e["seed"], k=k, tool=c["name"], ok=bool(r["ok"]), code=r.get("code"))))
jobs = jobs[:LIM]
with ThreadPoolExecutor(4) as ex, open(OUT, "w") as o:
    for r in ex.map(one, jobs): o.write(json.dumps(r) + "\n")
print(len(jobs), "steps ->", OUT)
