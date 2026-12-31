"""public teacher data: after a negative or uncertain place / verify report, what does the teacher do next, and how often does its thinking set the report against the image? rough text rules. usage: report_rows.py train.jsonl"""
import collections, json, random, re, sys
C, A, D, X = collections.Counter(), collections.defaultdict(collections.Counter), collections.Counter(), collections.defaultdict(list); N = collections.Counter()
IMG = re.compile(r"\b(image|camera|picture|photo|visually|looks?|appears?|see)\b", re.I)
AGAINST = re.compile(r"mis-?detect|false (alarm|negative|positive)|(measure|detect|report|verify|check|perception|harness|segmentation)\w*[^.]{0,60}\b(wrong|unreliable|incorrect|confus|mistak|inaccurate|noisy|not reliable|may be off|misleading)|\b(wrong|unreliable|spurious|bogus)\b[^.]{0,40}(measure|detect|report|reading)|(but|however|though)[^.]{0,30}(image|camera|picture)[^.]{0,40}(show|look|suggest)", re.I)
for r in map(json.loads, open(sys.argv[1])):
    b = r["id"].split("|")[0]
    if b not in ("L3", "G3", "R50"): continue
    N[b] += 1; u = [m["content"] for m in r["messages"] if m["role"] == "user"][-1]; m = re.search(r"Result of (\w+): (.*)", u); t = r["messages"][-1]["content"]; th = t.split("</think>")[0]; nx = re.search(r'"name": "(\w+)"', t); nx = nx[1] if nx else "none"
    if AGAINST.search(th): D[b, "thinking against a report"] += 1
    if not m or m[1] not in ("place", "verify"): continue
    s = m[2]; k = "OFF_TARGET" if "OFF_TARGET" in s else "NOT_SEEN/UNSURE" if re.search("RELEASED_NOT_SEEN|MEASURE_UNSURE", s) else "verify false" if m[1] == "verify" and '"ok": false' in s else "verify null" if m[1] == "verify" and '"ok": null' in s else None
    if not k: continue
    C[b, k] += 1; A[b, k][nx] += 1
    if AGAINST.search(th): D[b, k] += 1; X[b, k].append((r["id"], th.replace("\n", " ")[:330], nx))
print("rows", dict(N)); print("thinking against any report", {k[0]: v for k, v in D.items() if k[1] == "thinking against a report"})
for k in sorted(C): print(k, C[k], "next", dict(A[k].most_common(5)), "against", D[k])
g = random.Random(0)
for k in sorted(X):
    for x in g.sample(X[k], min(2, len(X[k]))): print("*", k, x)
