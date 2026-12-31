"""arm V: as many rows as A; every row that follows a negative or uncertain place / verify report, the rest random from A, same domain mix. usage: pick5.py DATA DIR"""
import collections, json, random, re, sys
P, D = sys.argv[1:3]; A = json.load(open(f"{D}/A.json")); S = []
for r in map(json.loads, open(P + "/train.jsonl")):
    if r["id"].split("|")[0] not in ("L3", "G3", "R50"): continue
    u = [m["content"] for m in r["messages"] if m["role"] == "user"][-1]; m = re.search(r"Result of (\w+): (.*)", u)
    if m and m[1] in ("place", "verify") and re.search("OFF_TARGET|RELEASED_NOT_SEEN|MEASURE_UNSURE", m[2]) or m and m[1] == "verify" and re.search('"ok": (false|null)', m[2]): S.append(r["id"])
s = set(S); print("after a bad report", len(S), "already in A", len(s & set(A))); dom = lambda x: x.split("|")[0]; V = []; g = random.Random("V0")
for d in ("L3", "G3", "R50"):      # the same number of rows of every domain as in A
    a = [x for x in A if dom(x) == d]; b = [x for x in S if dom(x) == d]; f = [x for x in a if x not in s]; g.shuffle(f); V += b + f[:len(a) - len(b)]
assert len(set(V)) == len(A) and collections.Counter(map(dom, V)) == collections.Counter(map(dom, A)); print("V", len(V), collections.Counter(map(dom, V)), "bad-report rows", len(s & set(V))); json.dump(V, open(f"{D}/V.json", "w"))
