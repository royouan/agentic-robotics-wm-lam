"""arm R: as many RoboTwin rows as A has, random, the same share of every task; the mirror image of L. usage: pick4.py DIR"""
import collections, json, random, sys
D = sys.argv[1]; C = json.load(open(f"{D}/C.json")); n = len(json.load(open(f"{D}/A.json"))); print(collections.Counter(x.split("|")[0] for x in C)); print("A", collections.Counter(x.split("|")[0] for x in json.load(open(f"{D}/A.json"))))
G = collections.defaultdict(list)
for x in C:
    if x.startswith("R50|"): G[x.split("|")[1].split("__s")[0]].append(x)
R = []
for k in sorted(G): v = sorted(G[k]); random.Random("R0" + k).shuffle(v); R += [((i + .5) / len(v), x) for i, x in enumerate(v)]
R = [x for _, x in sorted(R)][:n]; print("tasks", len(G), "R", len(R)); assert len(R) == n; json.dump(R, open(f"{D}/R.json", "w"))
