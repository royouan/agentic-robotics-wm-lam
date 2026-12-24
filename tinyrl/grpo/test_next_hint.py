"""test_next_hint.py SIGNAL_DIR HINT_DIR   on recordings: does the suggestion follow the source attempt, and does it reach done in other successes?"""
import collections, glob, json, os, sys
import next_hint as N
R, S = sys.argv[1:]; own = tot = end = ne = 0; L = collections.Counter()
for f in glob.glob(S + "/*.json"):
    W = json.load(open(f)); k = os.path.basename(f)[:-5]; L[len(W)] += 1; assert W[-1]["name"] == "done"
    for d in glob.glob(f"{R}/r*/{k}/episode.json"):
        e = json.load(open(d)); st = e["steps"]
        if N.route(st) == W:
            for i, x in enumerate(st): c = x["call"]; h = c in W and N.did(x) and c["name"] != "done"; tot += h; own += h and W[N.pointer(W, st[:i])] == c
        elif e["success"] and e["end_reason"] == "model_done": ne += 1; end += N.pointer(W, st[:-1]) == len(W) - 1 or st[-2]["call"]["name"] in N.SKIP | {"done"} and N.pointer(W, [x for x in st if x["call"]["name"] != "done"]) == len(W) - 1
print("route lengths", dict(sorted(L.items())), "| source attempt followed", own, "/", tot, "| other successes reaching done", end, "/", ne)
