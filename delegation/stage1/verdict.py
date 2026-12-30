"""The user's rule on a restore-test folder: a state agrees when all three restores have the original's success AND next call. usage: verdict.py DIR"""
import glob, json, os, sys
D = sys.argv[1]; EXTRA = {"DP2_handover_block_2"}; ok, n, miss, bad = {}, {}, [], []
J = lambda i, f: json.load(open(f"{D}/{i}/{f}.json")) if os.path.exists(f"{D}/{i}/{f}.json") else None
ids = [os.path.basename(os.path.dirname(p)) for p in sorted(glob.glob(os.path.dirname(os.path.abspath(__file__)) + "/out/DP*/controls.json"))]
for i in ids:
    R = [J(i, f) for f in ("original", "restored1", "restored2", "fresh")]; dp = i[:3] if i not in EXTRA else "extra"; n[dp] = n.get(dp, 0) + 1
    if None in R: bad.append(i); continue
    nx = [json.dumps(r["calls"][r["n0"]] if len(r["calls"]) > r["n0"] else None, sort_keys=True) for r in R]; s = [bool(r["success"]) for r in R]
    if len(set(nx)) == 1 and len(set(s)) == 1: ok[dp] = ok.get(dp, 0) + 1
    else: miss.append((i, "success" if len(set(s)) > 1 else "", "next" if len(set(nx)) > 1 else ""))
dps = ("DP2", "DP3", "DP4"); t = sum(ok.get(d, 0) for d in dps); P = not bad and (t >= 10 or all(ok.get(d, 0) >= .8 * n[d] for d in dps))
print("PASS" if P else "FAIL", f"{t}/{sum(n[d] for d in dps)}", {d: f"{ok.get(d, 0)}/{n[d]}" for d in n}, "mismatch", miss, "crashed", bad); sys.exit(not P)
