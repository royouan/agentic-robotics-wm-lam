"""Agreement of restored runs with the original one, and the first thing that differed -> out/REPORT.txt, out/result.json"""
import collections, glob, json, os, sys
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)) + "/out"; J = lambda i, f: json.load(open(f"{D}/{i}/{f}.json")) if os.path.exists(f"{D}/{i}/{f}.json") else None
key = lambda c: json.dumps(c, sort_keys=True)
def obj(c): a = c.get("arguments") or {}; return c.get("name"), a.get("arm"), str(a.get("object") or a.get("objects")) if isinstance(a, dict) else None
def first(i, A, B, na, nb):
    """first difference between two continuations, in the order things happen: shown text, picture, reply, tool result"""
    n0 = A["n0"]; ca, cb = A["calls"][n0:], B["calls"][n0:]
    for k in range(max(len(ca), len(cb))):
        la, lb = (X["log"][k] if k < len(X["log"]) else None for X in (A, B))
        if k >= len(ca) or k >= len(cb): return k, "ended at another call (time or call limit)" if "wall_timeout" in (A["end"], B["end"]) else "ended at another call"
        if la["text"] != lb["text"]: return k, "arm state text"
        if ca[k] != cb[k]: return k, "reply differs, " + ("same request" if all(A["log"][m]["images"] == B["log"][m]["images"] for m in range(k + 1)) else "pictures not pixel-identical")
        if key(A["results"][n0 + k]) != key(B["results"][n0 + k]): return k, "tool result values differ after the same call" + ("" if A["codes"][n0 + k] == B["codes"][n0 + k] else " (other result code)")
    return None, "identical" if A["end"] == B["end"] else "same calls, other ending"
def pix(i, a, b):
    x, y = (np.load(f"{D}/{i}/{n}.npz") for n in (a, b)); d = [np.abs(x[k].astype(int) - y[k].astype(int)) for k in x.files]; return round(float(np.mean([v.mean() for v in d])), 3)
rows, L = [], []
for i in sorted(os.path.basename(p) for p in glob.glob(f"{D}/DP*")):
    st, O = J(i, "status") or {}, J(i, "original")
    for m in ("run", "fresh"):
        if J(i, f"error_{m}"): L.append(f"{i}: ERROR in {m}: {J(i, f'error_{m}')['error']}")
    if not O: L.append(f"{i}: not tested, {st.get('status', 'no state')} {st.get('held', '')}"); continue
    R = {n: J(i, n) for n in ("restored1", "restored2", "fresh")}; pairs = [("original", n) for n in R] + [("restored1", "restored2")]; A = {"original": O, **R}
    for a, b in pairs:
        if not A[a] or not A[b]: continue
        k, why = first(i, A[a], A[b], a, b); n0 = O["n0"]; x, y = (A[t]["calls"][n0] if len(A[t]["calls"]) > n0 else {} for t in (a, b))
        rows.append(dict(id=i, dp=i[:3], pair=f"{a} vs {b}", success=[A[a]["success"], A[b]["success"]], same_success=A[a]["success"] == A[b]["success"], same_next=x == y, same_next_loose=obj(x) == obj(y), next=[x, y], differs_at=k, why=why, picture_diff=pix(i, a, b), ends=[A[a]["end"], A[b]["end"]], calls=[len(A[a]["calls"]) - n0, len(A[b]["calls"]) - n0], physics_error=A[b].get("physics_error")))
def rate(q, f): return f"{sum(r[f] for r in q)}/{len(q)}"
L.append("\npair                        point  same success  same next call  same tool+arm+object")
for pr in ("original vs restored1", "original vs restored2", "original vs fresh", "restored1 vs restored2"):
    for dp in ("DP2", "DP3", "DP4", "all"):
        q = [r for r in rows if r["pair"] == pr and dp in (r["dp"], "all")]
        if q: L.append(f"{pr:27s} {dp:5s}  {rate(q, 'same_success'):12s}  {rate(q, 'same_next'):14s}  {rate(q, 'same_next_loose')}")
L.append("\nfirst difference (call number after the restore, reason)")
for r in rows: L.append(f"{r['id']:38s} {r['pair']:24s} success {r['success']} ends {r['ends']} calls {r['calls']} | first at {r['differs_at']}: {r['why']} | picture diff {r['picture_diff']} | {r['physics_error']}")
L.append("\nreasons: " + str(dict(collections.Counter((r["pair"].split()[0], r["why"]) for r in rows)))); L.append("\nrepeatability of the parts from one restored state")
for i in sorted({r["id"] for r in rows}): L.append(f"{i}: {json.dumps(J(i, 'controls'))}")
open(f"{D}/REPORT.txt", "w").write("\n".join(L)); json.dump(rows, open(f"{D}/result.json", "w"), indent=1); print("\n".join(L))
