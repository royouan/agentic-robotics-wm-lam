"""OUT/events.csv + episodes.csv -> summary_by_model_dp.csv, summary_by_task_dp.csv, overlap_matrix.csv, gap_breakdown.csv, distill_shift.csv, REPORT.txt
scope trigger = the situation arose; symptom = the log shows a problem there. UB = p * f = share of ALL episodes that had it and failed. It is an upper bound, not an expected gain."""
import argparse, collections, csv, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import normalize
from extract import write
DP = ["DP1_post_grasp", "DP2_release", "DP3_recovery", "DP4_termination", "DP5_arm_choice"]; SC = ("trigger", "symptom")
read = lambda f: list(csv.DictReader(open(f)))
key = lambda r: (r["bench"], r["model"], r["episode_id"])


def boot(f, tasks, n=2000):
    g = random.Random(0); v = sorted(f(g.choices(tasks, k=len(tasks))) for _ in range(n)); return v[int(.025 * n)], v[int(.975 * n) - 1]


def main(out, ref, base):
    E, V = read(out + "/episodes.csv"), read(out + "/events.csv"); has = {s: collections.defaultdict(set) for s in SC}; cnt = {s: collections.Counter() for s in SC}; snap = collections.defaultdict(list)
    for v in V:
        for s in SC:
            if s == "trigger" or v["symptom"] == "1": has[s][key(v)].add(v["dp_type"]); cnt[s][key(v), v["dp_type"]] += 1
            if v["is_first" if s == "trigger" else "is_first_symptom"] == "1": [snap[v["bench"], m, v["dp_type"], s].append(int(v["snapshot_eligible"])) for m in [v["model"]] + ["tinyastral+trained"] * (v["bench"] == "robotwin" and v["model"] != base)]
    G = collections.defaultdict(list); [G[e["bench"], e["model"]].append(e) for e in E]; FAM = "tinyastral+trained"; G["robotwin", FAM] = [e for e in E if e["bench"] == "robotwin" and e["model"] != base]; fail = lambda e: e["strict_success"] == "0"; R, RT, OV = [], [], []
    def stat(L, d, s):
        n = len(L); H = [e for e in L if d in has[s][key(e)]]; F = sum(map(fail, H)); return n, len(H), F, 100 * len(H) / n, 100 * F / len(H) if H else 0., 100 * F / n
    for (b, m), L in sorted(G.items()):
        bt = collections.defaultdict(list); [bt[e["task"]].append(e) for e in L]
        for s in SC:
            for d in DP:
                n, h, F, p, f, ub = stat(L, d, s); lo, hi = boot(lambda tt: 100 * sum(fail(e) and d in has[s][key(e)] for t in tt for e in bt[t]) / sum(len(bt[t]) for t in tt), sorted(bt))
                alone = sum(fail(e) and has[s][key(e)] == {d} for e in L); q = snap[b, m, d, s]
                R.append(dict(bench=b, model=m, scope=s, dp=d, episodes=n, success_pct=round(100 - 100 * sum(map(fail, L)) / n, 1), p_d=round(p, 1), f_d=round(f, 1), UB_d=round(ub, 1), UB_lo=round(lo, 1), UB_hi=round(hi, 1), UB_only_this_dp=round(100 * alone / n, 1),
                              events_per_episode=round(sum(cnt[s][key(e), d] for e in L) / n, 2), first_event_snapshot_ok_pct=round(100 * sum(q) / len(q)) if q else ""))
                for t in sorted(bt): n, h, F, p, f, ub = stat(bt[t], d, s); RT.append(dict(bench=b, model=m, scope=s, task=t, dp=d, episodes=n, p_d=round(p, 1), f_d=round(f, 1), UB_d=round(ub, 1)))
            FL = [e for e in L if fail(e)]
            for d in DP:
                A = [e for e in FL if d in has[s][key(e)]]; OV.append(dict(bench=b, model=m, scope=s, given=d, failed_episodes=len(A), **{"also_" + x: round(100 * sum(x in has[s][key(e)] for e in A) / len(A), 1) if A else "" for x in DP}))
    write(out + "/summary_by_model_dp.csv", list(R[0]), R); write(out + "/summary_by_task_dp.csv", list(RT[0]), RT); write(out + "/overlap_matrix.csv", list(OV[0]), OV)
    # ever success, strict failure: where was it lost?
    GAP = []
    for e in E:
        if e["ever_success"] != "1" or not fail(e): continue
        ep = normalize.episode(e["path"], e["bench"], e["model"], e["task"], e["episode_id"]); S = ep["steps"]; on = [s["i"] for s in S if s["ok_after"]]
        if not on: d, w, i = "unattributed", "solved only inside a call, never at the end of one", ""
        elif not any(s["name"] for s in S[on[-1] + 1:]): d, w, i = "DP4_termination", "still solved at the end, but not declared (" + ep["end"] + ")", on[-1]
        else:
            i = on[-1] + 1; n = S[i]["name"]
            if n in ("locate", "inspect", "verify", "done", "home"): d, w = "DP2_release", "came undone by itself or on retreat, during " + n
            else: d, w = "DP4_termination", "went on acting, lost by " + str(n)
        GAP.append(dict(bench=e["bench"], model=e["model"], task=e["task"], seed=e["seed"], episode_id=e["episode_id"], dp=d, how=w, step=i, end_reason=ep["end"], path=e["path"]))
    write(out + "/gap_breakdown.csv", "bench model task seed episode_id dp how step end_reason path".split(), GAP)
    # distillation shift on the same task and seed
    X = {(e["task"], e["seed"]): e for e in G.get(("robotwin", ref), [])}; Y = {(e["task"], e["seed"]): e for e in G.get(("robotwin", base), [])}; K = sorted(X.keys() & Y.keys()); T = sorted({k[0] for k in K}); SH = []
    for s in SC:
        for d in DP:
            a, b = ([Z[k] for k in K] for Z in (X, Y)); sa, sb = stat(a, d, s), stat(b, d, s); z = lambda e: 100 * (d in has[s][key(e)]); u = lambda e: z(e) * fail(e); by = collections.defaultdict(list); [by[k[0]].append(k) for k in K]
            ci = lambda q: boot(lambda tt: sum(q(X[k]) - q(Y[k]) for t in tt for k in by[t]) / sum(len(by[t]) for t in tt), T); cp, cu = ci(z), ci(u)
            SH.append(dict(scope=s, dp=d, pairs=len(K), p_base=round(sb[3], 1), p_distilled=round(sa[3], 1), dp_shift=round(sa[3] - sb[3], 1), dp_lo=round(cp[0], 1), dp_hi=round(cp[1], 1), f_base=round(sb[4], 1), f_distilled=round(sa[4], 1), UB_base=round(sb[5], 1), UB_distilled=round(sa[5], 1), dUB=round(sa[5] - sb[5], 1), dUB_lo=round(cu[0], 1), dUB_hi=round(cu[1], 1)))
    write(out + "/distill_shift.csv", list(SH[0]), SH)
    # gate: symptom UB >= 8, then greedy by the failures not covered yet
    GT = []
    for (b, m), L in sorted(G.items()):
        ub = {r["dp"]: r for r in R if (r["bench"], r["model"], r["scope"]) == (b, m, "symptom")}; left = [e for e in L if fail(e)]; cand = [d for d in DP if ub[d]["UB_d"] >= 8]; k = 0
        while cand:
            d = max(cand, key=lambda d: sum(d in has["symptom"][key(e)] for e in left)); new = sum(d in has["symptom"][key(e)] for e in left); left = [e for e in left if d not in has["symptom"][key(e)]]; cand.remove(d); k += 1
            GT.append(dict(bench=b, model=m, rank=k, dp=d, UB_d=ub[d]["UB_d"], UB_lo=ub[d]["UB_lo"], new_UB=round(100 * new / len(L), 1), passes_with_ci=int(ub[d]["UB_lo"] >= 8), snapshot_ok_pct=ub[d]["first_event_snapshot_ok_pct"]))
    write(out + "/gate.csv", list(GT[0]), GT)
    L = []; say = lambda *x: L.append(" ".join(map(str, x)))
    for b, m in sorted(G):
        r0 = [r for r in R if (r["bench"], r["model"]) == (b, m)]; say(f"\n== {b} {m}: {r0[0]['episodes']} episodes, strict {r0[0]['success_pct']}%"); none = sum(fail(e) and not has["symptom"][key(e)] for e in G[b, m]); say("   failures with no symptom at any DP:", none, "of", sum(map(fail, G[b, m])))
        for r in r0: say(f"   {r['scope']:8s}{r['dp']:16s} p {r['p_d']:5.1f}  f {r['f_d']:5.1f}  UB {r['UB_d']:5.1f} [{r['UB_lo']:.1f}, {r['UB_hi']:.1f}]  only this DP {r['UB_only_this_dp']:4.1f}  per episode {r['events_per_episode']:.2f}  snapshot ok {r['first_event_snapshot_ok_pct']}%")
    say("\n== gate (symptom UB >= 8; new_UB = failures not covered by a higher rank)"); [say("  ", g) for g in GT if g["model"] in (ref, FAM, base)]
    say("\n== ever solved but strict failure"); [say("  ", *k, n) for k, n in sorted(collections.Counter((g["bench"], g["model"], g["dp"], g["how"]) for g in GAP).items())]
    say(f"\n== distillation shift, {ref} - {base}, same {len(K)} RoboTwin episodes"); [say("  ", x) for x in SH]; open(out + "/REPORT.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.expanduser("~/y/microg/stage0/out")); ap.add_argument("--ref", default="ta4b"); ap.add_argument("--base", default="base4b"); a = ap.parse_args(); main(a.out, a.ref, a.base)
