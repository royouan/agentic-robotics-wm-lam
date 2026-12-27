"""Can the frozen 4B tell what a call will do, on tasks the probe never saw? numpy only, no GPU.
  probe.py run LABELS FEATS OUT.json      probe.py power
Inputs: B0 = tool and arguments; B1 = hidden state before the call; B2 = hidden state after reading the call. References, not in the rule: B1+B0, B2t (with the 4B's reasoning).
5 folds by task. Layer, ridge and length of the MLP training are chosen on a quarter of the training tasks. The measured calls of head90 are only predicted, never trained on.
A call is ranked by one number fixed beforehand: the predicted chance of "helps" (the call brings the goal closer: progress.phi rises).

RULE (fixed 2026-12-26, before any result), linear probe, order of calls in the same state against their measured success on head90:
  CONTINUE            lower end of the 95% interval of B2 > 50% and B2 above B0 and above B1
  SCENE ONLY          otherwise, if the AUROC of B2 for "helps" is at least 65% and the upper end of the interval is below 60%
  NO CONCLUSION       otherwise
B1 is the same for all calls in one state, so its order is 50% by definition."""
import collections, json, re, sys, zlib
import numpy as np

NAMES = ("held", "kept", "closer", "relation", "stays", "new_goal", "helps"); SETS = ("B0", "B1", "B2", "B1+B0", "B2t"); S = NAMES.index("helps")
FOLDS, PCS, RIDGE, BOOT = 5, 256, (3.0, 30.0, 300.0), 2000
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -30, 30)))


# ---------------------------------------------------------------- inputs
def b0(c):
    """tool, words and numbers of the arguments"""
    a = c.get("arguments") or {}; v = np.zeros(192)
    def put(w, x=1.0): v[zlib.crc32(w.encode()) % 192] += x
    put("tool=" + c["name"])
    for k, x in a.items():
        put(f"{c['name']}.{k}")
        if isinstance(x, bool): put(f"{k}={x}")
        elif isinstance(x, (int, float)): put(f"{c['name']}.{k}.value", x / 10)
        elif isinstance(x, str): [put(f"{k}:{w}") for w in re.findall(r"[a-z]+|\d+", x.lower())]
        elif isinstance(x, list): [put(f"{k}[{i}]", y) for i, y in enumerate(x) if isinstance(y, (int, float))]
    return v


# ---------------------------------------------------------------- probes; Y may hold nan = label does not apply
class Scale:
    """z-scores, then the main directions, all from the training calls"""
    def __init__(s, X):
        s.m, s.s = X.mean(0), X.std(0) + 1e-6; Z = s.z(X); w, V = np.linalg.eigh(Z.T @ Z / len(Z)); s.V = V[:, ::-1][:, :PCS]; s.g = np.sqrt(w[::-1][:PCS].mean() + 1e-9)
    def z(s, X): return np.clip((X - s.m) / s.s, -5, 5)
    def __call__(s, X): return s.z(X) @ s.V / s.g


def linear(X, Y, lam):
    """ridge logistic regression, one label at a time"""
    A = np.c_[X, np.ones(len(X))]; W = np.zeros((A.shape[1], Y.shape[1])); R = lam * np.eye(A.shape[1]); R[-1, -1] = 1e-3
    for j in range(Y.shape[1]):
        i = ~np.isnan(Y[:, j]); B, y, w = A[i], Y[i, j], W[:, j]
        if len(y) == 0: continue
        for _ in range(12): p = sig(B @ w); w = w - np.linalg.solve(B.T @ (B * (p * (1 - p))[:, None]) + R, B.T @ (p - y) + R @ w)
        W[:, j] = w
    return lambda X: np.c_[X, np.ones(len(X))] @ W


def mlp(X, Y, steps, val=None, seed=0, h=64, lr=3e-3, wd=0.05):
    """one hidden layer for all labels, AdamW. With val = (X, Y): the best number of steps, else the trained function"""
    g = np.random.default_rng(seed); M = ~np.isnan(Y); T = np.where(M, Y, 0); n = np.maximum(M.sum(0), 1); p0 = np.clip(T.sum(0) / n, .01, .99)
    P = [g.normal(0, 1 / np.sqrt(X.shape[1]), (X.shape[1], h)), np.zeros(h), np.zeros((h, Y.shape[1])), np.log(p0 / (1 - p0))]; m, v = [0 * p for p in P], [0 * p for p in P]; best = (1e9, 25)
    f = lambda Q: np.maximum(Q @ P[0] + P[1], 0) @ P[2] + P[3]
    for t in range(1, steps + 1):
        H = np.maximum(X @ P[0] + P[1], 0); D = (sig(H @ P[2] + P[3]) - T) * M / n; E = (D @ P[2].T) * (H > 0); G = [X.T @ E, E.sum(0), H.T @ D, D.sum(0)]
        for i in range(4): m[i] = .9 * m[i] + .1 * G[i]; v[i] = .999 * v[i] + .001 * G[i] ** 2; P[i] = P[i] - lr * (m[i] / (1 - .9 ** t) / (np.sqrt(v[i] / (1 - .999 ** t)) + 1e-8) + wd * P[i] * (P[i].ndim == 2))
        if val and t % 25 == 0: best = min(best, (loss(f(val[0]), val[1]), t))
    return best[1] if val else f


def loss(Z, Y):
    """mean over the labels of the log loss"""
    L = np.where(np.isnan(Y), np.nan, np.logaddexp(0, Z) - np.nan_to_num(Y) * Z); k = ~np.isnan(L).all(0); return np.nanmean(np.nanmean(L[:, k], 0))


def crossfit(X, Y, T, XH, TH, seed=0):
    """X: list of candidate inputs (layers). Predictions for every call from probes that never saw its task: {kind: (base calls, head90 calls)}, share of 1 in training, choices"""
    K = sorted(set(T)); np.random.default_rng(seed).shuffle(K); fold = {t: i % FOLDS for i, t in enumerate(K)}; out = {k: (np.zeros(Y.shape), np.zeros((len(TH), Y.shape[1]))) for k in ("linear", "mlp")}; base = np.zeros(Y.shape); ch = []
    F, FH = np.array([fold[t] for t in T]), np.array([fold.get(t, 0) for t in TH], int)
    for f in range(FOLDS):
        tr, te, hd = F != f, F == f, FH == f; A = sorted(set(T[tr])); np.random.default_rng(100 + f).shuffle(A); I = np.isin(T, A[:len(A) // 4]) & tr; O = tr & ~I; opt = []
        for l, x in enumerate(X):
            s = Scale(x[O]); a, b = s(x[O]), s(x[I]); opt += [(loss(linear(a, Y[O], r)(b), Y[I]), l, r) for r in RIDGE]
        _, l, r = min(opt); s = Scale(X[l][O]); n = mlp(s(X[l][O]), Y[O], 400, (s(X[l][I]), Y[I])); s = Scale(X[l][tr]); a = s(X[l][tr]); ch.append((l, r, n))
        fit = dict(linear=[linear(a, Y[tr], r)], mlp=[mlp(a, Y[tr], n, seed=k) for k in range(3)])
        for k, v in fit.items(): out[k][0][te] = np.mean([g(s(X[l][te])) for g in v], 0); out[k][1][hd] = np.mean([g(s(XH[l][hd])) for g in v], 0) if hd.any() else 0
        base[te] = np.nan_to_num(np.nanmean(np.r_[Y[tr], np.full((1, Y.shape[1]), .5)], 0))
    return out, base, ch


# ---------------------------------------------------------------- measures
def auroc(z, y):
    _, i, c = np.unique(z, return_inverse=True, return_counts=True); r = (np.cumsum(c) - (c - 1) / 2)[i]; n = y.sum(); return (r[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def ci(f, T, seed=0):
    """f(indices) with whole tasks resampled: value, 95% interval"""
    T = np.asarray(T); g = np.random.default_rng(seed); K = {t: np.flatnonzero(T == t) for t in sorted(set(T))}; N = list(K); B = []
    for _ in range(BOOT):
        with np.errstate(all="ignore"): B.append(f(np.concatenate([K[N[i]] for i in g.integers(len(N), size=len(N))])))
    return [float(x) for x in (f(np.arange(len(T))), *np.nanpercentile(B, [2.5, 97.5]))]


def order(groups, z, truth):
    """groups of calls in one state -> [(group, share of its pairs with different truth that z puts in the right order, ties 1/2)]"""
    out = []
    for k, I in groups.items():
        v = [0.5 if abs(z[i] - z[j]) < 1e-9 else float((z[i] > z[j]) == (truth[i] > truth[j])) for a, i in enumerate(I) for j in I[:a] if truth[i] != truth[j]]
        if v: out.append((k, sum(v) / len(v)))
    return out


def mean_ci(X, task): v = np.array([x for _, x in X]); return ci(lambda i: v[i].mean(), [task[k] for k, _ in X]) if X else None


def gain(P, H, z, runs):
    """success of the call with the highest prediction - success of the recorded call (cand 0). None: the chosen call has no such runs"""
    out = []
    for k, I in P.items():
        c = max(I, key=lambda i: z[i]); r = next((i for i in I if H[i]["cand"] == 0), None)
        if r is None: continue
        a, b = H[c][runs], H[r][runs]; out.append((k, 0.0 if c == r else sum(a) / len(a) - sum(b) / len(b) if a and b else None))
    return out


def verdict(b2, zero, one, auc):
    if b2[1] > 0.5 and b2[0] > zero[0] and b2[0] > one[0]: return "CONTINUE"
    return "SCENE ONLY: the probe learned how hard the scene is, not what the call does" if auc >= 0.65 and b2[2] < 0.6 else "NO CONCLUSION"


# ---------------------------------------------------------------- everything
def run(labels, feats, out):
    Z = np.load(feats); at = {k: i for i, k in enumerate(Z["id"])}; allr = [json.loads(l) for l in open(labels)]; R = [r for r in allr if r["id"] in at]; assert len(at) == len(Z["id"]); print(len(R), "of", len(allr), "labelled calls have hidden states")
    base, H = [r for r in R if "point" not in r], [r for r in R if "point" in r]; T, TH = (np.array([r["task"] for r in q]) for q in (base, H)); Y = np.array([[np.nan if r["labels"][k] is None else r["labels"][k] for k in NAMES] for r in base], float)
    n = np.zeros(len(NAMES)); keep = [(np.nansum(Y[:, j]) >= 20 and np.sum(Y[:, j] == 0) >= 20) for j in range(len(NAMES))]
    first = {}                                               # one B1 per state: tiny numerical differences may not order the calls
    def same(r): return first.setdefault(r.get("point") or r["state"], at[r["id"]])
    one = {id(r): same(r) for r in R}; idx = lambda q: [at[r["id"]] for r in q]; L = Z["B1"].shape[1]
    lay = lambda k, q: [Z[k][([one[id(r)] for r in q] if k == "B1" else idx(q)), l].astype(np.float64) for l in range(L)]
    zero = lambda q: np.array([b0(r["call"]) for r in q]).reshape(len(q), -1)
    def data(s, q): return [zero(q)] if s == "B0" else [np.c_[x, zero(q)] for x in lay("B1", q)] if s == "B1+B0" else lay(s, q)
    P = collections.defaultdict(list); [P[r["point"]].append(i) for i, r in enumerate(H)]; G = collections.defaultdict(dict)
    for i, r in enumerate(base): G[r["state"]].setdefault(json.dumps(r["call"], sort_keys=True).lower(), i)      # equal calls count once
    G = {k: list(v.values()) for k, v in G.items() if len(v) > 1}; tp, tg = {r["point"]: r["task"] for r in H}, {r["state"]: r["task"] for r in base}
    rate = [np.mean(r["A"] + r["B"]) if r["A"] + r["B"] else np.nan for r in H]; P = {k: [i for i in I if rate[i] == rate[i]] for k, I in P.items()}; yh = [r["labels"]["helps"] for r in H]; res = {}; pc = lambda v: "  -  " if v is None else "%5.1f [%.1f, %.1f]" % tuple(100 * x for x in v)
    print(len(base), "calls,", len(set(T)), "tasks;", len(H), "measured calls at", len(P), "points,", sum(len({rate[i] for i in I}) > 1 for I in P.values()), "with a difference in success;", len(G), "states with several different calls\n")
    for s in SETS:
        pred, freq, ch = crossfit(data(s, base), Y, T, data(s, H), TH)
        for kind, (z, zh) in pred.items():
            q = res[f"{s} {kind}"] = dict(chosen=ch, auroc={}, brier={}); p = sig(z)
            for j, k in enumerate(NAMES):
                if not keep[j]: continue
                i = np.flatnonzero(~np.isnan(Y[:, j])); y, a, b = Y[i, j], p[i, j], freq[i, j]; q["auroc"][k] = ci(lambda u: auroc(a[u], y[u]), T[i]); q["brier"][k] = [float(np.mean((a - y) ** 2)), float(np.mean((b - y) ** 2)), ci(lambda u: 1 - np.mean((a[u] - y[u]) ** 2) / np.mean((b[u] - y[u]) ** 2), T[i])]
            h = zh[:, S]; q["order_success"] = mean_ci(order(P, h, rate), tp); q["_o"] = dict(order(P, h, rate)); q["order_physical_head90"] = mean_ci(order(P, h, yh), tp); q["order_physical"] = mean_ci(order(G, z[:, S], Y[:, S]), tg); q["order_held"] = mean_ci(order({k: [i for i in I if not np.isnan(Y[i, 0])] for k, I in G.items()}, z[:, 0], Y[:, 0]), tg)
            for name in "AB": g = gain(P, H, h, name); v = [x for x in g if x[1] is not None]; q["gain_" + name] = dict(points=len(g), measured=len(v), moved=sum(x[1] != 0 for x in v), value=mean_ci(v, tp))
    for j, k in enumerate(NAMES):
        if keep[j]: i = ~np.isnan(Y[:, j]); print(f"{k}: {i.sum()} calls, {100 * np.nanmean(Y[:, j]):.0f}% yes"); [print("   %-13s AUROC %s   Brier %.3f, share only %.3f, better by %s%%" % (n, pc(q["auroc"][k]), *q["brier"][k][:2], pc(q["brier"][k][2]))) for n, q in res.items()]
        else: print(f"{k}: left out, fewer than 20 calls of one kind")
    print("\norder of different calls in the same state (50 = chance), ranked by the predicted chance of 'helps'")
    for n, q in res.items(): print("   %-13s measured success %s | what physically happened: head90 %s, recorded episodes %s | object held %s" % (n, *(pc(q[k]) for k in ("order_success", "order_physical_head90", "order_physical", "order_held"))))
    o = mean_ci(order({k: [i for i in I if yh[i] is not None] for k, I in P.items()}, yh, rate), tp); res["true label"] = dict(order_success=o); print(f"   true 'helps' itself against measured success: {pc(o)}   = what a perfect probe would reach; if this is near 50, the test cannot succeed")
    print("\ngain of choosing by prediction, success in points\n   A: the 2 (or 6) selection runs every call has. This probe never sees them, so they are new for it: every point counts\n   B: the later runs only; they exist only for the call that won in A and the recorded one. DO NOT USE B AS EVIDENCE: in made-up data a probe that knew nothing gained 7 points this way (null.txt)")
    for n, q in res.items():
        if "gain_A" in q: print("   %-13s A %s   B %s in %d of %d points" % (n, pc(q["gain_A"]["value"]), pc(q["gain_B"]["value"]), q["gain_B"]["measured"], q["gain_B"]["points"]))
    a, b = res["B2 linear"], res["B0 linear"]; k = sorted(a["_o"]); d = mean_ci([(x, a["_o"][x] - b["_o"][x]) for x in k], tp) if k else None; print("\nB2 - B0, order against measured success:", pc(d))
    if k and "helps" in a["auroc"]: res["decision"] = verdict(a["order_success"], b["order_success"], res["B1 linear"]["order_success"], a["auroc"]["helps"][0]); print("DECISION (linear):", res["decision"], "| same rule for the MLP, not used:", verdict(*(res[f"{s} mlp"]["order_success"] for s in ("B2", "B0", "B1")), res["B2 mlp"]["auroc"]["helps"][0]))
    else: print("NOT FINAL: nothing to order")
    json.dump({n: {k: v for k, v in q.items() if k != "_o"} if isinstance(q, dict) else q for n, q in res.items()}, open(out, "w")); return res


def power(sims=1000):
    """chance of CONTINUE. Points with a measured difference: 67 on head90 (assumed on 40 tasks). q = how often the probe orders two calls correctly by their TRUE success; measured rates come from 2-5 runs, which blurs this"""
    g = np.random.default_rng(0)
    for n in (67, 134):
        for q in (.5, .6, .7, .8, .9, 1.0):
            C, M = 0, []
            for _ in range(sims):
                v = []
                while len(v) < n:
                    b = g.beta(1.5, 1.5); p = np.clip(b + g.normal(0, .2, 2), 0, 1); a = g.binomial(2, p); r = (a + g.binomial(3, p)) / 5
                    if r[0] != r[1]: right = g.random() < q; v.append(float(((p[0] > p[1]) == right) == (r[0] > r[1])))
                v = np.array(v); c = np.array([v[i::40].sum() for i in range(40)]); m = np.array([len(v[i::40]) for i in range(40)]); w = g.integers(40, size=(300, 40)); B = c[w].sum(1) / m[w].sum(1); C += np.percentile(B, 2.5) > .5; M.append(v.mean())
            print(f"{n} points, true order right {q:.0%}: measured {100 * np.mean(M):.0f}%, interval above 50% in {100 * C / sims:.0f}% of experiments", flush=True)


if __name__ == "__main__": power() if sys.argv[1] == "power" else run(*sys.argv[2:])
