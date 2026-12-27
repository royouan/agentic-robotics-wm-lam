"""same.py old REPO_L90 REPO_VAR     numbers 0-199 and 1000-1089 lead to exactly the same scene file, sentence and start states in both copies (no GPU)
same.py save OUT                    (where check.py ran) fixture and object positions of 10 new tasks after settling, OUT/expected.json
same.py new OUT                     (server) the same numbers again; differences in millimetres"""
import hashlib, json, os, subprocess, sys
D = os.path.dirname(os.path.abspath(__file__))
OLD = [*range(200), *range(1000, 1090)]


def one(repo):
    """runs in its own process: what each number leads to"""
    sys.path[:0] = [repo + "/harness/adapters", repo + "/harness", repo, os.environ.get("ROBODAWN_REPO", "")]; import numpy as np, env_libero as E
    _, bench, path, _ = E._libero(); C, R = {}, []
    for n in OLD:
        s, i = E.split(str(n)); b = C.setdefault(s, bench.get_benchmark_dict()[s]()); t = b.get_task(i); f = os.path.join(path("bddl_files"), t.problem_folder, t.bddl_file); x = np.asarray(b.get_task_init_states(i))
        R.append([n, s, i, t.language, hashlib.md5(open(f, "rb").read()).hexdigest(), list(x.shape), hashlib.md5(x.tobytes()).hexdigest()])
    print("RESULT" + json.dumps(R))


def old(a, b):
    r = [json.loads(subprocess.run([sys.executable, __file__, "one", os.path.abspath(x)], capture_output=True, text=True, check=True).stdout.split("RESULT")[1]) for x in (a, b)]
    bad = [(x, y) for x, y in zip(*r) if x != y]; assert len(r[0]) == len(OLD) and not bad, bad[:3]; print("SAMEOK", len(OLD), "old numbers unchanged,", len({x[4] for x in r[0]}), "different scene files"); return r


def positions(out):
    sys.path.insert(0, D); import check as K, numpy as np
    T = json.load(open(out + "/tasks.json")); R = {}
    for t in T[::max(1, len(T) // 10)][:10]:
        e = K.env(f"{out}/bddl/{t['id']}.bddl"); X = np.load(f"{out}/init/{t['layout']}.npy"); K.settle(e, X[10]); R[str(t["number"])] = {n: K.pose(e.env, n)[0].tolist() for n in sorted(e.env.obj_body_id)}
    return R


def save(out): json.dump(positions(out), open(out + "/expected.json", "w")); print("saved")


def new(out):
    a, b = json.load(open(out + "/expected.json")), positions(out); m = 0
    for n in a: d = {k: 1000 * max(abs(x - y) for x, y in zip(a[n][k], b[n][k])) for k in a[n]}; k = max(d, key=d.get); m = max(m, d[k]); print(n, k, f"{d[k]:.2f} mm")
    print("NEWOK" if m < 2 else "NEWDIFF: run check.py on this machine", f"largest {m:.2f} mm")


if __name__ == "__main__": dict(one=one, old=old, save=save, new=new)[sys.argv[1]](*sys.argv[2:])
