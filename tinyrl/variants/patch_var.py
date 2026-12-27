"""patch_var.py repo REPO        numbers 2000+ in a COPY of repo_l90 (one line in split(), one after it); 0-199 and 1000-1089 go the old way
patch_var.py loop OUT.py      loop.py -> loopvar.py: training tasks come from variants.order(seed) (needs VARIANTS)"""
import os, shutil, sys
H = os.path.dirname(os.path.abspath(__file__))


def rep(s, a, b): assert s.count(a) == 1, a; return s.replace(a, b)


def repo(r):
    p = r + "/harness/adapters/env_libero.py"; s = open(p).read(); assert "libero_90" in s and "variants" not in s, "needs a copy of repo_l90 that is not patched yet"
    s = rep(s, "    if s.isdigit() and int(s) >= 1000:\n", "    if s.isdigit() and int(s) >= 2000:\n        _libero(); import variants; return variants.register(), int(s) - 2000\n    if s.isdigit() and int(s) >= 1000:\n")
    s = rep(s, "        self.suite_name, self.task_id = split(task)\n", "        self.suite_name, self.task_id = split(task)\n        if self.suite_name == \"libero_var\":\n            import variants; variants.check(self.suite_name, seed)\n")
    open(p, "w").write(s); shutil.copy(H + "/variants.py", os.path.dirname(p)); print("patched", p)


def loop(o):
    s = open(H + "/loop.py").read(); s = rep(s, 'st["order"] = g.sample(range(150), 150)', 'st["order"] = variants.order(a.seed)'); s = rep(s, "import argparse,", "import variants, argparse,"); open(o, "w").write(s); print("wrote", o)


if __name__ == "__main__": dict(repo=repo, loop=loop)[sys.argv[1]](sys.argv[2])
