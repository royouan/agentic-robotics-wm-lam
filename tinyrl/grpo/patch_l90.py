"""LIBERO-90 as training tasks: number 1000+i means libero_90 task i, so folders, pairs and tables keep working with plain numbers.
SCENE_SEED=n fixes the fixture positions that env.reset() draws from np.random (they are not part of the saved initial state), so all tries of a state share one scene. Unset = no change."""
import sys
p = sys.argv[1]; s = open(p).read(); assert "SCENE_SEED" not in s
def rep(a, b):
    global s; assert s.count(a) == 1, a; s = s.replace(a, b)
rep('    s = str(index_or_name)\n', '    s = str(index_or_name)\n    if s.isdigit() and int(s) >= 1000:\n        _libero(); return "libero_90", int(s) - 1000\n')
rep('        self.suite_name, self.task_id = split(task)\n', '        self.suite_name, self.task_id = split(task)\n        if os.environ.get("SCENE_SEED"):\n            np.random.seed(int(os.environ["SCENE_SEED"]))\n')
open(p, "w").write(s)
