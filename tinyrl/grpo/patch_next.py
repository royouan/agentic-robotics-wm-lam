"""patch_next.py HARNESS_COPY   with HINT_STEP_DIR set, every planner message carries one suggested next call (next_hint.py). Unset = no change."""
import os, shutil, sys
d = sys.argv[1] + "/harness/single_arm"; p = d + "/planner.py"; s = open(p).read(); a = '        txt += H.state_text() + D.budget_text(el, S)\n'; assert s.count(a) == 1 and "HINT_STEP_DIR" not in s
s = s.replace(a, a + '        if os.environ.get("HINT_STEP_DIR") and branch is None:\n            import importlib.util as _u\n            _s = _u.spec_from_file_location("next_hint", os.path.join(os.path.dirname(os.path.abspath(__file__)), "next_hint.py")); _m = _u.module_from_spec(_s); _s.loader.exec_module(_m)\n            txt += _m.text(D.folder, S["steps"])\n')
open(p, "w").write(s); shutil.copy(os.path.join(os.path.dirname(os.path.abspath(__file__)), "next_hint.py"), d)
