"""After patch_temp.py and patch_rec.py. With HINT_DIR set, the first LIBERO message also carries HINT_DIR/t<task>_s<state>.txt (training only). Unset = no change."""
import sys
p = sys.argv[1]; s = open(p).read(); a = '        return f"Task: {self.instruction}\\n"\n'
i = s.index("adapter_libero import LiberoAdapter"); assert "HINT_DIR" not in s and s[i:].count(a) == 1
b = '''        t, d = f"Task: {self.instruction}\\n", os.environ.get("HINT_DIR")
        return t + (Path(d) / f"{Path(self.folder).name}.txt").read_text() if d else t
'''
open(p, "w").write(s[:i] + s[i:].replace(a, b))
