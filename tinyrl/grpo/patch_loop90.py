"""loop.py -> loop90.py: the same GRPO loop, tasks drawn from the 72 LIBERO-90 training tasks (18 development tasks left out)"""
import os, sys, json, random
H = os.path.dirname(os.path.abspath(__file__)); s = open(H + "/loop.py").read()
DEV = sorted(random.Random(90).sample(range(1000, 1090), 18)); TR = [t for t in range(1000, 1090) if t not in DEV]      # same rule as branch.py dev_tasks
a = "st[\"order\"] = g.sample(range(150), 150)"; assert s.count(a) == 1
s = s.replace(a, f"st[\"order\"] = g.sample({TR}, {len(TR)})")
open(H + "/loop90.py", "w").write(s); json.dump(DEV, open(sys.argv[1] + "/dev_tasks.json", "w")); print(len(TR), "training tasks,", len(DEV), "development tasks", DEV)
