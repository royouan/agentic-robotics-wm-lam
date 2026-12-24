"""ROLL_T=<t>: sample every planner call (first try and retries) at temperature t without top-p / top-k truncation. Unset = the official harness."""
import sys
p = sys.argv[1]; s = open(p).read()
a = '"temperature": 0.0 if attempt == 0 else 0.6, "max_tokens": max_tokens,'
b = '**ROLL_SAMPLING, "temperature": ROLL_T if ROLL_T is not None else (0.0 if attempt == 0 else 0.6), "max_tokens": max_tokens,'
assert s.count(a) == 1 and "ROLL_T" not in s
s = s.replace(a, b)
h = "def chat(url, body, timeout):\n"
assert s.count(h) == 1
s = s.replace(h, 'ROLL_T = float(os.environ["ROLL_T"]) if os.environ.get("ROLL_T") else None\nROLL_SAMPLING = {} if ROLL_T is None else {"top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}\n\n\n' + h)
open(p, "w").write(s)
