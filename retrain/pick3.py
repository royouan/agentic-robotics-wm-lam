"""arm H: A plus as many other simulator rows, random: does twice the data help more than A? usage: pick3.py DIR"""
import json, random, sys
D = sys.argv[1]; A, C = (json.load(open(f"{D}/{x}.json")) for x in "AC"); s = set(A); R = sorted(x for x in C if x not in s); random.Random("H0").shuffle(R); H = A + R[:len(A)]
assert len(set(H)) == 2 * len(A); json.dump(H, open(f"{D}/H.json", "w")); print("H", len(H))
