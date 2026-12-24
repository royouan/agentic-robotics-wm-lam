"""60 training pairs (task, initial state): 4 tasks from each of the 15 suite x variant cells, states 10-39, fixed seed."""
import random
r = random.Random(20261223); P = []
for c in range(15):
    P += [(c * 10 + t, r.randint(10, 39)) for t in sorted(r.sample(range(10), 4))]
r.shuffle(P)
if __name__ == "__main__":
    for t, s in P: print(t, s)
