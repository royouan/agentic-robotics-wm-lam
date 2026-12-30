"""logs -> OUT/events.csv (+ .parquet if pandas is there) and OUT/episodes.csv.   extract.py [--root ~/y/microg] [--out stage0/out]"""
import argparse, csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import normalize, detectors, snapshot_check
EV = "bench model task seed episode_id step dp_type is_first symptom is_first_symptom detail tool ever_success strict_success end_reason snapshot_eligible snapshot_reason path".split()
EP = "bench model task seed episode_id n_steps end_reason ever_success strict_success path".split()


def build(eps):
    ev = []
    for e in eps:
        for dp, f in detectors.DPS.items():
            seen = sym = False
            for i, bad, why in sorted(f(e), key=lambda x: x[0]):
                ok, r = snapshot_check.check(e, i)
                ev.append(dict(bench=e["bench"], model=e["model"], task=e["task"], seed=e["seed"], episode_id=e["episode_id"], step=i, dp_type=dp, is_first=int(not seen), symptom=int(bad), is_first_symptom=int(bad and not sym),
                               detail=why, tool=e["steps"][i]["name"], ever_success=int(e["ever"]), strict_success=int(e["strict"]), end_reason=e["end"], snapshot_eligible=int(ok), snapshot_reason=r, path=e["path"]))
                seen = True; sym = sym or bad
    return ev


def write(path, cols, rows):
    with open(path, "w", newline="") as f: w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default=os.path.expanduser("~/y/microg")); ap.add_argument("--out", default=os.path.expanduser("~/y/microg/stage0/out")); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    eps, bad = normalize.load(a.root); infra = [e for e in eps if e["infra"]]; eps = [e for e in eps if not e["infra"]]; ev = build(eps)
    write(a.out + "/events.csv", EV, ev); write(a.out + "/episodes.csv", EP, [dict(bench=e["bench"], model=e["model"], task=e["task"], seed=e["seed"], episode_id=e["episode_id"], n_steps=len(e["steps"]), end_reason=e["end"], ever_success=int(e["ever"]), strict_success=int(e["strict"]), path=e["path"]) for e in eps])
    try: import pandas as pd; pd.read_csv(a.out + "/events.csv").to_parquet(a.out + "/events.parquet")
    except Exception as x: print("no parquet:", x)
    print(f"{len(eps)} episodes, {len(ev)} events, unreadable {len(bad)}, infra errors left out {len(infra)}"); [print("  ", *b) for b in bad[:5]]
