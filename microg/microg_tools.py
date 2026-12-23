"""Measured-physics tool layer, switched on by MICROG_TOOLS=1 (independent of MICROG, so it can be checked on Earth too).

The stock Guava tools assume gravity in four places; each is replaced by a measurement:
  1. place in/on stops 1 cm + 2 cm above the support and lets the object drop  -> release at contact (in: near the floor);
     other relations keep the stock height (they do not need gravity to hold).
  2. predicate `on` accepts any height above the top, `in` a bottom up to 3 cm over the rim -> `on` needs a gap <= 0.8 cm,
     `in` needs the bottom below the rim.
  3. verify/done judge one instant -> they also watch the named objects for ~1 s and fail ['still', obj] if one is moving.
  4. post_release calls an object > 3 cm up and > 10 cm away a mis-detection -> trusted as measured; after place in/on the
     relation (with the stillness watch) is re-checked and reported.
locate additionally reports each object's measured velocity. No simulator truth is used: adapter perception + waiting only.
"""
import os
import numpy as np

STILL_STEPS = int(os.environ.get("MICROG_STILL_STEPS", "20"))
STILL_CM = float(os.environ.get("MICROG_STILL_CM", "1.5"))
ON_GAP = 0.008
ADDENDUM = ("- Measured-physics tools: verify and done also watch the named objects for about 1 s and add a failed check "
            "['still', obj] when one is still moving. 'on' needs the bottom within 0.8 cm of the support top (touching); "
            "'in' needs the bottom below the rim. place with in/on lowers the object to contact before letting go and then "
            "re-checks the relation. locate reports velocity_cm_s for each object.\n")


def enabled():
    return os.environ.get("MICROG_TOOLS", "0") == "1"


def _wait(A, n):
    d = A.env.rob.sim.data
    t0 = float(d.time)
    A.env._settle(n)
    return max(float(d.time) - t0, 1e-3)


def _motion(A, names, n):
    o0 = A.perceive(names)
    dt = _wait(A, n)
    o1 = A.perceive(names)
    return {k: (None if o0.get(k) is None or o1.get(k) is None else (o0[k]["center"], o1[k]["center"], dt)) for k in names}


def install(flags_mod):
    import planner
    import adapter_guava
    U, G = planner.UnifiedHarness, flags_mod.GenHarness

    pred0 = U._pred
    def _pred(self, p, args, now, hands):
        if p == "on" and len(args) >= 2:
            a, b = self._g(args[0], now), self._g(args[1], now)
            over = bool(np.all(a["center"][:2] > b["min"][:2] - 0.025) and np.all(a["center"][:2] < b["max"][:2] + 0.025))
            gap = float(a["min"][2] - b["max"][2])
            return (over and -0.03 <= gap <= ON_GAP), (f"{args[0]} over {args[1]}: {over}; bottom {a['min'][2] * 100:.0f} cm vs top "
                                                       f"{b['max'][2] * 100:.0f} cm (gap {gap * 100:.1f} cm; touching needs <= 0.8)")
        if p == "in" and len(args) >= 2:
            a, c = self._g(args[0], now), self._g(args[1], now)
            xy = bool(np.all(a["center"][:2] > c["min"][:2]) and np.all(a["center"][:2] < c["max"][:2]))
            below = bool(a["min"][2] < c["max"][2] - 0.005)
            d = float(np.linalg.norm(a["center"][:2] - c["center"][:2]))
            return (xy and below), (f"{args[0]} centre {d * 100:.0f} cm from {args[1]} centre, bottom {a['min'][2] * 100:.0f} cm vs "
                                    f"rim {c['max'][2] * 100:.0f} cm (inside needs the bottom below the rim)")
        return pred0(self, p, args, now, hands)
    U._pred = _pred

    eval0 = U.evaluate
    def evaluate(self, checks):
        allok, out = eval0(self, checks)
        held = set(self.T.holding.values())
        names = []
        for c in checks:
            if isinstance(c, (list, tuple)):
                for a in c[1:]:
                    if isinstance(a, str) and a not in names and a not in held and self._dir(a) is None and a != "table":
                        names.append(a)
        if names:
            for n, m in _motion(self.A, names, STILL_STEPS).items():
                if m is None:
                    continue
                c0, c1, dt = m
                d = float(np.linalg.norm(c1 - c0)) * 100
                if d > STILL_CM:
                    out.append({"check": ["still", n], "ok": False, "why": f"{n} moved {d:.1f} cm in {dt:.1f} s: still drifting"})
                    allok = False
        return allok, out
    U.evaluate = evaluate

    tgt0 = U._target
    def _target(self, obj, ref, relation, gap, xy):
        t = tgt0(self, obj, ref, relation, gap, xy)
        rel = str(relation).lower().replace(" ", "_")
        A = self.A
        A._mg_contact = rel in ("in", "into", "inside", "on", "onto", "on_top_of")
        if ref == "table" or t.get("ref") is None or not A._mg_contact:
            return t       # beside / near / table: the stock height (does not rely on gravity to hold the relation)
        o = A.cache.get(obj) or A.get(obj, refresh=False)
        half = (o["max"] - o["min"]) / 2 if o is not None else np.array([0.03, 0.03, 0.03])
        r = A.get(ref)
        rc = r["center"]
        if rel in ("in", "into", "inside"):
            t["rel"][2] = float(r["min"][2]) + 0.015 + float(half[2]) - float(rc[2])
        elif rel in ("on", "onto", "on_top_of"):
            t["rel"][2] = float(r["max"][2] - rc[2]) + float(half[2]) - 0.005    # press 5 mm into contact
        return t
    U._target = _target

    pp0 = adapter_guava.GuavaAdapter.place_plan
    def place_plan(self, obj, arm, target7, fp=None, pre_dist=0.1, dist=0.02, release=True, extra=None):
        contact = getattr(self, "_mg_contact", False)
        self._mg_contact = False
        return pp0(self, obj, arm, target7, fp, pre_dist, 0.0 if contact else dist, release, extra)
    adapter_guava.GuavaAdapter.place_plan = place_plan

    flags_mod._implausible = lambda o, size0: False

    ap0 = G._after_place
    def _after_place(self, r, obj, args, size0):
        ap0(self, r, obj, args, size0)
        ref = args.get("ref", "table")
        rel = str(args.get("relation", "near")).lower().replace(" ", "_")
        if r.get("code") != "OK" or not isinstance(ref, str) or ref == "table":
            return
        rel = {"into": "in", "inside": "in", "onto": "on", "on_top_of": "on"}.get(rel, rel)
        if rel not in ("in", "on"):
            return
        ok, res = self.evaluate([[rel, obj, ref]])
        r["after_release_check"] = res
        if not ok:
            r.update(code="NOT_SETTLED", ok=False,
                     why="released, but " + "; ".join(c["why"] for c in res if c.get("ok") is not True))
    G._after_place = _after_place

    desc0 = U.describe
    def describe(self, names):
        out = desc0(self, names)
        vis = [n for n in names if isinstance(out.get(n), dict) and out[n].get("visible") and "center" in out[n]]
        if vis:
            for n, m in _motion(self.A, vis, 10).items():
                if m is not None:
                    c0, c1, dt = m
                    out[n]["velocity_cm_s"] = [round((b - a) * 100 / dt, 1) for a, b in zip(self.pos(c0), self.pos(c1))]
        return out
    U.describe = describe

    sa0 = flags_mod.system_addendum
    flags_mod.system_addendum = lambda bench, fl: (sa0(bench, fl) or "\n") + ADDENDUM
