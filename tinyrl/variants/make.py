"""New training tasks from the scenes of the 72 LIBERO-90 training tasks. No simulator and no language model here.
  make.py make OUT      every candidate: OUT/bddl/*.bddl, OUT/layouts.json, OUT/cand.json, OUT/report.json (what was refused, and why)
  make.py final OUT     after check.py: number the candidates that passed 2000, 2001, ... in OUT/tasks.json (frozen: refuses to run twice)
A candidate = scene x layout (object positions) x goal x sentence. Success is LIBERO's own goal predicate, written into the BDDL file.
SIM_LIBERO = motormind/sim/libero (the folder the harness reads: libero_90 and the 20 LIBERO-PRO suites)."""
import collections, glob, itertools, json, os, random, re, shutil, sys
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, D + "/../branch"]
import branch as B

SIM = os.environ.get("SIM_LIBERO") or os.environ.get("TA_ROOT", ".") + "/libero/motormind/sim/libero"
FIRST, LAYOUTS, SINGLE, DOUBLE, NEXT = 2000, 14, 27, 18, 9      # first number; new layouts per scene; candidates per scene with one goal, with two goals; most of either that only ask for "next to"
W = lambda o, f, x: B.write(f"{o}/{f}", x)

# ---------------------------------------------------------------- names. The words of LIBERO-90's own sentences
NOUN = dict(akita_black_bowl="black bowl", white_bowl="white bowl", butter="butter", chocolate_pudding="chocolate pudding", ketchup="ketchup", alphabet_soup="alphabet soup", tomato_sauce="tomato sauce",
            milk="milk", orange_juice="orange juice", cream_cheese="cream cheese", new_salad_dressing="salad dressing", porcelain_mug="white mug", red_coffee_mug="red mug", white_yellow_mug="yellow and white mug",
            moka_pot="moka pot", chefmate_8_frypan="frying pan", wine_bottle="wine bottle", black_book="book", yellow_book="book", plate="plate", basket="basket", wooden_tray="tray", desk_caddy="caddy",
            wooden_cabinet="cabinet", white_cabinet="cabinet", flat_stove="stove", microwave="microwave", wine_rack="wine rack", wooden_two_layer_shelf="shelf")
# LIBERO-PRO's recoloured or resized copies are the same thing as the original when goals are compared (so are the two books, the two bowls called black, the two cabinets)
SAME = {**{c + "_" + x: x for c, x in [("red", "akita_black_bowl"), ("bigger", "akita_black_bowl"), ("yellow", "plate"), ("red", "basket"), ("bigger", "alphabet_soup"), ("red", "alphabet_soup"), ("green", "bbq_sauce"),
        ("green", "butter"), ("green", "chocolate_pudding"), ("red", "cream_cheese"), ("green", "ketchup"), ("blue", "ketchup"), ("red", "orange_juice"), ("red", "salad_dressing"), ("yellow", "tomato_sauce"), ("bigger", "milk"),
        ("yellow", "milk"), ("yellow", "moka_pot"), ("yellow", "desk_caddy")]}, "yellow_cabinet": "wooden_cabinet", "yellow_stove": "flat_stove", "brown_rack": "wine_rack", "wine_rack_stand": "wine_rack", "white_bottle": "wine_bottle",
        "white_porcelain_mug": "porcelain_mug", "black_bowl": "akita_black_bowl", "red_yellow_book": "yellow_book", "salad_dressing": "new_salad_dressing"}
WHICH = {("KITCHEN_SCENE10", "butter_1"): "at the front", ("KITCHEN_SCENE10", "butter_2"): "at the back", ("KITCHEN_SCENE2", "akita_black_bowl_1"): "at the front", ("KITCHEN_SCENE2", "akita_black_bowl_2"): "in the middle",
         ("KITCHEN_SCENE2", "akita_black_bowl_3"): "at the back", ("KITCHEN_SCENE8", "moka_pot_1"): "on the right", ("KITCHEN_SCENE8", "moka_pot_2"): "on the left", ("LIVING_ROOM_SCENE4", "akita_black_bowl_1"): "on the left",
         ("LIVING_ROOM_SCENE4", "akita_black_bowl_2"): "on the right", ("LIVING_ROOM_SCENE5", "plate_1"): "on the left", ("LIVING_ROOM_SCENE5", "plate_2"): "on the right", ("STUDY_SCENE4", "yellow_book_1"): "on the right",
         ("STUDY_SCENE4", "yellow_book_2"): "on the left", ("STUDY_SCENE4", "black_book_1"): "in the middle"}
# collision box around the body origin in the starting pose, metres (xlo, ylo, xhi, yhi), measured in LIBERO; drawers and the oven door open; the pan without the end of its handle, which is above other things
BOX = dict(akita_black_bowl=(-.054, -.054, .054, .054), white_bowl=(-.041, -.041, .041, .041), butter=(-.04, -.021, .04, .021), chocolate_pudding=(-.041, -.024, .041, .024), plate=(-.07, -.07, .07, .07), chefmate_8_frypan=(-.102, -.098, .104, .15),
           moka_pot=(-.042, -.092, .042, .058), wine_bottle=(-.023, -.023, .023, .023), ketchup=(-.02, -.03, .02, .03), porcelain_mug=(-.05, -.061, .05, .065), white_yellow_mug=(-.054, -.069, .054, .072), red_coffee_mug=(-.048, -.064, .048, .061),
           alphabet_soup=(-.032, -.035, .032, .029), cream_cheese=(-.042, -.023, .041, .022), tomato_sauce=(-.032, -.036, .033, .028), orange_juice=(-.027, -.027, .027, .027), milk=(-.027, -.028, .028, .027), new_salad_dressing=(-.019, -.028, .018, .026),
           black_book=(-.066, -.035, .046, .048), yellow_book=(-.051, -.029, .051, .026), basket=(-.08, -.085, .08, .087), wooden_tray=(-.157, -.08, .142, .089), wooden_cabinet=(-.133, -.113, .124, .267), white_cabinet=(-.124, -.268, .132, .113),
           flat_stove=(-.053, -.096, .246, .096), wine_rack=(-.136, -.131, .135, .125), microwave=(-.35, -.314, .174, .112), wooden_two_layer_shelf=(-.181, -.112, .172, .08), desk_caddy=(-.076, -.218, .077, .217))
AREA = dict(kitchen_table=(-.2, -.275, .125, .275), living_room_table=(-.25, -.3, .15, .3), study_table=(-.2, -.25, .2, .17))      # where LIBERO-90 itself puts the centres: seen by the camera, within reach
JIT, GAP = 0.02, 0.012                                     # start positions vary by +-JIT inside a layout; free space left between two boxes in the worst case
DIR = dict(right=(0, 1), left=(0, -1), front=(1, 0), behind=(-1, 0))      # as in LIBERO-90 (seen by the camera, which faces the robot)
FOOD = {"butter", "chocolate_pudding", "ketchup", "alphabet_soup", "tomato_sauce", "milk", "orange_juice"}; MUG = {"porcelain_mug", "red_coffee_mug", "white_yellow_mug"}; BOOK = {"black_book", "yellow_book"}; BOWL = {"akita_black_bowl", "white_bowl"}
NEXT_TO = FOOD | MUG | BOWL | {"plate", "basket", "wooden_tray", "cream_cheese", "new_salad_dressing"}      # "to the right of ..."
FITS = dict(plate=FOOD | MUG | BOWL, akita_black_bowl=FOOD | BOWL, white_bowl=FOOD, basket=FOOD | BOWL, wooden_tray=FOOD | BOWL | MUG, drawer=FOOD | BOWL | {"wine_bottle"}, cabinet_top=FOOD | BOWL | MUG | {"wine_bottle"}, stove=BOWL | MUG | {"moka_pot", "chefmate_8_frypan"},
            microwave=BOWL | MUG, microwave_top=BOWL | MUG, shelf=BOWL | BOOK | {"chefmate_8_frypan"}, caddy=BOOK | MUG, table=FOOD | MUG | BOWL | {"moka_pot", "wine_bottle"})      # worth trying; check.py decides


# ---------------------------------------------------------------- BDDL
def part(s, k):
    """text of the section (:k ...), brackets counted"""
    i = s.index("(:" + k) + 2 + len(k); n, j = 1, i
    while n: n += {"(": 1, ")": -1}.get(s[j], 0); j += 1
    return s[i:j - 1]


def names(s): return {n: m.group(2) for m in re.finditer(r"([\w\s]+?)\s+-\s+(\w+)", s) for n in m.group(1).split()}


def read(f):
    s = open(f, errors="replace").read().replace("\r\n", "\n"); R = {}
    for m in re.finditer(r"\((\w+)\s*\(:target (\w+)\)\s*(?:\(:ranges \(\s*\(([^()]*)\))?", part(s, "regions")): R[m.group(2) + "_" + m.group(1)] = (m.group(2), [float(x) for x in m.group(3).split()] if m.group(3) else None)
    P = lambda k: [tuple(x.split()) for x in re.findall(r"\(((?!And)[^()]+)\)", part(s, k))]
    return dict(text=s, language=" ".join(re.search(r"\(:language\s+(.*?)\)", s, re.S).group(1).split()), objects=names(part(s, "objects")), fixtures=names(part(s, "fixtures")), regions=R, init=P("init"), goal=P("goal"))


def kind(t, name):
    n = next((x for x in sorted({**t["objects"], **t["fixtures"]}, key=len, reverse=True) if name == x or name.startswith(x + "_")), None); c = {**t["objects"], **t["fixtures"]}[n]; return n, SAME.get(c, c), name[len(n) + 1:]


def goal_key(t, goal):
    """what is asked for, without the scene and without which of two equal objects: 'put a black bowl on a plate' is one goal everywhere"""
    K = set()
    for g in goal:
        p = g[0].lower(); a = kind(t, g[1])
        if len(g) == 2: K.add((p, NOUN.get(a[1], a[1]), a[2].replace("_region", ""))); continue
        b = kind(t, g[2]); r = b[2].replace("_contain_region", "").replace("contain_region", "").replace("_region", "").replace("_goal", "")
        if b[0] in t["fixtures"] and b[1].endswith("table"): r = re.sub(r"^(\w+?)(?:_\d+)?_(right|left|front|behind)$", lambda m: NOUN.get(SAME.get(m.group(1), m.group(1)), m.group(1)) + " " + m.group(2), r); b = (b[0], "table", r)
        K.add((p, NOUN.get(a[1], a[1]), NOUN.get(b[1], b[1]), r))
    into = {k[2:] for k in K if len(k) == 4 and k[0] == "in"}; return frozenset(k for k in K if not (k[0] == "open" and k[1:] in into))      # opening a drawer in order to put something inside is not a second goal


words = lambda s: re.sub(r"[^a-z0-9 ]", "", re.sub(r"[-_]", " ", s.lower())).split()
say_key = lambda s: " ".join(w for w in words(s) if w not in ("the", "a", "and", "it", "up"))      # 'pick the butter' = 'pick up butter'


def placing(t, moved=()):
    """centre of every object and fixture that starts on the table, by kind"""
    P = collections.defaultdict(list)
    for s in t["init"]:
        if s[0] == "On" and s[2] in t["regions"] and t["regions"][s[2]][1]: r = dict(moved).get(s[1]) or t["regions"][s[2]][1]; P[kind(t, s[1])[1]].append((round((r[0] + r[2]) / 2, 4), round((r[1] + r[3]) / 2, 4)))
    return {k: sorted(v) for k, v in P.items()}


def same_place(a, b, tol=0.03):
    """same kinds of things, each within TOL"""
    k = set(a) & set(b); return len(k) >= 2 and len(k) >= 0.6 * max(len(a), len(b)) and all(min(abs(x[0] - y[0]) + abs(x[1] - y[1]) for y in b[c]) <= tol for c in k for x in a[c])


# ---------------------------------------------------------------- what must not be repeated
def suite(): ns = {}; exec(open(os.environ.get("TASK_MAP") or glob.glob(SIM + "/../../../LIBERO/libero/libero/benchmark/libero_suite_task_map.py")[0]).read(), ns); return ns["libero_task_map"]["libero_90"]


def tests():
    """the 18 development tasks and all 200 LIBERO-PRO tasks (0-149 are the evaluation; 150-199 = libero_10, whose scenes come from LIBERO-90)"""
    M, T = suite(), []
    for i in sorted(B.dev_tasks()): t = read(f"{SIM}/bddl_files/libero_90/{M[i - 1000]}.bddl"); T.append(dict(t, src="dev", says=[t["language"], re.sub(r"^.*SCENE\d+_", "", M[i - 1000])]))
    for b in ("spatial", "object", "goal", "10"):
        for v in ("", "_lan", "_object", "_swap", "_task"):
            F = sorted(glob.glob(f"{SIM}/bddl_files/libero_{b}{v}/*.bddl")); assert len(F) == 10, (b, v, len(F))
            for f in F: t = read(f); T.append(dict(t, src="pro10" if b == "10" else "pro", says=[t["language"]] + ([os.path.basename(f)[:-5]] if not v else [])))
    for t in T: t["goal_key"] = goal_key(t, t["goal"]); t["place"] = placing(t)
    return T


class Refuse:
    def __init__(s): T = tests(); s.T = T; s.goal = {t["goal_key"]: t["src"] for t in T[::-1]}; s.say = {say_key(x): t["src"] for t in T[::-1] for x in t["says"]}
    def __call__(s, t, goal, say=None, place=None):
        k = goal_key(t, goal)
        if k in s.goal: return "same goal as " + s.goal[k]
        if any(g <= k for g in s.goal): return "contains a whole goal of " + next(v for g, v in s.goal.items() if g <= k)
        if say is not None and say_key(say) in s.say: return "same sentence as " + s.say[say_key(say)]
        if place is not None and any(x["src"] != "dev" and same_place(place, x["place"]) for x in s.T): return "same object positions as " + next(x["src"] for x in s.T if x["src"] != "dev" and same_place(place, x["place"]))


# ---------------------------------------------------------------- scenes and layouts
def scenes():
    """scene -> its training tasks. A scene that only development tasks use is left out"""
    M, S, dev = suite(), collections.OrderedDict(), collections.Counter()
    for i, n in enumerate(M):
        c = re.match(r"(.*SCENE\d+)_", n).group(1)
        if 1000 + i in B.dev_tasks(): dev[c] += 1; continue
        S.setdefault(c, []).append(dict(read(f"{SIM}/bddl_files/libero_90/{n}.bddl"), task=1000 + i, name=n))
    return S, dev


def box(c, p, j=0.0): b = BOX[c]; return (p[0] + b[0] - j, p[1] + b[1] - j, p[0] + b[2] + j, p[1] + b[3] + j)
def apart(a, b, g): return a[2] + g <= b[0] or b[2] + g <= a[0] or a[3] + g <= b[1] or b[3] + g <= a[1]


def guests(sc, t, seed, seen):
    """1-3 things from other training scenes (two layouts in three; never more than 6 loose things). Only kinds that a training task moves, and only words not yet used in this scene"""
    r = random.Random(f"{sc} guests {seed}"); have = {NOUN[c] for c in t["objects"].values()}; K = sorted(c for c in seen - {"chefmate_8_frypan", "yellow_book"} if NOUN[c] not in have); n = min(6 - len(t["objects"]), r.randint(1, 3))
    return {c + "_1": c for c in r.sample(K, n)} if seed % 3 and n > 0 else {}


def with_guests(t, G):
    """the scene with the extra things; their start regions are filled in by layout()"""
    tb = next(n for n, c in t["fixtures"].items() if c.endswith("table")); return dict(t, objects={**t["objects"], **G}, guests=G, regions={**t["regions"], **{f"{tb}_{n}_guest_region": (tb, [0, 0, 0, 0]) for n in G}}, init=t["init"] + [("On", n, f"{tb}_{n}_guest_region") for n in G])


def layout(sc, t, seed):
    """new centres for everything on the table that is not a fixture. Two equal objects keep their order (left / right, front / back), so 'the left bowl' stays true"""
    table = next(c for c in t["fixtures"].values() if c.endswith("table")); A = AREA[table]; r = random.Random(f"{sc} layout {seed}"); C = {n: {**t["objects"], **t["fixtures"]}[n] for n in (*t["objects"], *t["fixtures"])}
    P = {s[1]: ((q[0] + q[2]) / 2, (q[1] + q[3]) / 2) for s in t["init"] if s[0] == "On" and s[2] in t["regions"] and (q := t["regions"][s[2]][1])}
    fix = {n: p for n, p in P.items() if n in t["fixtures"]}; mov = sorted((n for n in P if n in t["objects"]), key=lambda n: -(BOX[C[n]][2] - BOX[C[n]][0]) * (BOX[C[n]][3] - BOX[C[n]][1]))
    twins = [(a, b, ax) for a, b in itertools.combinations(sorted(mov), 2) if (sc, a) in WHICH and (sc, b) in WHICH and WHICH[sc, a].split()[-1] != WHICH[sc, b].split()[-1] and NOUN[C[a]] == NOUN[C[b]] for ax in [0 if {"front", "back"} & {WHICH[sc, a].split()[-1], WHICH[sc, b].split()[-1]} else 1]]
    for _ in range(4000):
        Q = {}
        for n in mov:
            for _ in range(60):
                p = P[n] if C[n] in ("basket", "wooden_tray") and r.random() < 0.5 else (round(r.uniform(A[0], A[2]), 3), round(r.uniform(A[1], A[3]), 3)); b = box(C[n], p, JIT)
                if all(apart(b, box(C[f], q, 0.01), GAP) for f, q in fix.items()) and all(apart(b, box(C[m], q, JIT), GAP) for m, q in Q.items()): Q[n] = p; break
            else: break
        if len(Q) < len(mov) or any((Q[a][ax] - Q[b][ax]) * (P[a][ax] - P[b][ax]) <= 0 or abs(Q[a][ax] - Q[b][ax]) < 0.09 for a, b, ax in twins): continue
        old = [n for n in mov if n not in t.get("guests", ())]
        if sum(abs(Q[n][0] - P[n][0]) + abs(Q[n][1] - P[n][1]) > 0.08 for n in old) >= 0.6 * len(old): return {n: [p[0] - JIT, p[1] - JIT, p[0] + JIT, p[1] + JIT] for n, p in Q.items()}
    return None


# ---------------------------------------------------------------- goals. atom = dict(goal=[...], say=(object words, place words) or whole phrase, moves, uses)
def thing(sc, t, n): w = WHICH.get((sc, n)); return "the " + NOUN[t["objects"][n]] + (" " + w if w else "")


def atoms(sc, t, moved, seen):
    """single goals in one layout. seen = kinds that some training task moves"""
    A, O, F = [], t["objects"], t["fixtures"]; pos = {s[1]: ((q[0] + q[2]) / 2, (q[1] + q[3]) / 2) for s in t["init"] if s[0] == "On" and s[2] in t["regions"] and (q := moved.get(s[1]) or t["regions"][s[2]][1])}
    table = next(n for n, c in F.items() if c.endswith("table")); state = {s[1]: s[0] for s in t["init"] if s[0] in ("Open", "Close", "Turnon", "Turnoff")}
    M = [n for n, c in O.items() if c in seen]
    def add(p, n, target, say, need=None, uses=(), region=None): A.append(dict(goal=[(p, n, target)], obj=thing(sc, t, n), place=say, moves=n, uses=[target, *uses], need=need, region=region))
    for n in M:
        c = O[n]
        for m, k in O.items():
            if m == n: continue
            if k in ("plate", "akita_black_bowl", "white_bowl") and c in FITS[k]: add("On", n, m, "on " + thing(sc, t, m), uses=[m])
            if k in ("basket", "wooden_tray") and c in FITS[k]: add("In", n, m + "_contain_region", "in the " + NOUN[k], uses=[m])
            if k in NEXT_TO and c in FITS["table"] and m in pos:
                for d, v in DIR.items():
                    h = lambda k, s: s * BOX[k][(2 if s > 0 else 0) + (v[0] == 0)]; o = max(0.10, h(k, sum(v)) + h(c, -sum(v)) + 0.02)      # LIBERO-90 uses 0.10; more for big things, so that both fit side by side
                    q = (round(pos[m][0] + o * v[0], 3), round(pos[m][1] + o * v[1], 3)); a = AREA[F[table]]; bn = box(c, q, 0.0)
                    if not (a[0] - .03 <= q[0] <= a[2] + .03 and a[1] - .03 <= q[1] <= a[3] + .03): continue
                    if n in pos and all(abs(pos[n][i] - q[i]) < 0.05 + JIT + 0.012 for i in (0, 1)): continue      # it starts there already
                    if all(apart(bn, box({**O, **F}[x], y, 0.0 if x == m else JIT), 0.01) for x, y in pos.items() if x != n):
                        r = f"{m}_{d}_goal_region"; add("On", n, f"{table}_{r}", {"right": "to the right of ", "left": "to the left of ", "front": "in front of ", "behind": "behind "}[d] + thing(sc, t, m), uses=[m], region=(r, table, [q[0] - .05, q[1] - .05, q[0] + .05, q[1] + .05]))
        for f, k in F.items():
            if k.endswith("cabinet"):
                if c in FITS["cabinet_top"]: add("On", n, f + "_top_side", "on top of the cabinet", uses=[f])
                if c in FITS["drawer"]: [add("In", n, f"{f}_{x}_region", f"in the {x} drawer of the cabinet", need=None if state.get(f"{f}_{x}_region") == "Open" else ("Open", f"{f}_{x}_region"), uses=[f]) for x in ("top", "middle", "bottom")]
            if k == "flat_stove" and c in FITS["stove"]: add("On", n, f + "_cook_region", "on the stove", uses=[f])
            if k == "microwave":
                if c in FITS["microwave"]: add("In", n, f + "_heating_region", "in the microwave", need=None if state.get(f) == "Open" else ("Open", f), uses=[f])
                if c in FITS["microwave_top"]: add("On", n, f + "_top_side", "on top of the microwave", uses=[f])
            if k == "wooden_two_layer_shelf" and c in FITS["shelf"]: add("On", n, f + "_top_side", "on top of the shelf", uses=[f]); add("In", n, f + "_top_region", "on the cabinet shelf", uses=[f]); add("In", n, f + "_bottom_region", "under the cabinet shelf", uses=[f])
            if k == "desk_caddy" and c in FITS["caddy"]: [add("In", n, f"{f}_{x}_contain_region", f"in the {x} compartment of the caddy", uses=[f]) for x in ("left", "right", "front", "back")]
    for f, k in F.items():
        J = [(f"{f}_{x}_region", f"the {x} drawer of the cabinet") for x in ("top", "middle", "bottom")] if k.endswith("cabinet") else [(f, "the microwave")] if k == "microwave" else []
        for j, w in J: p = "Close" if state.get(j) == "Open" else "Open"; A.append(dict(goal=[(p, j)], phrase=f"{p.lower()} {w}", uses=[j, f], moves=None, need=None, region=None))
        if k == "flat_stove": p = "Turnoff" if state.get(f) == "Turnon" else "Turnon"; A.append(dict(goal=[(p, f)], phrase=f"turn {p[4:]} the stove", uses=[f], moves=None, need=None, region=None))
    return A


MANY = ("contain_region", "top_side", "top_region", "bottom_region", "middle_region")


def pairs(A):
    """two single goals that one arm can reach one after the other. Order = order of the sentence"""
    P, dr = [], lambda a: next((u for g in a["goal"] for u in g[1:] if re.search(r"cabinet_1_(top|middle|bottom)_region$", u)), None)
    for a, b in itertools.permutations(A, 2):
        if a["moves"] is None and b["moves"] is None and not dr(a) == dr(b): continue                          # two switches: no pick and place at all
        if a["moves"] and (a["moves"] == b["moves"] or a["moves"] in b["uses"]) or b["moves"] and b["moves"] in a["uses"]: continue      # the thing is needed elsewhere
        if a["moves"] and b["moves"]:
            if a["goal"][0][2] > b["goal"][0][2] or a["goal"][0][2] == b["goal"][0][2] and (a["moves"] > b["moves"] or not a["goal"][0][2].endswith(MANY) or "caddy" in a["goal"][0][2]): continue
        if dr(a) and dr(b) and dr(a) != dr(b): continue                                                        # an open drawer hides the one below
        g = a["goal"] + b["goal"]; j = [x for x in g if len(x) == 2]
        if a["need"] and b["need"] and a["need"] != b["need"]: continue
        if j and any(x[0] == "Open" and a["need"] == x or x[0] == "Open" and b["need"] == x for x in j): continue      # opening it is already part of putting something inside
        if any(x[0] == "Close" for x in j) and a["moves"] is None and b["moves"] and dr(b) == dr(a): continue           # close it, then put something inside
        if len(j) == 1 and j[0][0] == "Open" and "microwave" in j[0][1] and not (a["need"] or b["need"]): continue      # the open door sweeps over the table
        P.append((a, b))
    return P


VERB = ["put {o} {p}", "place {o} {p}", "move {o} so that it is {p}", "pick up {o} and put it {p}", "take {o} and set it down {p}"]
JOIN = ["{a} and {b}", "{a}, then {b}", "first {a}, then {b}", "{a} and after that {b}"]


def opener(a): return a["need"] and ("microwave" if "microwave" in a["need"][1] else re.search(r"_(top|middle|bottom)_region", a["need"][1]).group(1) + " drawer of the cabinet")


def sentence(A, r):
    v = r.choice(VERB); S = []
    if len(A) == 2 and A[0]["moves"] and A[1]["moves"] and A[0]["place"] == A[1]["place"]:      # both into the same place
        o = f"both {A[0]['obj']} and {A[1]['obj']}"; w = opener(A[0]); return f"open the {w} and put {o} in it" if w else r.choice(["put", "place"]) + f" {o} {A[0]['place']}"
    for a in A:
        if not a["moves"]: S.append(a["phrase"]); continue
        x = v.format(o=a["obj"], p=a["place"]); S.append(x if not a["need"] else f"open the {opener(a)} and " + (v if v[:2] in ("pu", "pl") else VERB[0]).format(o=a["obj"], p="in it"))
    return S[0] if len(S) == 1 else r.choice(JOIN).format(a=S[0], b=S[1])


def write_bddl(t, f, say, goal, moved, regions):
    s = t["text"]; assert s.count(re.search(r"\(:language\s+.*?\)", s, re.S).group(0)) == 1
    s = re.sub(r"\(:language\s+.*?\)", lambda m: f"(:language {say})", s, count=1, flags=re.S); start = {x[1]: x[2] for x in t["init"] if x[0] == "On"}
    for n, q in moved.items():
        if n in t.get("guests", ()): regions = regions + [(f"{n}_guest_region", start[n][:-len(f"_{n}_guest_region")], q)]; continue
        tg, _ = t["regions"][start[n]]; pat = r"(\(%s\s*\(:target %s\)\s*\(:ranges \(\s*\()([^()]*)(\))" % (re.escape(start[n][len(tg) + 1:]), re.escape(tg)); assert len(re.findall(pat, s)) == 1, (n, start[n])
        s = re.sub(pat, lambda m: m.group(1) + " ".join(f"{x:.4f}" for x in q) + m.group(3), s)
    new = "".join(f"\n      ({r}\n          (:target {tb})\n          (:ranges (\n              ({' '.join(f'{x:.4f}' for x in q)})\n            )\n          )\n          (:yaw_rotation (\n              (0.0 0.0)\n            )\n          )\n      )" for r, tb, q in regions)
    s = s.replace("(:regions", "(:regions" + new, 1).replace("(:objects", "(:objects" + "".join(f"\n    {n} - {c}" for n, c in t.get("guests", {}).items()), 1).replace("(:init", "(:init" + "".join(f"\n    (On {n} {start[n]})" for n in t.get("guests", ())), 1)
    O = list(dict.fromkeys(x for g in goal for x in [kind(t, g[1])[0]] + ([kind(t, g[2])[0]] if len(g) == 3 else [])))
    s = re.sub(r"\(:obj_of_interest.*?\)", lambda m: "(:obj_of_interest\n" + "".join(f"    {o}\n" for o in O) + "  )", s, flags=re.S)
    s = s[:s.rindex("(:goal")] + "(:goal\n    (And " + " ".join("(" + " ".join(g) + ")" for g in goal) + ")\n  )\n\n)\n"; os.makedirs(os.path.dirname(f), exist_ok=True); open(f, "w").write(s)


# ---------------------------------------------------------------- commands
def make(out):
    if os.path.exists(out + "/tasks.json"): sys.exit("tasks.json exists: the set is frozen, use a new folder")
    if os.path.isdir(out + "/bddl"): shutil.rmtree(out + "/bddl")
    S, dev = scenes(); no = Refuse(); why = collections.Counter(); seen = {t["objects"][kind(t, g[1])[0]] for T in S.values() for t in T for g in t["goal"] if len(g) == 3}; L, C, table, used = {}, [], [], collections.Counter()
    skipped = sorted(set(dev) - set(S)); own = {(sc, goal_key(t, t["goal"])) for sc, T in S.items() for t in T}; trained = {k for _, k in own}
    for sc, T in S.items():
        t = T[0]; assert all(x["init"] == t["init"] and x["objects"] == t["objects"] and {k: v for k, v in x["regions"].items()} == t["regions"] for x in T), sc; r = random.Random("variants " + sc); lay = []
        same = [x for x in no.T if x["src"] != "dev" and same_place(placing(t), x["place"])]
        if same: why["layout: original positions are used by " + same[0]["src"]] += 1
        else: lay.append((sc + "_L0", {}, t))
        for k in range(1, 400):
            if len(lay) >= LAYOUTS + (not same): break
            u = with_guests(t, guests(sc, t, k, seen)); q = layout(sc, u, k)
            if q is None: why["layout: no free arrangement found"] += 1; continue
            p = placing(u, q)
            if any(x["src"] != "dev" and same_place(p, x["place"]) for x in no.T): why["layout: same object positions as LIBERO-PRO"] += 1; continue
            if any(same_place(p, placing(v, m), 0.05) for _, m, v in lay): why["layout: too close to another layout"] += 1; continue
            lay.append((f"{sc}_L{k}", q, u))
        G = collections.defaultdict(list)                      # goal -> the layouts where it is possible
        for ln, q, u in lay:
            L[ln] = dict(scene=sc, moved=q, guests=u.get("guests", {}), task=t["task"], name=t["name"]); A = atoms(sc, u, q, seen)
            for x in [(a,) for a in A] + pairs(A): G[tuple(sum((a["goal"] for a in x), []))].append((ln, q, u, x))
        one, two = [], []
        for g in sorted(G):
            n = no(G[g][0][2], list(g))
            if n: why["goal: " + n] += 1; continue
            (one if len(G[g][0][3]) == 1 else two).append(g)
        r.shuffle(one); r.shuffle(two); near = lambda g: "_goal_region" in g[0][-1]; KEY = {g: goal_key(G[g][0][2], g) for g in one + two}; taken = collections.Counter(); m = collections.Counter()
        for pool, want in ((one, SINGLE), (two, DOUBLE)):
            for _ in range(want):                              # always the goal whose parts were used least so far; the same goal again only in another layout
                P = [g for g in pool if taken[g] < min(3, len({y[0] for y in G[g]})) and not (all(near((a,)) for a in g) and m["near", len(g)] >= NEXT)]
                if not P: break
                g = min(P, key=lambda g: (used[KEY[g]] > 0 and pool is two, sum(used[k] for k in KEY[g]) / len(KEY[g]) + 0.5 * sum(near((a,)) for a in g) + sum(m[a[1]] for a in g) / 4)); Y = sorted({y[0]: y for y in G[g]}.items()); random.Random(f"{g}").shuffle(Y); ln, q, u, x = Y[taken[g]][1]; taken[g] += 1
                goal = list(dict.fromkeys(a["need"] for a in x if a["need"])) + sum((a["goal"] for a in x), [])
                for k in range(40):
                    say = sentence(x, random.Random(f"{ln} {g} {k}")); n = no(u, goal, say)
                    if not n: break
                else: why["sentence: " + n] += 1; continue
                f = f"{ln}_{len(C):04d}"; write_bddl(u, f"{out}/bddl/{f}.bddl", say, goal, q, [a["region"] for a in x if a["region"]]); v = read(f"{out}/bddl/{f}.bddl"); n = no(v, v["goal"], v["language"], placing(v)); assert not n and v["goal"] == goal and placing(v) == placing(u, q), (f, n)
                used[KEY[g]] += 1; used.update(KEY[g]); m.update(a[1] for a in g); m["near", len(g)] += all(near((a,)) for a in g); m[len(x)] += 1
                C.append(dict(id=f, scene=sc, layout=ln, goal=goal, language=say, goals=len(x), key=sorted(map(list, KEY[g])), new_goal=KEY[g] not in trained, dev_scene=dev[sc], moves=[a["moves"] for a in x if a["moves"]], guests=len(u.get("guests", {}))))
        table.append((sc, len(T), dev[sc], len(lay), len(one), len(two), m[1], m[2]))
    json_c = dict(refused=dict(why.most_common()), scenes_left_out=skipped, possible=dict(single=sum(x[4] for x in table), pairs=sum(x[5] for x in table)), candidates=len(C), in_dev_scenes=sum(c["dev_scene"] > 0 for c in C))
    W(out, "layouts.json", L); W(out, "cand.json", C); W(out, "report.json", json_c)
    print("scene               train dev layouts | possible: single pairs | taken: single pairs"); [print(f"{x[0]:20s}{x[1]:4d}{x[2]:4d}{x[3]:7d}{x[4]:18d}{x[5]:7d}{x[6]:15d}{x[7]:6d}") for x in table]; show(json_c, C)


def show(rep, C):
    print("left out scenes (development tasks only):", rep["scenes_left_out"]); [print(f"  refused {v:6d}  {k}") for k, v in rep["refused"].items()]
    k = collections.Counter(json.dumps(c["key"]) for c in C); print(len(C), "tasks,", len(k), "different goals,", sum(json.loads(x) and any(json.dumps(c["key"]) == x and c["new_goal"] for c in C) for x in k), "of them not asked by any training task;", len({c["layout"] for c in C}), "layouts; two goals:", sum(c["goals"] == 2 for c in C))
    print("kinds of single goals asked for:", dict(collections.Counter(("next to" if len(g) == 3 and "_goal_region" in g[2] else g[0]) for c in C for g in c["goal"]).most_common()), "; with things from another scene:", sum(c["guests"] > 0 for c in C))
    print("in a scene that a development task also uses:", sum(c["dev_scene"] > 0 for c in C), "of", len(C))


def final(out):
    if os.path.exists(out + "/tasks.json"): sys.exit("tasks.json exists: the numbers stay as they are")
    C, R, rep = B.J(out + "/cand.json"), B.J(out + "/check.json"), B.J(out + "/report.json"); K = [c for c in C if R["cand"].get(c["id"]) == "ok"]; bad = collections.Counter(R["cand"].get(c["id"], "not checked") for c in C if c not in K); no = Refuse()
    for i, c in enumerate(K): c["number"] = FIRST + i; n = no(t := read(f"{out}/bddl/{c['id']}.bddl"), t["goal"], t["language"], placing(t)); assert not n and t["language"] == c["language"], (c["id"], n)
    W(out, "tasks.json", K); [print(f"  dropped {v:5d}  {k}") for k, v in bad.most_common()]; show(rep, K); print("numbers", FIRST, "-", FIRST + len(K) - 1)


if __name__ == "__main__": dict(make=make, final=final)[sys.argv[1]](*sys.argv[2:])
