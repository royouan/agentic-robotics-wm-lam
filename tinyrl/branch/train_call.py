"""train.py (one GRPO update) + an auxiliary loss on tool calls whose success rate was measured by branching. Same options as train.py, plus
  --arm G|C|S|Q --alpha_cf A --calls OUT/calls.jsonl     (or ARM, ALPHA, CALLS in the environment, so that loop.py can start it as train.py)
Every arm: LoRA, optimiser, batches and clipped loss of train.py on the episodes of --groups, all generated tokens. The arms differ in one number c per measured call (coefs):
  G  no measured calls                               C  w * A_CF, A_CF = success rate - mean success rate of the other calls at that point
  S  w * success rate: successful branches imitated  Q  q = w * exp(Q / 0.25) / Z, Q = success rate pulled to the mean of the point by 4 tries
w = share of the policy's own draws that gave this call (a call it never drew counts as one draw). No standardisation.
Auxiliary loss: the same clipped ratio loss with c as the advantage, only on the tokens of the tool name and arguments, averaged over these tokens, then alpha_cf * sum over calls / points.
Measured calls never enter the GRPO batch."""
import argparse, collections, itertools, json, math, os, random, re, time
from concurrent.futures import ThreadPoolExecutor
import torch, torch.distributed as dist
from PIL import Image
# ---------------------------------------------------------------- measured calls
def call_tokens(out, tok):
    """indices of the output tokens that carry the executed tool name and arguments, and the call; None if the reply has no JSON call after its reasoning"""
    E = tok.convert_tokens_to_ids("</think>")
    if E not in out: return None
    k = len(out) - out[::-1].index(E); at = [len(tok.decode(out[k:i])) for i in range(k, len(out) + 1)]      # characters before each token
    for i in range(len(at) - 2, -1, -1): at[i] = min(at[i], at[i + 1])                                       # a character split over tokens decodes longer at first
    t = tok.decode(out[k:]); m = re.search(r"<tool_call>(.*?)</tool_call>", t, re.S); D = json.JSONDecoder(); S = []
    if not m: return None
    try: v = D.raw_decode(m[1].strip())[0]; want = (v["name"], v.get("arguments", {}) or {})
    except (ValueError, KeyError, TypeError): return None
    p = m.start(1)
    for key in ("name", "arguments"):
        x = re.compile(rf'"{key}"\s*:\s*').search(t, p, m.end(1))
        if not x: continue                          # a call without arguments
        y, p = D.raw_decode(t, x.end()); S.append((x.end() + (key == "name"), p - (key == "name"), y))      # the name without its quotes
    if not S or S[0][2] != want[0] or (S[1][2] or {} if len(S) > 1 else {}) != want[1]: return None        # keys in another order
    return [k + i for i in range(len(at) - 1) if any(at[i] < b and at[i + 1] > a for a, b, _ in S)], dict(name=want[0], arguments=want[1])
def coefs(arm, X, tau=0.25):
    """X: (successes, tries, own draws) of the calls at one point -> c of every call"""
    n = [max(1, d) for _, _, d in X]; w = [x / sum(n) for x in n]; p = [s / t for s, t, _ in X]
    if arm == "S": return [a * b for a, b in zip(w, p)]
    if arm == "C": return [a * max(-1.0, min(1.0, b - (sum(p) - b) / (len(p) - 1))) for a, b in zip(w, p)]
    m = sum(s for s, _, _ in X) / sum(t for _, t, _ in X); q = [a * math.exp((s + 4 * m) / (t + 4) / tau) for a, (s, t, _) in zip(w, X)]; return [x / sum(q) for x in q]
def measured(f, arm, tok, stage="AB"):
    """[[(dir, record, c, call token indices), ...], ...] one list per decision point with at least two measured calls"""
    g = collections.defaultdict(list); P = []; no = 0
    for r in map(json.loads, open(f)):
        s, t = r["B"] if stage == "B" else (r["successes"], r["tries"])
        if t: g[r["point"]].append((s, t, r["sampled"] + r["recorded"], r))
    for k in sorted(g):
        if len(g[k]) < 2: continue
        L = []
        for c, (_, _, _, r) in zip(coefs(arm, [x[:3] for x in g[k]]), g[k]):
            if not r["tokens"]: no += 1; continue
            d, i = r["tokens"]; x = json.loads(open(d + "/rec.jsonl").readlines()[i]); y = call_tokens(x["out"], tok)
            if y is None: no += 1; continue
            assert y[1] == dict(name=r["call"]["name"], arguments=r["call"].get("arguments") or {}), f"{k}: the recorded tokens are another call"
            if c: L.append((d, x, c, y[0]))
        P.append(L)
    return P, no
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups"); ap.add_argument("--out"); ap.add_argument("--adapter"); ap.add_argument("--base", default="weights/4b")
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--steps", type=int, default=2); ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--rank", type=int, default=16); ap.add_argument("--alpha", type=int, default=32); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_groups", type=int, default=0); ap.add_argument("--post", type=int, default=1); ap.add_argument("--ckpt", type=int, default=1)
    ap.add_argument("--arm", choices="GCSQ", default=os.environ.get("ARM", "G")); ap.add_argument("--alpha_cf", type=float, default=float(os.environ.get("ALPHA", 0))); ap.add_argument("--calls", default=os.environ.get("CALLS")); ap.add_argument("--stage", choices=("AB", "B"), default=os.environ.get("STAGE", "AB"), help="tries that count; B = only the ones made after the calls were selected"); a = ap.parse_args()
    assert a.arm == "G" or a.calls, "--calls is missing"
    dist.init_process_group("gloo"); R, W = dist.get_rank(), dist.get_world_size(); cuda = torch.cuda.is_available(); dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]) % torch.cuda.device_count()) if cuda else torch.device("cpu"); dt = torch.bfloat16 if cuda else torch.float32   # several ranks may share a GPU; torch.cuda.set_device(dev)
    say = lambda *x: print(*x, flush=True) if R == 0 else None
    t0 = time.time()
    # ---------------------------------------------------------------- data
    DONE = ("model_done", "done_after_rejections")
    def reward(d):
        r = json.load(open(d + "/result.json"))
        return None if r.get("infra_error") else float(bool(r["success"]) and r["end_reason"] in DONE)
    G = json.load(open(a.groups)); kept, info = [], dict(groups=len(G), dropped=0, mixed=0, all_ok=0, all_fail=0, reward=[])
    for g in G:
        try: rs = [reward(d) for d in g]
        except FileNotFoundError: rs = [None]
        if None in rs: info["dropped"] += 1; continue
        info["reward"].append(sum(rs) / len(rs)); s = sum(rs)
        if s == 0 or s == len(rs): info["all_fail" if s == 0 else "all_ok"] += 1; continue
        info["mixed"] += 1; m = s / len(rs); sd = (sum((x - m) ** 2 for x in rs) / (len(rs) - 1)) ** 0.5
        kept.append([(d, (x - m) / (sd + 1e-6)) for d, x in zip(g, rs)])
    info["reward"] = sum(info["reward"]) / max(1, len(info["reward"]))
    random.Random(a.seed).shuffle(kept)
    if a.max_groups: kept = kept[:a.max_groups]
    steps = min(a.steps, len(kept)); batches = [kept[i::steps] for i in range(steps)]
    rows = []                                           # (step, dir, record, advantage, weight per token)
    for b, gs in enumerate(batches):
        n = sum(len(g) for g in gs)
        for g in gs:
            for d, adv in g:
                rec = [json.loads(l) for l in open(d + "/rec.jsonl")]; rec = [r for r in rec if r["out"]]; T = sum(len(r["out"]) for r in rec)
                rows += [(b, d, r, adv, 1.0 / T / n) for r in rec]
    say("data", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()}, "rows", len(rows), "tokens", sum(len(r[2]["prompt"]) + len(r[2]["out"]) for r in rows))
    N = len(rows); bad = [d for _, d, *_ in rows if os.path.exists(d + "/job.json")]; assert not bad, f"branch simulations in the GRPO batch: {bad[:3]}"
    if a.arm != "G" and a.alpha_cf:                     # rows N, N+1, ...: measured calls, the weight is a vector that is 0 outside the call
        from transformers import AutoTokenizer
        Q, no = measured(a.calls, a.arm, AutoTokenizer.from_pretrained(a.base), a.stage); random.Random(a.seed).shuffle(Q)
        for b in range(steps):
            for L in Q[b::steps]:
                for d, r, c, ix in L: w = torch.zeros(len(r["out"])); w[ix] = a.alpha_cf / len(ix) / len(Q[b::steps]); rows.append((b, d, r, c, w.to(dev)))
        info["aux"] = dict(arm=a.arm, alpha=a.alpha_cf, points=len(Q), calls=len(rows) - N, up=sum(r[3] > 0 for r in rows[N:]), down=sum(r[3] < 0 for r in rows[N:]), without_tokens=no, mean_abs_c=sum(abs(r[3]) for r in rows[N:]) / max(1, len(rows) - N)); say("measured calls", info["aux"])
    def mine(b, aux=False):                             # longest first, dealt round-robin
        x = sorted((i for i, r in enumerate(rows) if r[0] == b and (i >= N) == aux), key=lambda i: -len(rows[i][2]["prompt"]) - 4 * len(rows[i][2]["out"])); return x[R::W]
    # ---------------------------------------------------------------- model
    from transformers import AutoImageProcessor, Qwen3_5ForConditionalGeneration
    from peft import LoraConfig, PeftModel, get_peft_model
    ip = AutoImageProcessor.from_pretrained(a.base)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(a.base, dtype=dt, attn_implementation="sdpa").to(dev)
    IMG = base.config.image_token_id
    if a.adapter:
        import peft.utils.save_and_load as psl; from safetensors.torch import load_file
        psl._maybe_shard_state_dict_for_tp = lambda *x, **k: None      # tensor-parallel only (not used here); its import does not match this transformers version
        model = PeftModel.from_pretrained(base, a.adapter, is_trainable=True)
        f = load_file(a.adapter + "/adapter_model.safetensors"); m = psl.get_peft_model_state_dict(model)
        assert f.keys() == m.keys() and all(torch.equal(f[k].float(), m[k].float().cpu()) for k in f), "adapter weights not loaded exactly"
        assert sum(p.requires_grad for p in model.parameters()) == len(f); say("adapter loaded exactly:", len(f), "tensors")
    else:
        torch.manual_seed(a.seed)
        model = get_peft_model(base, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0, bias="none",
            target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.(gate|up|down)_proj)"))
    P = [p for p in model.parameters() if p.requires_grad]
    for p in P: p.data = p.data.float()
    say("trainable %.1fM" % (sum(p.numel() for p in P) / 1e6), "tensors", len(P), "load %.0fs" % (time.time() - t0))
    model.enable_input_require_grads(); model.train()
    if a.ckpt: base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})   # off runs out of memory on long rows (143 GB)
    opt = torch.optim.AdamW(P, lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    if a.adapter and os.path.exists(a.adapter + "/opt.pt"):
        opt.load_state_dict(torch.load(a.adapter + "/opt.pt", map_location=dev)); [g.update(lr=a.lr) for g in opt.param_groups]
    def images(i):                                      # CPU part, run ahead in threads
        _, d, r, _, _ = rows[i]
        if not r["images"]: return None
        im = ip(images=[Image.open(f"{d}/rec_img/{n}").convert("RGB") for n in r["images"]], return_tensors="pt")
        assert int(im["image_grid_thw"].prod(-1).sum()) // 4 == r["prompt"].count(IMG), "image tokens differ from the recorded prompt"
        return im["pixel_values"].to(dt), im["image_grid_thw"]
    def ahead(idx, n=8):
        with ThreadPoolExecutor(n) as ex:
            q = collections.deque(); it = iter(idx)
            for i in itertools.islice(it, 2 * n): q.append((i, ex.submit(images, i)))
            while q:
                i, f = q.popleft(); yield i, f.result()
                for k in itertools.islice(it, 1): q.append((k, ex.submit(images, k)))
    def logp(i, im):
        r = rows[i][2]; p, o = r["prompt"], r["out"]; ids = torch.tensor([p + o], device=dev)
        kw = {} if im is None else dict(pixel_values=im[0].to(dev), image_grid_thw=im[1].to(dev), mm_token_type_ids=(ids == IMG).int())
        lg = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=torch.arange(len(p) - 1, len(p) + len(o) - 1, device=dev), **kw).logits[0].float()
        return torch.log_softmax(lg, -1).gather(1, ids[0, len(p):, None])[:, 0]
    def allsum(*x):
        t = torch.tensor(x, dtype=torch.float64); dist.all_reduce(t); return t.tolist()
    # ---------------------------------------------------------------- 1) log-probabilities before the update, compared with the ones vLLM recorded
    old = {}; st = [0.0] * 5
    def compare(i):
        v = torch.tensor(rows[i][2]["logp"], device=dev); x = old[i] - v
        for k, y in enumerate((len(x), x.sum().item(), x.abs().sum().item(), (x.abs() > 0.5).sum().item(), v.sum().item())): st[k] += y
    with torch.no_grad():
        for b in range(1, steps):                       # rows of step 0 are evaluated at the old policy during step 0 itself (ratio exactly 1)
            for i, im in ahead(mine(b)): old[i] = logp(i, im); compare(i)
            for i, im in ahead(mine(b, True)): old[i] = logp(i, im)
    say("old log-probs %.0fs" % (time.time() - t0))
    # ---------------------------------------------------------------- 2) updates
    info["steps"] = []
    for b in range(steps):
        opt.zero_grad(); L = cl = nt = kl = 0.0
        def flat():
            for p in P:
                if p.grad is None: p.grad = torch.zeros_like(p)
            v = torch.cat([p.grad.flatten() for p in P]).cpu(); dist.all_reduce(v); return v
        X = 0.0; g0 = None
        for aux in (False, True):
            if aux and N < len(rows): g0 = flat()       # the GRPO part alone, to report its size
            for i, im in ahead(mine(b, aux)):
                lp = logp(i, im)
                if b == 0:
                    old[i] = lp.detach()
                    if not aux: compare(i)
                rt = torch.exp(lp - old[i]); adv, w = rows[i][3], rows[i][4]
                loss = -(torch.minimum(rt * adv, rt.clamp(1 - a.clip, 1 + a.clip) * adv) * w).sum(); loss.backward()
                with torch.no_grad():
                    if aux: X += loss.item()
                    else: L += loss.item(); cl += ((rt - 1).abs() > a.clip).sum().item(); nt += len(lp); kl += ((rt - 1) - (lp - old[i])).sum().item()
        v = flat(); g1 = None if g0 is None else (g0.norm().item(), (v - g0).norm().item()); v = v.to(dev); k = 0
        for p in P: p.grad.copy_(v[k:k + p.numel()].view_as(p)); k += p.numel()
        gn = torch.nn.utils.clip_grad_norm_(P, 1.0).item(); opt.step(); L, cl, nt, kl = allsum(L, cl, nt, kl)
        info["steps"].append(dict(loss=L, grad_norm=gn, clipped=cl / nt, kl=kl / nt)); X, = allsum(X)
        if g1: info["steps"][-1].update(aux_loss=X, grad_grpo=g1[0], grad_aux=g1[1])
        say("step", b, info["steps"][-1], "%.0fs" % (time.time() - t0))
    n, s, ab, big, v = allsum(*st); info["mismatch"] = dict(tokens=int(n), mean=s / n, mean_abs=ab / n, frac_gt_half=big / n, mean_logp=v / n)
    say("trainer vs vLLM log-prob", {k: round(x, 5) for k, x in info["mismatch"].items()})
    # ---------------------------------------------------------------- 3) how far the policy moved, and whether in the right direction
    if a.post:
        st = [0.0] * 6
        with torch.no_grad():
            for b in range(steps):
                for i, im in ahead(mine(b)[::4]):
                    x = logp(i, im) - old[i]; k = 2 if rows[i][3] > 0 else 4
                    st[0] += len(x); st[1] += (torch.exp(x) - 1 - x).sum().item(); st[k] += x.sum().item(); st[k + 1] += len(x)
        n, kl, u, nu, f, nf = allsum(*st); info["post"] = dict(kl=kl / n, dlogp_success=u / max(nu, 1), dlogp_fail=f / max(nf, 1)); say("after update", info["post"])
        if N < len(rows):                               # did the measured calls move in the intended direction?
            st = [0.0] * 4
            with torch.no_grad():
                for b in range(steps):
                    for i, im in ahead(mine(b, True)): x = (logp(i, im) - old[i])[rows[i][4] > 0]; k = 0 if rows[i][3] > 0 else 2; st[k] += x.sum().item(); st[k + 1] += len(x)
            u, nu, f, nf = allsum(*st); info["post"].update(dlogp_call_up=u / max(nu, 1), dlogp_call_down=f / max(nf, 1)); say("measured calls after update", dict(up=u / max(nu, 1), down=f / max(nf, 1)))
    if R == 0 and a.out:
        model.save_pretrained(a.out); torch.save(opt.state_dict(), a.out + "/opt.pt"); info.update(lr=a.lr, seconds=time.time() - t0, peak_gb=torch.cuda.max_memory_allocated() / 2**30)
        json.dump(info, open(a.out + "/info.json", "w"), indent=1); say("saved", a.out, "%.0fs peak %.0fGB" % (info["seconds"], info["peak_gb"]))
    dist.barrier(); dist.destroy_process_group()
if __name__ == "__main__": main()
