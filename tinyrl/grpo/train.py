"""One GRPO update of a LoRA adapter on recorded episodes. torchrun --nproc_per_node 4 train.py --groups groups.json --out DIR [--adapter PREV] [--lr ..] [--steps 2]
groups.json: [[episode_dir, ... x8], ...]. Reward = official strict success. One recorded model call = one row; every row of an episode shares its advantage.
Loss: clipped policy gradient on the generated tokens only, averaged over tokens within an episode, then over episodes. No KL, no entropy, no shaping."""
import argparse, collections, itertools, json, os, random, time
from concurrent.futures import ThreadPoolExecutor
import torch, torch.distributed as dist
from PIL import Image
ap = argparse.ArgumentParser()
ap.add_argument("--groups"); ap.add_argument("--out"); ap.add_argument("--adapter"); ap.add_argument("--base", default="weights/4b")
ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--steps", type=int, default=2); ap.add_argument("--clip", type=float, default=0.2)
ap.add_argument("--rank", type=int, default=16); ap.add_argument("--alpha", type=int, default=32); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--max_groups", type=int, default=0); ap.add_argument("--post", type=int, default=1); ap.add_argument("--ckpt", type=int, default=1); a = ap.parse_args()
dist.init_process_group("gloo"); R, W = dist.get_rank(), dist.get_world_size(); dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]) % torch.cuda.device_count())   # several ranks may share a GPU; torch.cuda.set_device(dev)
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
def mine(b):                                        # longest first, dealt round-robin
    x = sorted((i for i, r in enumerate(rows) if r[0] == b), key=lambda i: -len(rows[i][2]["prompt"]) - 4 * len(rows[i][2]["out"])); return x[R::W]
# ---------------------------------------------------------------- model
from transformers import AutoImageProcessor, Qwen3_5ForConditionalGeneration
from peft import LoraConfig, PeftModel, get_peft_model
ip = AutoImageProcessor.from_pretrained(a.base)
base = Qwen3_5ForConditionalGeneration.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev)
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
    return im["pixel_values"].to(torch.bfloat16), im["image_grid_thw"]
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
say("old log-probs %.0fs" % (time.time() - t0))
# ---------------------------------------------------------------- 2) updates
info["steps"] = []
for b in range(steps):
    opt.zero_grad(); L = cl = nt = kl = 0.0
    for i, im in ahead(mine(b)):
        lp = logp(i, im)
        if b == 0: old[i] = lp.detach(); compare(i)
        rt = torch.exp(lp - old[i]); adv, w = rows[i][3], rows[i][4]
        loss = -(torch.minimum(rt * adv, rt.clamp(1 - a.clip, 1 + a.clip) * adv) * w).sum(); loss.backward()
        with torch.no_grad(): L += loss.item(); cl += ((rt - 1).abs() > a.clip).sum().item(); nt += len(lp); kl += ((rt - 1) - (lp - old[i])).sum().item()
    for p in P:
        if p.grad is None: p.grad = torch.zeros_like(p)
    v = torch.cat([p.grad.flatten() for p in P]).cpu(); dist.all_reduce(v); v = v.to(dev); k = 0
    for p in P: p.grad.copy_(v[k:k + p.numel()].view_as(p)); k += p.numel()
    gn = torch.nn.utils.clip_grad_norm_(P, 1.0).item(); opt.step(); L, cl, nt, kl = allsum(L, cl, nt, kl)
    info["steps"].append(dict(loss=L, grad_norm=gn, clipped=cl / nt, kl=kl / nt)); say("step", b, info["steps"][-1], "%.0fs" % (time.time() - t0))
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
if R == 0 and a.out:
    model.save_pretrained(a.out); torch.save(opt.state_dict(), a.out + "/opt.pt"); info.update(lr=a.lr, seconds=time.time() - t0, peak_gb=torch.cuda.max_memory_allocated() / 2**30)
    json.dump(info, open(a.out + "/info.json", "w"), indent=1); say("saved", a.out, "%.0fs peak %.0fGB" % (info["seconds"], info["peak_gb"]))
dist.barrier(); dist.destroy_process_group()
