"""Self-distillation: LoRA fine-tuning on the model's own successful episodes. usage: train_sft.py --groups G.json --base DIR --out DIR [--per 3 --epochs 2 --bs 8 --lr 3e-4]
Same rows, tokens and LoRA targets as train.py; loss = -log p of the generated tokens, averaged within an episode, then over episodes. One GPU.
Before training it compares log-probs with the ones vLLM recorded for the ORIGINAL model: a repeated model with G=0 must agree too."""
import argparse, collections, itertools, json, math, os, random, time
from concurrent.futures import ThreadPoolExecutor
import torch
from PIL import Image
# --easy N: at most N episodes from a state solved every time; --chk TEXT: compare log-probs only on episodes whose path has TEXT (those the base model produced)
ap = argparse.ArgumentParser(); ap.add_argument("--groups"); ap.add_argument("--base"); ap.add_argument("--out"); ap.add_argument("--per", type=int, default=3); ap.add_argument("--easy", type=int, default=0); ap.add_argument("--chk", default=""); ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--rank", type=int, default=16); ap.add_argument("--alpha", type=int, default=32); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--smoke", type=int, default=0); a = ap.parse_args()
dev = "cuda"; t0 = time.time(); say = lambda *x: print("%5.0fs" % (time.time() - t0), *x, flush=True); g = random.Random(a.seed); DONE = ("model_done", "done_after_rejections"); E = []
for grp in json.load(open(a.groups)):
    k = [d for d in grp if (lambda r: r["success"] and r["end_reason"] in DONE and not r.get("infra_error"))(json.load(open(d + "/result.json")))]; g.shuffle(k)
    for d in k[:a.easy if a.easy and len(k) == len(grp) else a.per]: E.append([(d, r) for r in map(json.loads, open(d + "/rec.jsonl")) if r["out"]])
if a.smoke: E = sorted(E, key=len)[:a.smoke]
steps = a.epochs * math.ceil(len(E) / a.bs); say("episodes", len(E), "rows", sum(map(len, E)), "tokens", sum(len(r["prompt"]) + len(r["out"]) for e in E for _, r in e), "steps", steps)
from transformers import AutoImageProcessor, Qwen3_5ForConditionalGeneration
from peft import LoraConfig, get_peft_model
ip = AutoImageProcessor.from_pretrained(a.base); base = Qwen3_5ForConditionalGeneration.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev); IMG = base.config.image_token_id
torch.manual_seed(a.seed); model = get_peft_model(base, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=0.0, bias="none", target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.(gate|up|down)_proj)"))
P = [p for p in model.parameters() if p.requires_grad]
for p in P: p.data = p.data.float()
model.enable_input_require_grads(); model.train(); base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
say("layers", len([n for n, _ in base.named_modules() if n.endswith(".input_layernorm") and "language_model" in n]), "trainable %.1fM" % (sum(p.numel() for p in P) / 1e6)); opt = torch.optim.AdamW(P, lr=a.lr, weight_decay=0.0)
def images(x):
    d, r = x
    if not r["images"]: return None
    im = ip(images=[Image.open(f"{d}/rec_img/{n}").convert("RGB") for n in r["images"]], return_tensors="pt"); assert int(im["image_grid_thw"].prod(-1).sum()) // 4 == r["prompt"].count(IMG)
    return im["pixel_values"].to(torch.bfloat16), im["image_grid_thw"]
def ahead(xs, n=8):
    with ThreadPoolExecutor(n) as ex:
        q = collections.deque(); it = iter(xs)
        for x in itertools.islice(it, 2 * n): q.append((x, ex.submit(images, x[0])))
        while q:
            x, f = q.popleft(); yield x, f.result()
            for y in itertools.islice(it, 1): q.append((y, ex.submit(images, y[0])))
def logp(r, im):
    p, o = r["prompt"], r["out"]; ids = torch.tensor([p + o], device=dev); kw = {} if im is None else dict(pixel_values=im[0].to(dev), image_grid_thw=im[1].to(dev), mm_token_type_ids=(ids == IMG).int())
    lg = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=torch.arange(len(p) - 1, len(p) + len(o) - 1, device=dev), **kw).logits[0].float()
    return torch.log_softmax(lg, -1).gather(1, ids[0, len(p):, None])[:, 0]
with torch.no_grad():
    D = torch.cat([(logp(x[0][1], im) - torch.tensor(x[0][1]["logp"], device=dev)).abs() for x, im in ahead([(e[len(e) // 2],) for e in [e for e in E if a.chk in e[0][0]][:24]])])
mis = D.mean().item(); say("mean abs log-prob difference to the original model", round(mis, 4)); assert mis < 0.05, "base model does not reproduce the recorded log-probs"
hist = []; s = 0
for ep in range(a.epochs):
    o = list(range(len(E))); random.Random(a.seed + ep).shuffle(o)
    for b in range(0, len(o), a.bs):
        B = [E[i] for i in o[b:b + a.bs]]; f = min(1, (s + 1) / 3) * 0.5 * (1 + math.cos(math.pi * s / steps)); [h.update(lr=a.lr * f) for h in opt.param_groups]; opt.zero_grad(); L = 0.0
        for (x, w), im in ahead([(x, 1 / sum(len(r["out"]) for _, r in e) / len(B)) for e in B for x in e]): l = -logp(x[1], im).sum() * w; l.backward(); L += l.item()
        gn = torch.nn.utils.clip_grad_norm_(P, 1.0).item(); opt.step(); s += 1; hist.append(L); say("step", s, "of", steps, "loss %.4f grad %.3f" % (L, gn))
        assert math.isfinite(L) and math.isfinite(gn)
model.save_pretrained(a.out); json.dump(dict(vars(a), episodes=len(E), loss=hist, mismatch=mis, seconds=time.time() - t0, peak_gb=torch.cuda.max_memory_allocated() / 2**30), open(a.out + "/info.json", "w"), indent=1); say("SFTDONE", a.out)
