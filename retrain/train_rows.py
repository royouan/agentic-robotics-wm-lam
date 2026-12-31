"""LoRA fine-tuning of the 4B on chosen rows of the public teacher data; loss on the last assistant turn only, averaged over the tokens of a batch. One GPU. --state N keeps OUT.state.pt (weights, optimizer, step) every N steps; started again with the same arguments it goes on from there, on any machine (no dropout, fixed order).
usage: train_rows.py --ids IDS.json --base DIR --out DIR [--lr 1e-4 --bs 32 --epochs 1 --seed 0 --limit 0]"""
import argparse, collections, itertools, json, math, os, random, time
from concurrent.futures import ThreadPoolExecutor
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer, Qwen3_5ForConditionalGeneration
from peft import LoraConfig, get_peft_model
ap = argparse.ArgumentParser(); ap.add_argument("--ids"); ap.add_argument("--base"); ap.add_argument("--out"); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--epochs", type=int, default=1); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--save", type=int, default=0); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--state", type=int, default=0); a = ap.parse_args()
D = os.environ["DATA"] + "/"; tok = AutoTokenizer.from_pretrained(a.base); ip = AutoImageProcessor.from_pretrained(a.base); PAD = "<|vision_start|><|image_pad|><|vision_end|>"; t0 = time.time(); say = lambda *x: print("%5.0fs" % (time.time() - t0), *x, flush=True)
torch.cuda.set_per_process_memory_fraction(float(os.environ.get("FRAC", 0.55)))
base = Qwen3_5ForConditionalGeneration.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda"); IMG = base.config.image_token_id; torch.manual_seed(a.seed)
model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)|mlp\.(gate|up|down)_proj)"))
P = [p for p in model.parameters() if p.requires_grad]
for p in P: p.data = p.data.float()
model.enable_input_require_grads(); model.train(); base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); opt = torch.optim.AdamW(P, lr=a.lr, weight_decay=0.0)
def build(r):      # same text as the harness prompt at test time: older assistant turns hold only the tool call, stripped
    ms = r["messages"]; s = "".join(f"<|im_start|>{m['role']}\n{m['content'].strip().replace('<image>', PAD)}<|im_end|>\n" for m in ms[:-1]) + "<|im_start|>assistant\n<think>\n"
    t = ms[-1]["content"]; assert t.startswith("<think>\n"); th, act = t[len("<think>\n"):].split("</think>", 1); im = None
    if r["images"]:
        im = ip(images=[Image.open(D + p).convert("RGB") for p in r["images"]], return_tensors="pt"); n = (im["image_grid_thw"].prod(-1) // 4).tolist(); assert s.count(PAD) == len(n)
        p = s.split("<|image_pad|>"); s = "".join(a + "<|image_pad|>" * k for a, k in itertools.zip_longest(p, n, fillvalue=0) if a != 0)
    e = lambda x: tok(x, add_special_tokens=False)["input_ids"]; return r["id"], e(s), e(th + "</think>"), e(act + "<|im_end|>"), im
def ahead(xs, n=12):
    with ThreadPoolExecutor(n) as ex:
        q = collections.deque(); it = iter(xs); [q.append(ex.submit(build, x)) for x in itertools.islice(it, 2 * n)]
        while q:
            yield q.popleft().result(); [q.append(ex.submit(build, y)) for y in itertools.islice(it, 1)]
I = set(json.load(open(a.ids))); R = [r for r in map(json.loads, open(D + "train.jsonl")) if r["id"] in I]; assert len(R) == len(I), (len(R), len(I)); R.sort(key=lambda r: r["id"]); R = R[:a.limit] if a.limit else R
steps = a.epochs * math.ceil(len(R) / a.bs); say("rows", len(R), "steps", steps, "trainable %.1fM" % (sum(p.numel() for p in P) / 1e6)); hist, s, drop = [], 0, 0
ST, KEY = a.out.rstrip("/") + ".state.pt", [len(R), a.bs, a.epochs, a.seed, a.lr]; NP = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
if a.state and os.path.exists(ST):
    z = torch.load(ST, map_location="cpu", weights_only=True); assert z["key"] == KEY and list(z["w"]) == [n for n, _ in NP] and a.epochs == 1, z["key"]
    for n, p in NP: p.data.copy_(z["w"][n])
    opt.load_state_dict(z["opt"]); s, hist, drop = z["s"], z["hist"], z["drop"]; t0 -= z["sec"]; say("resumed at step", s)
def batches():
    for ep in range(a.epochs):
        o = list(R); random.Random(a.seed * 100 + ep).shuffle(o); o = o[s * a.bs:] if a.epochs == 1 else o; g = ahead(o)
        for _ in range(0, len(o), a.bs): yield [x for x in itertools.islice(g, a.bs)]
for B in batches():
    k = [x for x in B if len(x[1]) + len(x[2]) + len(x[3]) <= 12288]; drop += len(B) - len(k); nt = sum(len(x[2]) + len(x[3]) for x in k); f = min(1, (s + 1) / max(1, 0.05 * steps)) * 0.5 * (1 + math.cos(math.pi * s / steps)); [h.update(lr=a.lr * f) for h in opt.param_groups]; opt.zero_grad(); L = 0.0
    for _, p, th, act, im in k:
        o = th + act; ids = torch.tensor([p + o], device="cuda"); kw = {} if im is None else dict(pixel_values=im["pixel_values"].to("cuda", torch.bfloat16), image_grid_thw=im["image_grid_thw"].cuda(), mm_token_type_ids=(ids == IMG).int())
        lg = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, logits_to_keep=torch.arange(len(p) - 1, len(p) + len(o) - 1, device="cuda"), **kw).logits[0].float()
        l = -torch.log_softmax(lg, -1).gather(1, ids[0, len(p):, None]).sum() / nt; l.backward(); L += l.item()
    gn = torch.nn.utils.clip_grad_norm_(P, 1.0).item(); opt.step(); s += 1; hist.append(L); say("step", s, "of", steps, "loss %.4f grad %.3f" % (L, gn)); assert math.isfinite(L) and math.isfinite(gn)
    if a.save and s % a.save == 0: model.save_pretrained(f"{a.out}_step{s}")
    if a.state and s % a.state == 0 and s < steps: torch.save(dict(key=KEY, w={n: p.data.cpu() for n, p in NP}, opt=opt.state_dict(), s=s, hist=hist, drop=drop, sec=time.time() - t0), ST + ".tmp"); os.replace(ST + ".tmp", ST)
    if os.path.exists(a.out.rstrip("/") + ".STOP"): say("STOPPED at step", s); raise SystemExit
model.save_pretrained(a.out); json.dump(dict(vars(a), rows=len(R), dropped=drop, loss=hist, seconds=time.time() - t0, peak_gb=torch.cuda.max_memory_allocated() / 2**30), open(a.out + "/info.json", "w"), indent=1); say("SFTDONE", a.out)
