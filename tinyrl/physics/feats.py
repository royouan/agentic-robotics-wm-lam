"""What does the frozen 4B know before a call is carried out? Hidden states for every line of labels.jsonl; nothing is trained.
  B1  = last token of the input the 4B got before it answered (task, images, earlier calls and their results): the state only
  B2  = the same input + the call, without the reasoning, at the end of the call
  B2t = the same input + the 4B's own reasoning + the call (reference only)
Hidden states look backwards only, so B1 is read from the same pass as B2. Model loading as in learn_call.py, without the adapter.
feats.py --base WEIGHTS --labels labels.jsonl --out feats.npz"""
import argparse, json, time, collections
import numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer, Qwen3_5ForConditionalGeneration
from train_call import call_tokens

SHARE = (0.25, 0.5, 0.75, 1.0)                               # depths of the layers that are kept; probe.py picks one inside the training tasks


def text_of(ids, tok):
    """texts of the user turns in a recorded prompt"""
    return [t.split("<|im_end|>")[0] for t in tok.decode(ids).split("<|im_start|>user\n")[1:]]


def inputs(row, tok):
    """(prompt, prompt + call, prompt + reasoning + call, images). Refuses an input that is not exactly the one before this call"""
    d, i = row["tokens"]; x = json.loads(open(d + "/rec.jsonl").readlines()[i]); p, o = x["prompt"], x["out"]
    U = text_of(p, tok)
    if x["k"] != row["k"] or len(U) != row["k"] + 1 or not U[-1].endswith(row["obs"]): raise ValueError("the input is not the one before this call")
    y = call_tokens(o, tok)
    if y is None or y[1] != dict(name=row["call"]["name"], arguments=row["call"].get("arguments") or {}): raise ValueError("the tokens hold another call")
    b, e = (tok.convert_tokens_to_ids(x) for x in ("<tool_call>", "</tool_call>")); k = y[0][0] - o[:y[0][0]][::-1].index(b) - 1; e = o.index(e, y[0][-1]) + 1      # from <tool_call> on: a few replies say something between </think> and the call
    return p, p + tok("\n</think>\n\n", add_special_tokens=False).input_ids + o[k:e], p + o[:e], [f"{d}/rec_img/{n}" for n in x["images"]]


def load(base, dev):
    m = Qwen3_5ForConditionalGeneration.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    return m, AutoImageProcessor.from_pretrained(base), AutoTokenizer.from_pretrained(base)


@torch.no_grad()
def states(m, ip, ids, images, at, dev):
    """hidden states at the positions `at`: (positions, layers, width)"""
    t = torch.tensor([ids], device=dev); kw = {}
    if images:
        im = ip(images=[Image.open(f).convert("RGB") for f in images], return_tensors="pt"); kw = dict(pixel_values=im["pixel_values"].to(dev, torch.bfloat16), image_grid_thw=im["image_grid_thw"].to(dev), mm_token_type_ids=(t == m.config.image_token_id).int())
    h = m(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False, output_hidden_states=True, logits_to_keep=1, **kw).hidden_states; n = len(h) - 1
    return torch.stack([h[round(s * n)][0, at] for s in SHARE], 1).float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base"); ap.add_argument("--labels"); ap.add_argument("--out"); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--dev", default="cuda"); a = ap.parse_args()
    R = [json.loads(l) for l in open(a.labels)]; R = R[:a.limit] if a.limit else R; m, ip, tok = load(a.base, a.dev); X = collections.defaultdict(list); no = collections.Counter(); t0 = time.time()
    for i, r in enumerate(R):
        try: p, c, t, im = inputs(r, tok)
        except ValueError as e: no[str(e)] += 1; continue
        b = states(m, ip, c, im, [len(p) - 1, len(c) - 1], a.dev); X["id"].append(r["id"]); X["B1"].append(b[0]); X["B2"].append(b[1]); X["B2t"].append(states(m, ip, t, im, [len(t) - 1], a.dev)[0])
        if i % 100 == 0: print(f"{time.time() - t0:5.0f}s {i + 1}/{len(R)}", dict(no), flush=True)
    np.savez(a.out, id=np.array(X["id"]), **{k: np.stack(X[k]).astype(np.float32) for k in ("B1", "B2", "B2t")}); print("FEATSDONE", len(X["id"]), "calls, left out", dict(no), f"{time.time() - t0:.0f}s")


if __name__ == "__main__": main()
