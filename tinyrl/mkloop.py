"""Layer-repeat checkpoint: language layers [A,B) run R times in a row, weights copied, nothing trained.
usage: mkloop.py SRC DST A B R [G]   G: strength of the repeated copies (their output projections are scaled by G; 0 = exactly the original model, 1 = plain repetition)
(A and B must be multiples of 4: the linear/linear/linear/full pattern stays intact)"""
import json, os, re, shutil, sys, glob
from safetensors import safe_open
from safetensors.torch import save_file
SRC, DST = sys.argv[1:3]; A, B, R = map(int, sys.argv[3:6]); G = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0; OUTP = (".self_attn.o_proj.weight", ".linear_attn.out_proj.weight", ".mlp.down_proj.weight"); assert A % 4 == 0 and B % 4 == 0 and A < B
c = json.load(open(SRC + "/config.json")); t = c["text_config"]; N = t["num_hidden_layers"]
order = list(range(B)) + list(range(A, B)) * (R - 1) + list(range(B, N))          # new index -> source layer
new = {}
for i, s in enumerate(order): new.setdefault(s, []).append(i)
os.makedirs(DST, exist_ok=True); pat = re.compile(r"^(model\.language_model\.layers\.)(\d+)(\..*)$"); idx, size = {}, 0
for f in sorted(glob.glob(SRC + "/*.safetensors")):
    out, b = {}, os.path.basename(f)
    with safe_open(f, "pt") as h:
        for k in h.keys():
            m = pat.match(k); x = h.get_tensor(k)
            for q, n in enumerate([f"{m[1]}{j}{m[3]}" for j in new[int(m[2])]] if m else [k]):
                out[n] = x * G if q and m[3] in OUTP and G != 1 else x.clone() if q or (m and len(new[int(m[2])]) > 1) else x; idx[n] = b; size += x.nbytes
    save_file(out, f"{DST}/{b}", metadata={"format": "pt"})
t["num_hidden_layers"] = len(order); t["layer_types"] = [t["layer_types"][s] for s in order]
json.dump(c, open(DST + "/config.json", "w"), indent=1)
json.dump({"metadata": {"total_size": size}, "weight_map": idx}, open(DST + "/model.safetensors.index.json", "w"))
for f in os.listdir(SRC):
    if not f.endswith(".safetensors") and f not in ("config.json", "model.safetensors.index.json"): shutil.copy(f"{SRC}/{f}", f"{DST}/{f}")
print(DST, len(order), "layers", order)
