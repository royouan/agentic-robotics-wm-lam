"""After patch_temp.py. With ROLL_T set, every model reply is stored in EPISODE/rec.jsonl: prompt token ids, output token ids, log-probabilities, images.
Nothing changes when ROLL_T is unset."""
import sys
p = sys.argv[1]; s = open(p).read(); assert "_record(" not in s and "ROLL_T" in s
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep('"repetition_penalty": 1.0}\n', '"repetition_penalty": 1.0, "logprobs": True, "return_token_ids": True}\n')
rep('    m = j["choices"][0]["message"]\n    return m.get("content")', '    chat.last = j\n    m = j["choices"][0]["message"]\n    return m.get("content")')
rep('                    S["usage"].append(usage)\n', '                    if ROLL_T is not None:\n                        _record(D.folder, dec, attempt, req, chat.last)\n                    S["usage"].append(usage)\n')
rep('def chat(url, body, timeout):\n', '''def _record(folder, k, attempt, req, j):
    import hashlib
    c, imgs, d = j["choices"][0], [], Path(folder) / "rec_img"
    d.mkdir(exist_ok=True)
    for m in req:
        for x in (m["content"] if isinstance(m["content"], list) else []):
            if x["type"] == "image_url":
                b = base64.b64decode(x["image_url"]["url"].split(",", 1)[1])
                n = hashlib.sha1(b).hexdigest()[:16] + ".jpg"
                if not (d / n).exists():
                    (d / n).write_bytes(b)
                imgs.append(n)
    with open(Path(folder) / "rec.jsonl", "a") as f:
        f.write(json.dumps({"k": k, "attempt": attempt, "prompt": j.get("prompt_token_ids"), "out": c.get("token_ids"),
                            "logp": [t["logprob"] for t in c["logprobs"]["content"]], "images": imgs, "finish": c.get("finish_reason")}) + "\\n")


def chat(url, body, timeout):
''')
open(p, "w").write(s)
