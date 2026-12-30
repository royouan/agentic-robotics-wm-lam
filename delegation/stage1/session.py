"""The harness's own episode loop (planner.main) as an object that can stop, be saved, restored and go on. Same prompts, same rules; the harness files are used unchanged."""
import copy, hashlib, json, sys, time
import numpy as np
import os
REPO = os.environ.get("HARNESS_REPO", (os.environ.get("TA_ROOT", os.path.expanduser("~/y/microg")) + "_stage2/bench/repo")) + "/harness"
sys.path.insert(0, REPO)
import paths; paths.use("bimanual")
import planner as P
TALK = ("msgs", "steps", "end", "rejects", "ever", "result_text")


class Session:
    def __init__(self, task, episode, url, model):
        self.task, self.episode, self.url, self.model = task, episode, url, model
        self.sim, self.info = P.make_sim(task, episode); self.instr = getattr(self.info, "instruction", None) or task.replace("_", " ")
        self.names = list(self.sim.names); self.H = P.Harness(self.sim, self.names); self.H.start(); self.memo = P.load_memory(task)
        self.msgs = [{"role": "system", "content": P.SYSTEM}]; self.steps, self.end, self.rejects, self.ever, self.result_text = [], None, 0, False, None
        self.t0 = time.time(); self.option = None; self.sample = None; self.log = []                      # log: per call what the model was shown (for finding causes of a mismatch)

    def save_talk(self): return dict({k: copy.deepcopy(getattr(self, k)) for k in TALK}, elapsed=time.time() - self.t0)
    def restore_talk(self, S):
        for k in TALK: setattr(self, k, copy.deepcopy(S[k]))
        self.t0 = time.time() - S["elapsed"]; self.log = []

    def observe(self):
        """adds the user turn; returns the request messages"""
        k, memo, H = len(self.steps), self.memo, self.H
        obs = self.sim.rd.observe()["images"]; content = []
        txt = (f"Task: {self.instr}\n" + (f"Task note (from earlier practice on this task):\n{memo['text']}\n" if memo else "") + f"Objects in the scene: {', '.join(self.names)}\n"
               if k == 0 else f"Result of {self.steps[-1]['call']['name']}: {self.result_text}\n" + (f"Task goal (from the note): {memo['goal']}\n" if memo and memo["goal"] else ""))
        txt += H.arm_text() + f"\nCalls used: {k}/{P.CAP}."
        self.last_obs = {}
        for key, nm in (("head_camera", "head camera"), ("left_camera", "left wrist camera"), ("right_camera", "right wrist camera")):
            if key in obs: self.last_obs[key] = np.asarray(obs[key]); content += [{"type": "text", "text": nm + ":"}, {"type": "image_url", "image_url": {"url": P.b64(obs[key])}}]
        content.append({"type": "text", "text": txt}); self.msgs.append({"role": "user", "content": content})
        if not self.log: self.first_obs = self.last_obs
        req, seen = [], 0
        for m in reversed(self.msgs):
            if isinstance(m["content"], list):
                seen += 1
                if seen > P.KEEP_IMG_TURNS: m = {"role": m["role"], "content": [c for c in m["content"] if c["type"] == "text"]}
            req.append(m)
        self.log.append(dict(k=k, text=txt, images=hashlib.sha256(json.dumps([c for c in content if c["type"] == "image_url"]).encode()).hexdigest()[:16]))
        return req[::-1]

    def ask(self, req):
        err = None
        for att in range(4):
            try:
                body = {"model": self.model, "messages": req, "temperature": 0.0 if att == 0 else 0.6, "max_tokens": 4096, "chat_template_kwargs": {"enable_thinking": True}}
                if self.sample and att == 0: body.update(self.sample, seed=self.sample["seed"] + len(self.steps))
                c = json.load(P.urllib_request(self.url, body))["choices"][0]; text = c["message"].get("content") or ""; P.parse(text); return text, None
            except Exception as e: err = f"{type(e).__name__}: {e}"[:300]; time.sleep(3 + 10 * att)
        return None, err

    def act(self, text):
        """runs one model reply through the harness; sets self.end when the episode is over"""
        think, name, args = P.parse(text); H, k = self.H, len(self.steps); self.msgs.append({"role": "assistant", "content": text}); H.trace = []
        try: res = self.option.call(name, args) if self.option else H.call(name, args)      # option: stage 2 only
        except Exception as e: res = {"code": "ERROR", "why": f"{type(e).__name__}: {e}"[:200]}; H.A.T.plan_success = True
        res = P.strip_pts(res); ok = H.A.success(); self.ever = self.ever or ok or H.ever
        self.steps.append({"k": k, "call": {"name": name, "arguments": args}, "result": json.loads(P.jdump(res)), "success_after": ok}); self.result_text = P.jdump(res)
        if name == "done":
            if res.get("all_pass") or self.rejects >= P.MAX_REJECT: self.end = "model_done" if res.get("all_pass") else "done_after_rejections"; return
            self.rejects += 1; cks = res.get("checks") or []
            self.result_text += (" -> done REJECTED: some checks could not be measured (ok=null), nothing measured false; judge those from the images and call done without them if the images show they hold."
                                 if cks and all(c.get("ok") is not False for c in cks) else " -> done REJECTED: the checks did not all pass; the task is not complete yet.")
        if name == "give_up": self.end = "give_up"

    def forced(self, texts):
        """replays recorded replies (the observation is still made, as in the original loop)"""
        for t in texts:
            self.observe(); self.act(t)
            if self.end: break

    def run(self):
        """the model goes on until the episode ends"""
        while not self.end:
            if len(self.steps) >= P.CAP: self.end = "action_limit"; break
            if time.time() - self.t0 >= P.WALL: self.end = "wall_timeout"; break
            text, err = self.ask(self.observe())
            if text is None: self.end = "invalid_model_output"; self.error = err; break
            self.act(text)
        final = self.H.A.success(); done = self.end in ("model_done", "done_after_rejections")
        return dict(end=self.end, success=bool(done and final), final_sim=final, ever=bool(self.ever or final), calls=[s["call"] for s in self.steps], codes=[_code(s) for s in self.steps], results=[s["result"] for s in self.steps], sim_ok=[s["success_after"] for s in self.steps], log=self.log, seconds=round(time.time() - self.t0, 1))

    def close(self):
        try: self.sim.rd.close()
        except Exception: pass


def _code(s):
    r = s["result"]
    if s["call"]["name"] in ("done", "verify"): return r.get("all_pass")
    out = []
    def f(x):
        if isinstance(x, dict):
            if "code" in x: out.append(x["code"])
            for a in ("left", "right"): f(x.get(a))
    f(r); return out
