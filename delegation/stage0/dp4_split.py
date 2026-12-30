"""Splits episodes that ended in an accepted but false done:
 IGNORED = a check failed or could not be measured earlier (and never passed later) and was left out of the final done, or the last manipulation was not OK
 GAVE_UP = same or empty checks, but at most 2 of 30 calls were left, so continuing could not help
 BLIND   = no failure signal: every check the model asked for passed, the simulator still says no"""
import os
import pandas as pd, json, sys
sys.path.insert(0,(os.environ.get("TA_ROOT", os.path.expanduser("~/y/microg")) + "/stage0"))
import normalize as N
BAD={"PARTIAL","SHORT","OFF_TARGET","NOT_SEEN","EMPTY_GRASP","SLIPPED","UNREACHABLE","RELEASED_NOT_SEEN","POSE_ERR","TARGET_MOVED"}
rows=[]
for path,bench,model,task,eid in N.files((os.environ.get("TA_ROOT", os.path.expanduser("~/y/microg")))):
    if bench!='robotwin': continue
    ep=N.episode(path,bench,model,task,eid)
    if ep['infra'] or ep['strict'] or ep['end']!='model_done': continue
    raw=json.load(open(path))['steps']; failed={}
    for s in raw[:-1]:
        c=s.get('call') or {}
        if c.get('name') in('verify','done') and isinstance(s.get('result'),dict):
            for x in s['result'].get('checks') or []:
                k=json.dumps(x.get('check'))
                if x.get('ok') is not True: failed[k]=1
                else: failed.pop(k,None)
    last=[p['code'] for s in ep['steps'][:-1] for p in s['parts'] if p['tool'] not in('verify','done','locate','inspect','home')]
    fin=(raw[-1].get('call') or {}).get('arguments') or {}
    signal=bool(failed) or (last and last[-1] in BAD) or not fin.get('checks')
    n=len(raw); kind=('GAVE_UP' if n>=29 else 'IGNORED') if signal or n>=29 else 'BLIND'
    rows.append(dict(model=model,task=task,episode_id=eid,kind=kind,n_calls=n,holding=bool(ep['steps'][-1]['hold']),dropped=' '.join(failed),last_code=last[-1] if last else '',path=path))
d=pd.DataFrame(rows); d.to_csv((os.environ.get("TA_ROOT", os.path.expanduser("~/y/microg")) + "/stage0/out/dp4_split.csv"),index=False)
