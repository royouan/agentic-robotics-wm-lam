import json,sys
d=sys.argv[1]; e=json.load(open(d+"/episode.json")); r=json.load(open(d+"/result.json"))
print({k:v for k,v in r.items() if k in("success","success_at_stop","earth_scorer_at_stop","microg","audit_gap_cm","scorer_final","audits")})
for i,s in enumerate(e["steps"]):
    q=s.get("result") or {}; print(i,json.dumps(s.get("call"))[:130],"|",q.get("code"),str(q.get("message") or q.get("text") or q)[:260])
