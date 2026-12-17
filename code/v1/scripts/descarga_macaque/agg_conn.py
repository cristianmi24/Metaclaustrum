import json, sys, collections
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
samples = json.load(open('replication/biological/macaque/connectivity/samples.json', encoding='utf-8'))
inj = json.load(open('replication/biological/macaque/connectivity/injections.json', encoding='utf-8'))
smap = {x['sample_id']: x for x in samples}
cla_inj = [i for i in inj if (i.get('injection_area') or '') == 'Claustrum']
print("claustrum injections:", len(cla_inj))
totals = {}
for i in cla_inj:
    sid = i['sample_id']
    x = smap.get(sid)
    if not x:
        print(sid, i['injection_id'], "-> sample NOT in samples.json")
        continue
    tot = collections.Counter()
    for a in (x.get('autofluorescent') or []):
        for iid, n in (a.get('distribution') or {}).items():
            tot[iid] += n
    totals[i['injection_id']] = dict(tot)
    print(i['injection_id'], "total labeled cells:", sum(tot.values()), dict(tot))
json.dump(totals, open('scratch/cla_totals.json','w'), indent=1)
# Which slices have non-empty distribution per claustrum sample (for region download)
todo_slices = {}
for i in cla_inj:
    sid = i['sample_id']; x = smap.get(sid)
    if not x: continue
    lst = [a['cell'] for a in (x.get('autofluorescent') or []) if a.get('distribution')]
    todo_slices[sid] = lst
    print(sid, "slices with labeled cells:", len(lst))
json.dump(todo_slices, open('scratch/cla_slices_todo.json','w'), indent=1)
