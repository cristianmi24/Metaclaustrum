import json, sys, csv
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
base = "replication/biological/macaque"
# 1) cell types CSV
ct = json.load(open(f"{base}/spatial_omics/cell_types.json", encoding='utf-8'))
with open(f"{base}/spatial_omics/cell_types.csv", 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(["type_id", "type", "subclass", "class", "spatial_count_all_slices", "density_per_mm2_cla"])
    for t in ct:
        w.writerow([t['id'], t['type'], t['subclass'], t['class'], t['count'], t.get('density', {}).get('cla', '')])
# 2) claustrum inputs summary CSV
inj = json.load(open(f"{base}/connectivity/injections.json", encoding='utf-8'))
totals = json.load(open(f"{base}/connectivity/claustrum_inputs_totals.json", encoding='utf-8'))
with open(f"{base}/connectivity/claustrum_inputs_summary.csv", 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(["injection_id", "sample_id", "hemisphere", "tracer", "injection_area",
                "central_slice", "total_labeled_cells_all_tracers", "claustrum_labeled_cells"])
    for i in inj:
        if (i.get('injection_area') or '') != 'Claustrum':
            continue
        tot = totals.get(i['injection_id'], {})
        w.writerow([i['injection_id'], i['sample_id'], i.get('hemisphere',''), i.get('tracer',''),
                    i['injection_area'], i.get('central_slice_of_injection_site',''),
                    sum(tot.values()), tot.get(i['injection_id'], 0)])
print("CSVs written")
# quick sanity: slice order
samples = json.load(open(f"{base}/spatial_omics/samples.json", encoding='utf-8'))
order = [sl['id'] for sl in samples[0]['slices']]
print("slice order (AP presumed):", order)
counts = json.load(open(f"{base}/spatial_omics/slices/per_slice_type_counts.json", encoding='utf-8'))
for sid in order[:8]:
    print(sid, counts[sid]['n_cells'])
