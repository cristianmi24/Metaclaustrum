from pathlib import Path
import json

out = Path(__file__).resolve().parent
cells = []
def cell(kind, text):
    item = {"cell_type":kind,"metadata":{},"source":text.strip().splitlines(True),"id":f"c{len(cells):02}"}
    if kind=="code": item.update(execution_count=None,outputs=[])
    cells.append(item)

cell("markdown", """# Metaclaustrum — extractor del conectoma del macaco
Sube el ZIP grande directamente a **Google Drive → Mi unidad → Metaclaustrum_GPU → atlas** (no a ChatGPT). Este notebook no necesita GPU. No modifica ni descomprime el archivo original en disco; lee cada JSON por separado, omite imágenes y exporta resúmenes, muestras y metadatos. La agrupación usa únicamente etiquetas presentes en los datos; no asigna las cuatro zonas por suposición.

Ejecuta todas las celdas. Descarga el ZIP final y compártelo con el equipo. Si algún JSON supera el límite de memoria, se registra como omitido; el resumen no debe interpretarse como conectoma completo.
""")
cell("code", """from google.colab import drive, files
from pathlib import Path
import zipfile,json,csv,hashlib,collections,re,shutil,sys
drive.mount('/content/drive')
BASE=Path('/content/drive/MyDrive/Metaclaustrum_GPU')
ARCHIVE=BASE/'atlas'/'connectome-ntp-json-corr-202403011-with-all-cells.zip' # @param {type:"raw"}
if not ARCHIVE.exists():
    candidates=list(Path('/content/drive/MyDrive').glob('**/connectome-ntp-json-corr-202403011-with-all-cells.zip'))
    if len(candidates)==1: ARCHIVE=candidates[0]
    else: print('Coincidencias:',[str(x) for x in candidates])
assert ARCHIVE.is_file(), 'Ubica el ZIP en la carpeta indicada o ajusta ARCHIVE.'
OUT=BASE/'atlas_extractor_summary'
OUT.mkdir(parents=True,exist_ok=True)
print(ARCHIVE,round(ARCHIVE.stat().st_size/2**30,2),'GiB')
""")
cell("code", """def analyze(archive, out, max_json_mb=96):
    from collections import Counter, defaultdict
    import csv, json, hashlib, zipfile, re
    from pathlib import Path
    out.mkdir(parents=True,exist_ok=True)
    def dump(name,obj): (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    def write_csv(name, header, rows):
        with (out/name).open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f);w.writerow(header);w.writerows(rows)
    def compact(obj, depth=0):
        if depth>=5: return str(type(obj).__name__)
        if isinstance(obj,dict): return {str(k):compact(v,depth+1) for k,v in list(obj.items())[:45]}
        if isinstance(obj,list): return {'length':len(obj),'first': [compact(v,depth+1) for v in obj[:3]]}
        if isinstance(obj,str): return obj[:400]
        return obj
    # Names are evidence, not semantic interpretations. No inferred region/zone assignments.
    key_pattern=re.compile(r'zone|region|injection|tracer|dye|label|cell.?type|hemisphere|sample.?id|slice.?id|class',re.I)
    manifest=[]; paths=[]; group_rows=[]; skipped=[]; examples={}; metadata={}; schemas=Counter()
    sha=hashlib.sha256()
    with open(archive,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):sha.update(block)
    with zipfile.ZipFile(archive) as z:
        members=[i for i in z.infolist() if not i.is_dir()]
        print('Miembros',len(members))
        def walk(obj,path,member,depth=0):
            if depth>10: return
            if isinstance(obj,list):
                count=len(obj)
                if not count:
                    paths.append([member,path,'empty_list',0,'']);return
                if isinstance(obj[0],dict):
                    keys=tuple(sorted(str(k) for k in obj[0]))
                    key=(path,keys); schemas[key]+=1
                    if len(examples)<100 and repr(key) not in examples: examples[repr(key)]={'member':member,'sample':compact(obj[:3])}
                    paths.append([member,path,'records_list',count,'|'.join(keys)])
                    counts=Counter()
                    # Count only explicit scalar categorical values. No coordinate guessing.
                    for row in obj:
                        if not isinstance(row,dict):continue
                        for k,v in row.items():
                            if key_pattern.search(str(k)) and isinstance(v,(int,float,str,bool)) and len(str(v))<=120:
                                counts[(str(k),str(v))]+=1
                    for (k,v),n in counts.most_common(1000):group_rows.append([member,path,k,v,n])
                    # Inspect nested structures in the first three records (schema preview only).
                    for idx,row in enumerate(obj[:3]):
                        if isinstance(row,dict):
                            for k,v in row.items():
                                if isinstance(v,(dict,list)):walk(v,f'{path}[preview{idx}].{k}',member,depth+1)
                else:
                    paths.append([member,path,'array',count,type(obj[0]).__name__])
                    if len(examples)<100 and path not in examples:examples[path]={'member':member,'sample':compact(obj)}
            elif isinstance(obj,dict):
                keys=tuple(sorted(str(k) for k in obj))
                if path=='$':
                    schemas[(path,keys)]+=1
                    k=repr((path,keys))
                    if len(examples)<100 and k not in examples:examples[k]={'member':member,'sample':compact(obj)}
                # Columnar arrays / nested objects: keep array lengths and category metadata, not all coordinates.
                for k,v in obj.items():
                    if isinstance(v,(list,dict)):walk(v,path+'.'+str(k),member,depth+1)
                    elif key_pattern.search(str(k)) and isinstance(v,(str,int,float,bool)) and len(str(v))<=120:
                        group_rows.append([member,path,str(k),str(v),1])
        for i,info in enumerate(members):
            name=info.filename; ext=Path(name).suffix.lower()
            status='not_json'
            if ext=='.json':
                if info.file_size>max_json_mb*1024**2:
                    status='too_large';skipped.append([name,info.file_size,status])
                else:
                    try:
                        obj=json.loads(z.read(info))
                        status='parsed'
                        walk(obj,'$',name)
                        if isinstance(obj,dict):
                            meta={k:compact(v) for k,v in obj.items() if k in ('sec_para','injections','injection_mapping','dye_mapping','animal_id','sample_id','slice_id','export_version')}
                            # Preserve direct mapping dictionaries in full if modest in size.
                            for k in ('injection_mapping','dye_mapping','injections','sec_para'):
                                if k in obj and len(json.dumps(obj[k]))<131072:meta[k]=obj[k]
                            if meta:metadata[name]=meta
                        del obj
                    except (ValueError,UnicodeError,OSError,RuntimeError) as e:
                        status='error';skipped.append([name,info.file_size,str(e)[:200]])
            manifest.append([name,info.file_size,info.compress_size,ext,status])
            if (i+1)%500==0:print(i+1,'/',len(members),flush=True)
    write_csv('manifest.csv',['member','uncompressed_bytes','compressed_bytes','extension','status'],manifest)
    write_csv('array_inventory.csv',['member','json_path','kind','length','fields_or_type'],paths)
    write_csv('explicit_category_counts.csv',['member','json_path','field','value','count'],group_rows)
    dump('schema_examples.json',examples);dump('injection_metadata.json',metadata)
    dump('schema_counts.json',[{'path':k[0],'keys':list(k[1]),'occurrences':v} for k,v in schemas.items()])
    summary={'archive_name':archive.name,'archive_bytes':archive.stat().st_size,'sha256':sha.hexdigest(),'members':len(manifest),'status_counts':dict(Counter(r[-1] for r in manifest)),'slice_cell_members':sum('slice_cells' in r[0] and r[3]=='.json' for r in manifest),'nonempty_root_slice_cell_lists':sum('slice_cells' in r[0] and r[1]=='$' and r[3]>0 for r in paths),'skipped':skipped,'note':'List lengths are structural counts; not necessarily neurons. Nested preview rows are not full counts. Explicit category counts are not anatomical zone assignments.'}
    dump('audit.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='skipped'},indent=2))
    return summary

summary=analyze(ARCHIVE,OUT)
""")
cell("code", """# Exportar únicamente el resumen, sin imágenes ni el ZIP original.
result=shutil.make_archive(str(BASE/'Macaco_conectoma_resumen'), 'zip', root_dir=OUT)
size=Path(result).stat().st_size
print('Resumen ZIP:',round(size/1024**2,2),'MiB')
if size<=40*1024**2:
    files.download(result)
else:
    # Si fuera grande, se genera un diagnóstico pequeño para decidir qué extraer después.
    small=BASE/'Macaco_diagnostico.zip'
    with zipfile.ZipFile(small,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ['audit.json','schema_examples.json','schema_counts.json','manifest.csv']:
            z.write(OUT/name,arcname=name)
    files.download(str(small))
    print('Resumen completo guardado en Drive; comparte primero el diagnóstico compacto.')
""")
nb={"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python"},"colab":{"provenance":[]}},"nbformat":4,"nbformat_minor":5}
for item in cells:
    if item['cell_type']=='code':compile(''.join(item['source']),item['id'],'exec')
(out/'Metaclaustrum_Extractor_Macaco.ipynb').write_text(json.dumps(nb,ensure_ascii=False,indent=1))
