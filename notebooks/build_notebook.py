from pathlib import Path
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "v2/metaclaustrum_v2"
OUT = ROOT / "colab"
cells = []

def md(s):
    cells.append(dict(cell_type="markdown", metadata={}, source=s.strip().splitlines(True)))

def code(s):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s.strip().splitlines(True)))

md("""# Metaclaustrum — entrenamiento GPU y auditoría del atlas (V3 experimental)
**Manuel Caro y Ana Otalvaro — protocolo de experimentación.**

1. Colab: Entorno de ejecución → Cambiar tipo de entorno → GPU (T4, L4 o A100).
2. Ejecuta las celdas en orden. Guarda en Drive para reanudar si Colab se desconecta.
3. Selecciona `pilot` para validar el flujo; luego `full` para dos escalas, cinco semillas y ablaciones. No cambies los criterios tras mirar el test.
4. Al terminar, ejecuta la última celda para descargar el ZIP y envíalo al equipo.

**Alcance:** escalamiento verificable de la V2, no réplica de 760M parámetros ni resultados originales R3–R5. El benchmark es sintético, con restricciones booleanas. El atlas es auditado de forma independiente: no se asignan cuatro zonas a datos que no las identifican. No se calcula ahorro de energía a partir del número de pasos. Resultados no garantizados.
""")
code("""import sys, subprocess, importlib.util
for pkg in ['numpy','pandas','scikit-learn','openpyxl','pyarrow','torch']:
    mod = 'sklearn' if pkg == 'scikit-learn' else pkg
    if importlib.util.find_spec(mod) is None:
        subprocess.check_call([sys.executable, '-m','pip','install',pkg])
import torch, numpy as np, pandas as pd
import os, json, time, hashlib, shutil, zipfile, io, platform
from pathlib import Path
from google.colab import drive, files
assert torch.cuda.is_available(), 'Activa GPU en Entorno de ejecución antes de seguir.'
print('GPU:', torch.cuda.get_device_name(0), '| VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory/2**30,2))
print('PyTorch:', torch.__version__)
torch.set_num_threads(2)
""")
code("""# @title Configuración (cambia a full después del piloto)
PROFILE = 'pilot' # @param ["pilot","full"]
USE_DRIVE = True # @param {type:"boolean"}
if USE_DRIVE:
    drive.mount('/content/drive')
    BASE = Path('/content/drive/MyDrive/Metaclaustrum_GPU')
else:
    BASE = Path('/content/Metaclaustrum_GPU')
BASE.mkdir(parents=True, exist_ok=True)
SRC = Path('/content/metaclaustrum_src')
SRC.mkdir(exist_ok=True)
ATLAS = BASE/'atlas'
ATLAS.mkdir(exist_ok=True)
CONFIGS = {
 'pilot': dict(widths=[48], seeds=[0], train=2400,val=300,test=600,epochs=35,hub_epochs=16,batch=128,layers=8,zones=[1,2,4,8]),
 'full': dict(widths=[128,256], seeds=list(range(5)),train=12000,val=1000,test=2000,epochs=60,hub_epochs=24,batch=256,layers=8,zones=[1,2,3,4,6,8])
}
CFG = CONFIGS[PROFILE]
print(BASE, CFG)
""")

md("""## 1. Auditoría biológica (sin inventar correspondencias)
Sube **Macaco_entradas_Colab.zip** cuando se solicite. Es una copia de los diez archivos descargados. Si ya están en Drive, no se vuelve a solicitar. La auditoría exporta esquemas, recuentos, huellas y tablas de interés. Los archivos de células vacíos no son evidencia de ausencia de conexiones.
""")
code("""EXPECTED = ['brain_region.zip','cell_density.zip','cell_type.zip','connectome_template_region.zip','marker_gene.zip','slice_location.zip','connectome-ntp-json-corr-20240305.zip','injection_sites_info.csv','sample_info.xlsx','readme.txt']
if not all((ATLAS/n).exists() for n in EXPECTED):
    uploaded = files.upload()
    for name, blob in uploaded.items():
        if name in EXPECTED:
            (ATLAS/name).write_bytes(blob)
        elif name.endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                for member in archive.namelist():
                    leaf = Path(member).name
                    if leaf in EXPECTED:
                        (ATLAS/leaf).write_bytes(archive.read(member))
missing = [n for n in EXPECTED if not (ATLAS/n).exists()]
assert not missing, f'Faltan archivos: {missing}'
print('10 archivos disponibles')
""")
audit = """from collections import Counter
def audit_atlas(atlas, out):
    out.mkdir(parents=True,exist_ok=True)
    report={'source_doi':'10.12412/BSDC.1714460320.30001','files':{},'tables':{},'geometry':{},'connectome':{}}
    def readtab(df, name):
        report['tables'][name]={'rows':len(df),'columns':list(map(str,df.columns)),
            'non_null':{str(k):int(v) for k,v in df.notna().sum().items()},
            'zone_like_columns':[str(c) for c in df.columns if any(t in str(c).lower() for t in ['zone','subregion','projection'])]}
    for name in EXPECTED:
        p=atlas/name
        report['files'][name]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
        if p.suffix=='.zip':
            with zipfile.ZipFile(p) as z:
                members=[n for n in z.namelist() if not n.endswith('/')]
                report['files'][name]['members']=len(members)
                for n in members:
                    if n.endswith('.parquet'):
                        df=pd.read_parquet(io.BytesIO(z.read(n))); readtab(df,Path(n).name)
                        df.to_csv(out/(Path(n).stem+'.csv'),index=False)
                    elif name=='marker_gene.zip' and n.endswith('.csv'):
                        df=pd.read_csv(io.BytesIO(z.read(n))); readtab(df,Path(n).name)
                        genes=df[df.gene_name.astype(str).str.upper().isin(['CAR3','GNAO1','OPRK1','GRIA1','TLE4'])]
                        genes.to_csv(out/'candidate_gene_markers.csv',index=False)
                        report['candidate_marker_rows']=len(genes)
    for name in ['injection_sites_info.csv','sample_info.xlsx']:
        p=atlas/name
        # File named .csv is actually an Excel workbook in this release.
        if zipfile.is_zipfile(p):
            tables=pd.read_excel(io.BytesIO(p.read_bytes()),sheet_name=None,engine='openpyxl')
        else:
            tables={p.stem:pd.read_csv(p)}
        for k,df in tables.items():
            readtab(df,k);df.to_csv(out/(k+'.csv'),index=False)
            if 'injection_id' in df.columns:
                report['injections']={'rows':len(df),'samples':int(df.sample_id.nunique()),'raw_area_labels':int(df.injection_area.nunique()),'nonmissing_extrinsic_count':int(df['total_detected_ extrinsic_cells'].notna().sum())}
    with zipfile.ZipFile(atlas/'brain_region.zip') as z:
        names=[n for n in z.namelist() if n.endswith('.json')]
        counts=Counter()
        for n in names: counts.update(str(r['region_id']) for r in json.loads(z.read(n))['regions'])
        report['geometry']={'section_files':len(names),'polygon_counts_by_region_id':dict(counts)}
    with zipfile.ZipFile(atlas/'connectome-ntp-json-corr-20240305.zip') as z:
        names=[n for n in z.namelist() if 'slice_cells_' in n and n.endswith('.json')]
        report['connectome']={'cell_files':len(names),'nonempty_cell_files':sum(bool(json.loads(z.read(n))) for n in names)}
    report['zone_mapping_status']='not established: require official projection-zone assignments or registered masks and connectivity/cell records'
    (out/'atlas_audit.json').write_text(json.dumps(report,indent=2))
    return report
audit= audit_atlas(ATLAS,BASE/'atlas_audit')
print(json.dumps({k:v for k,v in audit.items() if k!='files'},indent=2))
"""
code(audit)
md("""## 2. Código experimental autocontenido
Los modelos se entrenan con ejemplos respondibles. El monitor recurrente aprende sus trazas sin ejemplos irresolubles; los umbrales se calibran exclusivamente con datos respondibles separados. Se comparan confianza, energía temporal, control escalar, local, agrupado, invertido y desactivado. Las capas y los datos se mantienen constantes en cada ablación. El número de parámetros del hub puede variar; no se afirma igualdad exacta entre zonas.
""")
sources = {n:(SRC/n).read_text() for n in ['dataset.py','model.py','metrics.py','run_experiments.py','run_shift.py']}
s=sources['run_experiments.py']
s=s.replace("cortex=Cortex(DIM,layers=a.layers).to(dev); tf=Transformer(DIM).to(dev)", """cortex=Cortex(DIM,width=a.width,layers=a.layers).to(dev)
    target=sum(p.numel() for p in cortex.parameters())
    # Parameter match by nearest analytic count; instantiate only selected width.
    def tf_count(w):
        # two encoder layers; each has attention, two feedforward layers and layer norms
        return 2*(8*w*w+11*w)+(int((DIM+5)//6)+1+6+2)*w+2
    tf_width=min(range(8, max(16,a.width*3)+1,4),key=lambda w:abs(tf_count(w)-target))
    tf=Transformer(DIM,width=tf_width).to(dev)""")
s=s.replace("history.append(dict(epoch=epoch+1,val_loss=ce,val_accuracy=acc))","history.append(dict(epoch=epoch+1,val_loss=ce,val_accuracy=acc))\n        if (epoch+1)%10==0 or epoch==0: print('cortex' if cortex else 'transformer',epoch+1, 'val_acc',round(acc,4),flush=True)")
s=s.replace("    for z in a.zones:\n", """    with torch.no_grad():
        cal_trace=traces(cortex,cx).clamp_min(1e-9).log()
        test_trace=traces(cortex,tx).clamp_min(1e-9).log()
        m=cal_trace.mean((0,1)); sd=cal_trace.std((0,1)).clamp_min(.05)
        cs=((cal_trace-m)/sd).abs().amax((1,2))
        ts=((test_trace-m)/sd).abs().amax((1,2))
        threshold=torch.quantile(cs,.95)
        save_eval('temporal_energy',cortex(tx)[0],ts,ts>threshold,tx.new_full((len(tx),),6),threshold=float(threshold),parameters=target)
    for z in a.zones:
        print('hub zones',z,flush=True)
""")
# Same partitions for input aggregation and output routing, including nondivisible cases.
sources['model.py']=sources['model.py'].replace("idx=torch.arange(layers,device=c.device)*c.shape[1]//layers", "idx=torch.repeat_interleave(torch.arange(c.shape[1],device=c.device), torch.tensor([v.numel() for v in torch.tensor_split(torch.arange(layers),c.shape[1])],device=c.device))")
s=s.replace("out=dict(seed=seed,history=histories,metrics=res,predictions=preds)", """out=dict(seed=seed,history=histories,metrics=res,predictions=preds,
        width=a.width,transformer_width=tf_width,majority_test_accuracy=max(sum(r['truth']==k for r in data['test']) for k in (0,1))/sum(r['truth']>=0 for r in data['test']))""")
s=s.replace("(root/'results.json').write_text(json.dumps(out,indent=2))","tmp=root/'results.tmp';tmp.write_text(json.dumps(out,indent=2));tmp.replace(root/'results.json')")
sources['run_experiments.py']=s
code("sources = "+repr(sources)+"\nfor name,contents in sources.items():\n    (SRC/name).write_text(contents)\nif str(SRC) not in sys.path: sys.path.insert(0,str(SRC))\nimport importlib\nimport dataset,model,metrics,run_experiments,run_shift\nfor mod in [dataset,model,metrics,run_experiments,run_shift]: importlib.reload(mod)\nprint('Código listo')")
test=(SRC/'tests/test_v2.py').read_text().replace("if __name__=='__main__':unittest.main()","").replace("sys.path.insert(0,str(Path(__file__).resolve().parents[1]))","")
code(test+"\nresult=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestV2))\nassert result.wasSuccessful()\nfor z in [1,2,3,4,6,8]:\n    ids=torch.arange(z).float()[None,:]\n    assert torch.allclose(group(route(ids,'local',8),z),ids)")
md("""## 3. Entrenamiento GPU
La ejecución guarda cada semilla terminada en Drive. Si hay desconexión, volver a ejecutar el notebook con el mismo perfil recupera esas semillas (la semilla interrumpida se reinicia). El perfil full tiene dos anchos y cinco semillas; requiere más tiempo que el piloto. No se selecciona la mejor semilla para reportar resultados.
""")
train = """from types import SimpleNamespace
from run_experiments import run
from dataset import DIM
from model import Cortex
run_id=hashlib.sha256(json.dumps(CFG,sort_keys=True).encode()+''.join(sources.values()).encode()).hexdigest()[:12]
RUN=BASE/(PROFILE+'_'+run_id)
RUN.mkdir(exist_ok=True)
(RUN/'configuration.json').write_text(json.dumps({'profile':PROFILE,'config':CFG,'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),'scope':'V2 scaling, synthetic Boolean benchmark'},indent=2))
for name,source in sources.items(): (RUN/name).write_text(source)
for width in CFG['widths']:
    root=RUN/f'width{width}'
    root.mkdir(exist_ok=True)
    a=SimpleNamespace(**{k:v for k,v in CFG.items() if k not in ['widths','seeds']},width=width,device='cuda',out=str(root))
    p=sum(p.numel() for p in Cortex(DIM,width=width,layers=a.layers).parameters())
    print('Width',width,'cortex parameters',p)
    for seed in CFG['seeds']:
        f=root/f'seed{seed}'/'results.json'
        if f.exists():
            prior=json.loads(f.read_text())
            assert prior['seed']==seed and prior['width']==width
            print('Resume: completed',width,seed);continue
        start=time.time()
        run(seed,a)
        print('Seconds:',round(time.time()-start,1))
        torch.cuda.empty_cache()
"""
code(train)
md("""## 4. Generalización estructural y latencia medida
Prueba fuera de distribución por densidad de restricciones (13–15 en vez de 3–12), sin recalibración. Latencia GPU sincronizada para el lote de 128 ejemplos, con 10 mediciones y calentamiento; no es energía ni FLOPs. No hay ahorro físico de cómputo por enmascaramiento de pasos.
""")
code("""from model import Cortex,Hub,Transformer
from run_experiments import simulate,npy
from metrics import evaluate
from run_shift import shifted
import warnings
for width in CFG['widths']:
    for seed in CFG['seeds']:
        root=RUN/f'width{width}'/f'seed{seed}'
        if (root/'shift_latency.json').exists(): continue
        r=json.loads((root/'results.json').read_text())
        ck=torch.load(root/'models.pt',map_location='cuda',weights_only=True)
        h=torch.load(root/'hub_4.pt',map_location='cuda',weights_only=True)
        m=Cortex(DIM,width=width,layers=CFG['layers']).cuda().eval();m.load_state_dict(ck['cortex'])
        tf=Transformer(DIM,width=r['transformer_width']).cuda().eval();tf.load_state_dict(ck['transformer'])
        hub=Hub(4).cuda().eval();hub.load_state_dict(h['model'])
        rows=shifted(seed,300)
        x=torch.tensor([r['x'] for r in rows],device='cuda')
        critical=r['metrics']['local_4']['threshold']
        args=(m,x,hub,h['mean'],h['std'],h['theta'],'local')
        l,_,b,k=simulate(*args,critical=critical)
        fl,f,_,_=simulate(*args)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            ms=evaluate(rows,npy(l),npy(f),npy(b),npy(k),npy(fl))
        ms.pop('abstain_ambiguous',None)
        def latency(fn):
            with torch.no_grad():
                for _ in range(3): fn()
                times=[]
                for _ in range(10):
                    torch.cuda.synchronize();t=time.perf_counter();fn();torch.cuda.synchronize()
                    times.append((time.perf_counter()-t)*1000)
            return times
        b128=x[:128]
        lat={'local_4':latency(lambda:simulate(m,b128,hub,h['mean'],h['std'],h['theta'],'local',critical=critical)),
             'cortex':latency(lambda:m(b128)), 'transformer':latency(lambda:tf(b128))}
        report=dict(shift=ms,latency_batch128_ms=lat,shift_predictions=[{'truth':q['truth'],'kind':q['kind'],'score':float(s),'abstain':bool(a),'pred':int(p)} for q,s,a,p in zip(rows,npy(f),npy(b),npy(l).argmax(1))])
        tmp=root/'shift_latency.tmp';tmp.write_text(json.dumps(report,indent=2));tmp.replace(root/'shift_latency.json')
        del m,tf,hub,ck,h
        torch.cuda.empty_cache()
""")
md("""## 5. Resultados y descarga
Los CSV contienen métricas por semilla y agregación (media y desviación estándar entre semillas; no son intervalos de confianza). El ZIP conserva datos, pesos, predicciones, código, configuración y auditoría del atlas. No incluye los datos crudos del atlas, que permanecen en tu carpeta privada. Ejecutar incluso si una corrida se interrumpe, para conservar los resultados completados.
""")
code("""records=[]
for f in RUN.glob('width*/seed*/results.json'):
    d=json.loads(f.read_text())
    for mode,ms in d['metrics'].items():
        records.append({'width':d['width'],'seed':d['seed'],'mode':mode,'majority_chance':d['majority_test_accuracy'],**{k:v for k,v in ms.items() if isinstance(v,(int,float)) or v is None}})
assert records, 'Aún no hay semillas completadas.'
df=pd.DataFrame(records)
df.to_csv(RUN/'metrics_by_seed.csv',index=False)
cols=['answerable_accuracy','auroc','auprc','aurc','coverage','selective_risk','abstain_unanswerable','false_abstention','abstain_ambiguous','abstain_contradictory','steps']
summary=df.groupby(['width','mode'])[cols].agg(['mean','std','count'])
summary.to_csv(RUN/'summary.csv')
print(summary.loc[(slice(None),['local_4','cortex_confidence','transformer_confidence','temporal_energy']),:].to_string())
shifts=[]
for f in RUN.glob('width*/seed*/shift_latency.json'):
    r=json.loads(f.read_text())
    for mode,vals in r['latency_batch128_ms'].items():
        shifts.append({'width':int(f.parent.parent.name[5:]),'seed':int(f.parent.name[4:]),'mode':mode,'latency_batch128_ms_median':float(np.median(vals)),**(r['shift'] if mode=='local_4' else {})})
if shifts: pd.DataFrame(shifts).to_csv(RUN/'shift_latency_summary.csv',index=False)
shutil.copytree(BASE/'atlas_audit',RUN/'atlas_audit',dirs_exist_ok=True)
archive=shutil.make_archive(str(BASE/(RUN.name+'_resultados')), 'zip', root_dir=RUN)
print('ZIP:',archive)
files.download(archive)
""")

nb=dict(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.11'},'colab':{'provenance':[]},'accelerator':'GPU'},nbformat=4,nbformat_minor=5)
for i,c in enumerate(cells): c['id']=f'cell-{i:02d}'
dest=OUT/'Metaclaustrum_GPU_Colab.ipynb'
dest.write_text(json.dumps(nb,ensure_ascii=False,indent=1))
with zipfile.ZipFile(OUT/'Macaco_entradas_Colab.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name in ['brain_region.zip','cell_density.zip','cell_type.zip','connectome_template_region.zip','marker_gene.zip','slice_location.zip','connectome-ntp-json-corr-20240305.zip','injection_sites_info.csv','sample_info.xlsx','readme.txt']:
        z.write(ROOT/'upload'/name,arcname=name)
for c in cells:
    if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')
print(dest)
