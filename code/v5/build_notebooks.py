from pathlib import Path
import json, uuid, ast
O=Path('../output')
O.mkdir(exist_ok=True)
def md(s):return {'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True),'id':uuid.uuid4().hex[:8]}
def code(s):
    ast.parse('\n'.join(l for l in s.splitlines() if not l.startswith('%')))
    return {'cell_type':'code','metadata':{},'source':s.splitlines(keepends=True),'execution_count':None,'outputs':[],'id':uuid.uuid4().hex[:8]}
setup= r'''from google.colab import drive, files
from pathlib import Path
import os, sys, subprocess, zipfile, shutil, hashlib, json
drive.mount('/content/drive')
DRIVE=Path('/content/drive/MyDrive')
NAME='Metaclaustrum_V5_Experimentos.zip'
ARCHIVE=DRIVE/NAME
if not ARCHIVE.is_file():
    candidates=list(DRIVE.rglob(NAME))
    if len(candidates)==1: ARCHIVE=candidates[0]
    else:
        print('Selecciona el ZIP V5 de experimentos (no es el ZIP de resultados V4).')
        uploaded=files.upload()
        names=[n for n in uploaded if n==NAME]
        if len(names)!=1: raise ValueError('Sube exactamente '+NAME)
        ARCHIVE=Path('/content')/NAME
        if not ARCHIVE.exists(): ARCHIVE.write_bytes(uploaded[NAME])
        del uploaded
        shutil.copy2(ARCHIVE,DRIVE/NAME)
assert zipfile.is_zipfile(ARCHIVE), 'ZIP inválido'
BASE=Path('/content/Metaclaustrum_V5')
BASE.mkdir(exist_ok=True)
with zipfile.ZipFile(ARCHIVE) as z:
    assert z.testzip() is None
    z.extractall(BASE)
os.chdir(BASE)
for line in (BASE/'SHA256SUMS.txt').read_text().splitlines():
    expected, name=line.split('  ',1)
    assert hashlib.sha256((BASE/name).read_bytes()).hexdigest()==expected,name
ROOT=DRIVE/'Metaclaustrum_V5_GPU'
ROOT.mkdir(exist_ok=True)
MATRIX=BASE/'data/atlas/exploratory_doubly_stochastic_routing.csv'
def run(*args):
    cmd=[sys.executable,'-u',*map(str,args)]
    print('Ejecutando:', ' '.join(cmd),flush=True)
    subprocess.run(cmd,cwd=BASE,check=True)
import torch
assert torch.cuda.is_available(),'Activa Entorno de ejecución > Cambiar tipo de entorno > GPU'
print(torch.cuda.get_device_name(),torch.__version__, 'Resultados:',ROOT)
'''
def export(name,folders):
    return f'''# Se puede ejecutar también para recuperar los resultados parciales.
DEST=Path('/content/{name}.zip')
folders={[str(f) for f in folders]!r}
excluded={{'.pt','.bin','.safetensors','.npz','.joblib'}}
with zipfile.ZipFile(DEST,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for sub in folders:
        folder=ROOT/sub
        if not folder.exists(): continue
        for f in sorted(folder.rglob('*')):
            if f.is_file() and f.suffix not in excluded:
                z.write(f,str(f.relative_to(ROOT)))
    z.write(BASE/'PROTOCOL.md','PROTOCOL.md')
    z.write(BASE/'SHA256SUMS.txt','INPUT_SHA256SUMS.txt')
assert zipfile.ZipFile(DEST).testzip() is None
shutil.copy2(DEST,ROOT/DEST.name)
print('ZIP guardado:',ROOT/DEST.name,round(DEST.stat().st_size/1024**2,2),'MB')
files.download(str(DEST))
'''
n1=[md('# Metaclaustrum V5 — 01 | Contradicciones, causalidad y robustez\nEjecuta las celdas en orden con una GPU. Sube el ZIP de experimentos a MyDrive o selecciónalo en la primera celda. Los archivos terminados quedan en Drive. No cambies semillas, épocas ni modos tras ver las pruebas.'),code(setup),md('## 1. Prueba de funcionamiento (no son resultados científicos)'),code("""run('synthetic.py','--out','/content/v5_smoke_data','--smoke')
run('train.py','--task','synthetic','--data','/content/v5_smoke_data','--matrix',MATRIX,'--out','/content/v5_smoke','--seeds',0,'--modes','atlas_adaptive','uniform_adaptive','--epochs',1,'--width',24,'--batch',32)
run('analyze.py','--results','/content/v5_smoke','--bootstrap',10)
print('Smoke test completado. No se incluirá en los resultados.')"""),md('## 2. Entrenamiento completo: 5 semillas, 7 condiciones'),code("""run('train.py','--task','synthetic','--data',BASE/'data/synthetic','--matrix',MATRIX,'--out',ROOT/'synthetic','--seeds',0,1,2,3,4,'--epochs',25,'--batch',256,'--width',96)"""),md('## 3. Contrastes estadísticos y exportación'),code("""run('synthetic_baselines.py','--data',BASE/'data/synthetic','--out',ROOT/'synthetic_baselines','--seeds',0,1,2,3,4)
run('analyze.py','--results',ROOT/'synthetic')
import pandas as pd
m=pd.read_csv(ROOT/'synthetic'/'metrics.csv')
display(m[m['split'].isin(['test','ood','counterfactual'])].groupby(['split','mode'])[['auroc','risk_at_85','contradictory_one_vs_rest_auroc']].mean())"""),code(export('Metaclaustrum_V5_01_resultados',['synthetic','synthetic_baselines']))]
n2=[md('# Metaclaustrum V5 — 02 | ProofWriter y DeBERTa\nEjecuta con GPU. Reutiliza el ZIP de experimentos en Drive. Este notebook usa etiquetas de desconocimiento para todos los modelos V5, no es la hipótesis clean-only de V4. La extracción de características es reutilizable; no se descargan datos del atlas.'),code(setup),md('## 1. Dependencias y preflight del tokenizador\nVersiones fijadas y tokenizador lento para evitar el fallo SentencePiece/Protobuf de V4. Se usan subprocess nuevos; no es necesario reiniciar el kernel.'),code("""%pip install -q transformers==4.57.3 sentencepiece==0.2.1
run('extract_features.py','--data',BASE/'data/proofwriter','--out',ROOT/'features','--probe')"""),md('## 2. Extraer características textuales congeladas (caché en Drive)'),code("""run('extract_features.py','--data',BASE/'data/proofwriter','--out',ROOT/'features','--batch',32,'--max-length',384)"""),md('## 3. Entrenar las siete variantes, cinco semillas'),code("""run('train.py','--task','external','--data',BASE/'data/proofwriter','--features',ROOT/'features','--matrix',MATRIX,'--out',ROOT/'external','--seeds',0,1,2,3,4,'--epochs',25,'--batch',256,'--width',96)
run('analyze.py','--results',ROOT/'external')"""),md('## 4. Comparador DeBERTa supervisado de tres clases (3 semillas)\nCada semilla se guarda por separado. Si Colab se interrumpe, vuelve a ejecutar esta celda para continuar. El entrenamiento puede tardar bastante más que los cabezales congelados.'),code("""for seed in [0,1,2]:
    out=ROOT/'deberta_supervised'/f'seed{seed}'
    if (out/f'DONE_seed{seed}.json').exists():
        print('Semilla terminada:',seed)
        continue
    run('train_transformer.py','--data',BASE/'data/proofwriter','--out',out,'--seeds',seed,'--epochs',3,'--batch',16,'--max-length',384,'--three-class')
import pandas as pd
frames=[pd.read_csv(f) for f in sorted((ROOT/'deberta_supervised').glob('seed*/metrics.csv'))]
pd.concat(frames,ignore_index=True).to_csv(ROOT/'deberta_supervised'/'metrics.csv',index=False)
display(pd.concat(frames,ignore_index=True))"""),md('## 5. Exportar y enviar este ZIP al chat\nSe exportan predicciones, calibración, métricas, metadatos, y contrastes. Los pesos y características grandes permanecen en Drive.'),code(export('Metaclaustrum_V5_02_resultados',['external','deberta_supervised','features']))]
for name,cells in [('Metaclaustrum_V5_01_Sintetico.ipynb',n1),('Metaclaustrum_V5_02_ProofWriter.ipynb',n2)]:
    notebook={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'accelerator':'GPU','colab':{'provenance':[]}},'nbformat':4,'nbformat_minor':5}
    (O/name).write_text(json.dumps(notebook,ensure_ascii=False,indent=2))
