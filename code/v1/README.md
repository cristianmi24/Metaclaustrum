# scripts_y_datasets — Paquete de reproducibilidad

Carpeta autocontenida con **todos los scripts y datasets** usados en el proyecto MetaClaustrum
(verificación biológica + Claustrum Digital). Los originales permanecen en su lugar del repositorio;
aquí hay copias íntegras para revisión, publicación (Zenodo) o envío a revisores.

```
scripts_y_datasets/
├── scripts/
│   ├── verificacion_biologica/   → 1 script: auditoría de claims del paper (APIs Allen)
│   ├── descarga_macaque/         → 12 scripts: minado de APIs + descarga atlas de macaco
│   ├── verificacion_zonal_ts/    → 2 scripts: verificación del freno zonal K=4 (motor TS)
│   └── experimentos_pytorch/     → paquete cpcc completo + 3 experimentos + requirements
└── datasets/
    ├── allen_humano/             → matriz de conectoma derivada (JSON)
    ├── macaco/                   → atlas completo (653.912 células, 64 MB, 104 ficheros)
    ├── resultados_experimentos/  → resultados exps 1–3 (3 seeds × 3 arquitecturas) + timing
    └── mediciones_bio/           → RESULTADOS.md, datos medidos de receptores, logs de claims
```

---

## 1. Scripts

### `scripts/verificacion_biologica/verify_allen_data.py`
**Qué hace:** auditoría independiente de los 3 claims biológicos del paper fuente (Caro et al., CPCC)
contra APIs públicas del Allen Institute (Human Brain Atlas + Mouse Connectivity, sin autenticación).
Mide expresión de receptores (Gnao1, Oprk1, Gria1) en claustro vs. ínsula/estriado (ISH),
construye la matriz de conectoma (traçado viral) y corre el test SVD/PC y el clustering K.
**Uso:**
```bash
python verify_allen_data.py          # genera cache local (139 MB) + RESULTADOS.md/.json
```
**Resultado:** claim receptores ~3× REFUTADO (folds 0.88–3.40, n.s.); SVD/K=3 PARCIALES (96.5% con
volumen normalizado vs 58.3% crudo). Ver `datasets/mediciones_bio/RESULTADOS.md`.
**Nota:** el cache de respuestas API que genera NO está incluido (regenerable, 139 MB).

### `scripts/descarga_macaque/` (12 scripts, orden de ejecución)
| Script | Qué hace |
|---|---|
| `get_viewer_bundles.py` | Mina los bundles JS del portal MICe para descubrir endpoints internos |
| `explore_viewer.py`, `explore_macaque.py`, `explore_assets.py` | Exploración de endpoints y catálogo de assets |
| `probe_conn_api.py`, `probe_data.py` | Prueba de las 2 APIs públicas (conectividad + ómica espacial) |
| `dl_cells.py` | Descarga **653.912 células espaciales** en 44 secciones (52 MB) |
| `dl_conn_json.py`, `dl_slices.py` | Descarga conectividad (4 inyecciones retrógradas al claustro) y metadatos de secciones |
| `agg_conn.py`, `clean_matches.py`, `make_csvs.py` | Agregación, limpieza y generación de CSVs verificados (48/48 tipos celulares, 0 discrepancias) |

Fuente: datos públicos Cell 2023 + Cell 2025 (DOI 10.1016/j.cell.2025.02.037). Sin autenticación.
Lo que quedó pendiente de descarga manual (tablas suplementarias tras Cloudflare): `datasets/macaco/DESCARGA_MANUAL.md`.

### `scripts/verificacion_zonal_ts/`
| Script | Qué hace |
|---|---|
| `zonal_check.ts` | Verifica el freno zonal K=4 del motor TypeScript: C_z por zona, gating Π_l (Ecs. 8–10) |
| `trace_impasse.ts` | Traza la emergencia del impasse en modo puro: zona OOD cruza θ en t=3 (C_z=0.71>0.6) |

**Uso:** `npx tsx zonal_check.ts` desde la raíz del repo (requiere el código en `src/`).

### `scripts/experimentos_pytorch/`
Paquete `cpcc/` completo (hub claustral con cabezas zonales, freno epistémico vectorial RK4,
lattice cortical, baselines A/B/C, agente) + los 3 experimentos del paper:
| Experimento | Qué mide |
|---|---|
| `run_experiment1.py` | H_E (exactitud semántica) CPCC vs. 3 baselines, SPSC 400 ítems, 3 seeds |
| `run_experiment2.py` | Dinámica del freno (300 pasos): C(t), GFLOPs adaptativos |
| `run_experiment3.py` | Robustez a ruido (barrido σ), selectividad por zona |

**Uso:**
```bash
pip install -r requirements.txt
python run_experiment1.py --n-items 400 --n-train 250 --epochs 1 --seeds 0 1 2 --out results/experiment1
```
Resultados preliminares ya guardados en `datasets/resultados_experimentos/`.

---

## 2. Datasets

### `datasets/allen_humano/matriz_conectoma.json`
Matriz de conectoma humano derivada del Allen Human Brain Atlas (traçado viral, estructuras
claustro/ínsula/estriado). Entrada del test SVD del script de verificación.

### `datasets/macaco/` (64 MB)
Atlas de macaco descargado de APIs públicas:
- `spatial_omics/` — 653.912 células espaciales, 44 secciones, 48/48 tipos celulares verificados
- `connectivity/` — 4 inyecciones retrógradas al claustro (C075-FB, C077-FB, C080-FB, C096-CTB555)
- `MANIFEST.md` — inventario fichero por fichero · `RESUMEN.md` — hallazgos · `DESCARGA_MANUAL.md` — lo pendiente (tablas suplementarias oficiales)
- **Licencia/cita:** Cell 2023 + Cell 2025, DOI 10.1016/j.cell.2025.02.037

### `datasets/resultados_experimentos/`
Salidas JSON de los 3 experimentos (3 seeds × arquitecturas) + `timing_probe/` (medición GFLOPs)
+ `RESUMEN.md` con los números citados en el manuscrito (H_E≈0.75 preliminar, CPCC 112× GFLOPs).

### `datasets/mediciones_bio/`
- `RESULTADOS.md` / `RESULTADOS_datos.json` — veredictos de auditoría con valores medidos
  (Gnao1=11.74, Oprk1=1.93, Gria1=20.99 en CLA=583; α=1.843 → θ=1.2)
- `claim1_log.txt`, `claim2_log.txt`, `claim2b_log.txt`, `run_final_log.txt` — logs crudos de ejecución

---

## 3. Reproducibilidad de extremo a extremo

1. `python scripts/verificacion_biologica/verify_allen_data.py` → regenera todas las mediciones Allen
2. `python scripts/descarga_macaque/dl_cells.py && dl_conn_json.py && make_csvs.py` → regenera el atlas
3. `npx tsx scripts/verificacion_zonal_ts/zonal_check.ts` (en la raíz del repo) → verifica el freno zonal
4. `cd scripts/experimentos_pytorch && python run_experiment{1,2,3}.py` → regenera resultados
