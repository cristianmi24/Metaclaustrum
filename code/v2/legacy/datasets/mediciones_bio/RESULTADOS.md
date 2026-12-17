# RESULTADOS — Verificación con datos reales del Allen Institute (API pública)

**Script:** `verify_allen_data.py` (este directorio)
**Datos crudos:** `RESULTADOS_datos.json`, `matriz_conectoma.json`, cache HTTP en `cache/`
**Fecha de ejecución:** 2026-01-30 (los datos en la API son los publicados por el Allen Institute a la fecha)
**Claims verificados:** dos afirmaciones cuantitativas del paper CPCC (Caro et al.) sobre el claustrum.

---

## CLAIM 1 — Conectoma: SVD del tensor de conectividad claustral

> **Paper:** "Una SVD del tensor de conectividad claustral del Allen Mouse Brain Connectivity Atlas
> revela que **>87.4%** de la varianza estructural está capturada por los primeros 3 componentes principales."

### Datos descargados (API real)

| Paso | Consulta | Resultado |
|---|---|---|
| Experimentos del atlas | `model::SectionDataSet,rma::criteria,products[abbreviation$eqConnProj],[failed$eq'false']` | **2.331** SectionDataSets (wild-type, rAAV) |
| Unionizes en CLA | `model::ProjectionStructureUnionize,rma::criteria,structure[id$eq583]` | 19.427 filas |
| Experimentos con proyección real al CLA | unión de los anteriores con `projection_volume ≥ 0.01 mm³` en CLA (umbral anti-ruido; volumen del CLA ≈ 0.6 mm³) | **285** experimentos |
| Con inyección cortical (área de inyección bajo `/997/8/567/688/`, cortical plate; estimada como la estructura inyectada `is_injection=true` de mayor `projection_volume` con depth ≥ 5 — la API no expone `primary_injection_structure` para estos data sets) | `section_data_set[id$in...],[is_injection$eq'true'],rma::include,structure` | **185** experimentos |
| Unionizes destino | `section_data_set[id$in...],[is_injection$eq'false'],[hemisphere_id$eq3]` | 155.400 unionizes, **838 estructuras** destino |

Áreas inyectadas principales: VISp, VISal, VISl, MOs, SSp, SSs, MOp, ACA, RSP, PTLp, ORB, PL, AI, ECT, PERI, TEa, AUD, GU, VISC, SSp-n, etc. (lista completa en `RESULTADOS_datos.json`).

### Matriz construida (documentada)

**Filas = 185 experimentos de inyección cortical** que proyectan al CLA; **columnas = 838 estructuras destino**;
**valor = projection_density** (y como variante `normalized_projection_volume`), tomando el máximo de los unionizes
`is_injection=false`, hemisferio 3; 0 donde no hay unionize. Se excluyeron `root` (997) y `fiber tracts` (1009).
Variante agregada: media por área de inyección (filas = áreas corticales inyectadas).
La matriz completa está guardada en `matriz_conectoma.json`.

### Resultado de la SVD (varianza explicada acumulada PC1–PC3)

| Variante de la matriz | Varianza acumulada top-3 | ¿> 87.4%? |
|---|---|---|
| 185 experimentos × 838 estructuras, `projection_density` | **58.30%** | NO |
| ídem, `log1p(projection_density)` | **60.12%** | NO |
| 185 experimentos × 838 estructuras, `normalized_projection_volume` | **96.50%** | **SÍ** |
| áreas inyectadas × estructuras, `projection_density` | **78.58%** | NO |
| áreas inyectadas × estructuras, `normalized_projection_volume` | **97.99%** | **SÍ** |

### Veredicto: **CONFIRMA PARCIALMENTE (depende de la métrica)**

- Con **`normalized_projection_volume`** (volumen de proyección normalizado por el volumen de inyección — la métrica
  estándar del atlas para comparar experimentos entre sí), la varianza acumulada de los 3 primeros componentes es
  **96.5%** (experimentos) y **98.0%** (áreas inyectadas), **> 87.4%** → el claim **se cumple**.
- Con **`projection_density`** cruda (sin normalizar por inyección), la cifra es **58.3%–78.6% < 87.4%** → no se cumple.
- El paper no especifica la métrica ni el umbral de filtrado; cualquier réplica depende de esas elecciones.
  La estructura de bajo rango (≈3 dominantes) del tensor claustral es robusta con la métrica normalizada.

---

## CLAIM 2 — Receptores: premium de expresión ~3x de Gnao1/Oprk1 en claustrum

> **Paper:** "Gnao1 y Oprk1 muestran un premium de expresión de **~3x en el claustro** comparado con
> **corteza insular** y **estriado** (**p<0.001**)."

### Estructuras usadas (verificadas por API, ontología graph_id=1 / CCF)

| Región | ID | Nombre |
|---|---|---|
| Claustrum | **583** | CLA — Claustrum (`/997/8/567/688/703/583/`) |
| Corteza insular | **95** | AI — Agranular insular area (`/997/8/567/688/695/315/95/`) — es la única área insular de la ontología (sin DI/GI); hijos AId=104, AIp=111, AIv=119 |
| Estriado | **477** | STR — Striatum (`/997/8/567/623/477/`) |

### Vía (a): Allen Mouse Brain Atlas (ISH) vía `StructureUnionize` — FUNCIONA

Genes (Mus musculus): Gnao1=14457, Oprk1=18154, Gria1=14575.
Consulta de data sets: `model::SectionDataSet,rma::criteria,genes[id$eq{G}],products[abbreviation$eqMouse]`
(los data sets legacy 506–508/524–526 + series nuevas; la asociación es `genes[id$eq...]`, **plural**).
Consulta de expresión: `model::StructureUnionize,rma::criteria,section_data_set[id$in...],structure[id$in583,95,477]`.

**expression_energy media por estructura:**

| Gen | CLA | Corteza insular (AI) | Estriado (STR) | Fold CLA/AI | Fold CLA/STR |
|---|---|---|---|---|---|
| **Gnao1** (n=3 data sets con unionize) | 11.74 | 11.01 | 7.89 | **1.07** | **1.49** |
| **Oprk1** (n=2) | 1.93 | 2.20 | 0.57 | **0.88** | **3.40** |
| **Gria1** (referencia AMPA, n=2) | 20.99 | 19.84 | 19.46 | **1.06** | **1.08** |

Test de Welch entre data sets (Gnao1, n=3 por grupo): CLA vs AI **t=0.082, p=0.94**; CLA vs STR **t=0.42, p=0.70**.
(Con n=2–3 data sets por gen ningún test puede alcanzar p<0.001.)

### Vía (b): grids de expresión + máscaras del volumen de anotación CCF 2017

- Grids de energía: `http://api.brain-map.org/grid_data/download/{sds}?image_type=expression&resolution=1`
  → los grid products de ABA solo se sirven a **200 µm** (67×41×58), no a 100 µm.
- La anotación NO viene en esos zips (solo `energy.raw`/`energy.mhd`/`data_set.xml`; el parámetro
  `image_type=annotation` es ignorado). Se usó el volumen público
  `annotation_100.nrrd` (CCF ccf_2017, 132×80×114, 100 µm) de
  `download.alleninstitute.org/informatics-archive/...`; máscaras: CLA=583 (545 voxels),
  estriado = {672 CP, 477} (≈26 mm³), corteza insular = unión de las hojas de capa
  AId/AIp/AIv (120,163,344,355,314,996,328,1101,783,831,704,694,800,675,699).
- Alineamiento: cada voxel del grid 200 µm ← etiqueta mayoritaria de su bloque 2×2×2 en la anotación 100 µm
  (aproximación documentada; solo data sets con `reference_space_id=9` = P56 CCF; los rs=10 "flipped" se excluyeron).
  Test: Welch voxel-wise sobre expression_energy (voxels con energía ≥ 0).

| Gen / data set | CLA (media, n vox) | Insular (media, n vox) | Estriado (media, n vox) | Welch CLA vs insular | Welch CLA vs estriado |
|---|---|---|---|---|---|
| Gnao1 / 72081553 | 11.89 (53) | 12.90 (756) | 14.90 (2746) | **p=0.44** (CLA < insular) | **p=0.022** (CLA < estriado) |
| Gnao1 / 506 | 0.55 (59) | 1.10 (758) | 0.93 (2758) | **p=4.4e-05** (CLA MENOR — dirección contraria al claim) | p=0.0023 (CLA menor) |
| Oprk1 / 80517217 | 0.159 (49) | 0.088 (692) | 0.098 (2454) | fold 1.8x, **p=0.245 (ns)** | fold 1.6x, **p=0.31 (ns)** |
| Gria1 / 79591719 | 8.67 (51) | 9.30 (745) | 10.82 (2761) | p=0.64 | p=0.11 |

### Veredicto: **REFUTADO**

1. **El premium de ~3x frente a corteza insular no existe en los datos**: los folds CLA/insular medidos son
   1.07 (Gnao1), 0.88 (Oprk1) y 1.06 (Gria1) vía unionize, y 0.4–1.8x vía grids con máscaras.
   En Gnao1 el claustro expresan *menos* que la corteza insular (significativo en dirección contraria en sds 506, p=4.4e-5).
2. **Frente al estriado**, solo Oprk1 muestra ≈3.4x vía unionize (1.6x vía grids, no significativo); Gnao1 (1.49x) y
   Gria1 (1.08x) están lejos de 3x.
3. **p<0.001 no es reproducible**: los tests voxel-wise con los grids dan p ≥ 0.02 en el mejor caso, o significativos
   en dirección contraria; a nivel de data sets (n=2–3) es estadísticamente imposible alcanzar p<0.001.

---

## Consultas exactas usadas (reproducibilidad)

```
# Estructuras
http://api.brain-map.org/api/v2/data/query.json?criteria=model::Structure,rma::criteria,[acronym$eqCLA]
http://api.brain-map.org/api/v2/data/query.json?criteria=model::Structure,rma::criteria,[name$il'*insular*'][graph_id$eq1]

# Claim 1
...?criteria=model::SectionDataSet,rma::criteria,products[abbreviation$eqConnProj],[failed$eq'false'],rma::options[num_rows$eq2000][start_row$eq0]
...?criteria=model::ProjectionStructureUnionize,rma::criteria,structure[id$eq583],rma::options[num_rows$eq2000][start_row$eq0]
...?criteria=model::ProjectionStructureUnionize,rma::criteria,section_data_set[id$inID1,ID2,...],[is_injection$eq'true'],rma::include,structure
...?criteria=model::ProjectionStructureUnionize,rma::criteria,section_data_set[id$inID1,...],[is_injection$eq'false'],[hemisphere_id$eq3],rma::options[only$eq...]

# Claim 2 vía (a)
...?criteria=model::Gene,rma::criteria,[acronym$eqGnao1],rma::include,organism
...?criteria=model::SectionDataSet,rma::criteria,genes[id$eq14457],products[abbreviation$eqMouse]
...?criteria=model::StructureUnionize,rma::criteria,section_data_set[id$in...],structure[id$in583,95,477]

# Claim 2 vía (b)
http://api.brain-map.org/grid_data/download/{sds}?image_type=expression&resolution=1   (energy.raw 67x41x58 @200um, float32)
http://download.alleninstitute.org/informatics-archive/current-release/mouse_ccf/annotation/ccf_2017/annotation_100.nrrd
```

Notas de sintaxis de la API (halladas por prueba y error):
- Filtros múltiples: `[a$eq1][b$eq2]`; opciones múltiples: `[opt1][opt2]` (no coma ni `&`).
- Listas: `[id$in1,2,3]` **sin paréntesis** (`[id$in(1,2)]` es error de parser).
- Asociación gen→data set: `genes[id$eq...]` (plural); `gene[...]` da "Data Access error".
- `primary_injection_structure` no está disponible como include sobre `SectionDataSet` para ConnProj;
  el área de inyección se estimó de los unionizes `is_injection=true` (regla determinista documentada arriba).

## Limitaciones

- La métrica y el preprocesado exactos del paper no se publican; la conclusión del claim 1 depende de la métrica.
- "Corteza insular" en la ontología ABA1 solo existe como AI (95); en CCF 2017 se usaron las hojas AId/AIp/AIv.
- Los grids ISH solo existen a 200 µm (no 100 µm); el alineamiento grid↔CCF es por bloque 2×2×2 (aproximación).
- Varios data sets ISH legacy son reference_space 10 (L/R flipped) y se excluyeron de la vía (b).
- El p<0.001 del paper no puede reproducirse con los datos públicos disponibles (n de data sets y tests voxel-wise lo contradicen o no lo alcanzan).
