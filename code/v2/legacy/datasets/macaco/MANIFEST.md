# MANIFEST — Datos descargados del atlas de claustrum de macaco

Fecha de adquisición: 2026 (sesión de agente; ver timestamps de ficheros).
Método: HTTP puro con Python `requests` (sin JS, sin registro).
Fuente oficial: https://macaque.digital-brain.cn/ (Digital Brain CEBSIT/ION, CAS).

## Publicación de referencia

Lei Y, Liu Y, Wang M, et al. **"Single-cell spatial transcriptome atlas and
whole-brain connectivity of the macaque claustrum."** Cell 188(14):3863–3881.e25,
2025. DOI: 10.1016/j.cell.2025.02.037 (PMID: 40185102).

## Licencia y citación obligatoria

Según la página de licencias del portal (`https://macaque.digital-brain.cn/legal`,
texto embebido en el bundle `js_legal.js`):

> When using specific dataset please cite the publication and state that
> "the data are available from Institute of Neuroscience, Center for Excellence
> in Brain Science and Intelligence Technology, CAS (https://www.digital-brain.cn)".
> For macaque single-cell spatial transcriptomics atlas data: Chen, Ao, et al.
> "Single-cell spatial transcriptome reveals cell-type organization in the
> macaque cortex." Cell (2023). https://doi.org/10.1016/j.cell.2023.06.009

No se declara una licencia abierta tipo CC en el portal; el uso está condicionado
a citar la publicación y la procedencia (CCS CAS / ION). Los ficheros de
descarga a grane&#x6c;a (Stereo-seq completos) exigen cuenta en
https://www.braindatacenter.cn (ver DESCARGA_MANUAL.md).

## 1. Conectividad (visitor "Whole-brain Connectivity of Monkey Claustrum")

API pública (backend Go, sin autenticación):
`https://macaque.digital-brain.cn/Connectivity-Atlas/cla/srv/api/v0/`

| Fichero local | URL fuente | Contenido |
|---|---|---|
| `connectivity/injections.json` | `.../srv/api/v0/json/injections.json` | 173 inyecciones de trazador retrógrado (148 corticales + 15 subcorticales + 6 entradas en Claustrum). Campos: injection_id, sample_id, injection_area, tracer (CTB555/CTB647/FB), hemisferio, capa, fechas, slice central. |
| `connectivity/samples.json` | `.../srv/api/v0/json/samples.json` | 113 muestras (~11.7 MB). Por muestra: lista de secciones coronales con imágenes DZI, tamaño, y campo `distribution` = nº de células retrogradamente marcadas por inyección en cada sección. |
| `connectivity/template_region.json` | `.../srv/api/v0/json/template_region.json` | Regiones del atlas plantilla; incluye `Cla-s` (region_id 139, malla `139.stl`). |
| `connectivity/matrices.json` | `.../srv/api/v0/json/matrices.json` | Claves Matrix_lgFLN / Matrix_sup / Matrix_total — **vacías** (`{}`) en el servidor (los valores de matriz no se sirven por esta API; ver DESCARGA_MANUAL.md). |
| `connectivity/claustrum_inputs_totals.json` | derivado | Total de células marcadas por inyección, agregado de `distribution` sobre todas las secciones. |
| `connectivity/claustrum_inputs_region_counts.json` | derivado (1 204 ficheros `cell/*.json`) | Nº de células marcadas por `region_name` para cada inyección claustral. |
| `connectivity/claustrum_inputs_summary.csv` | derivado | Resumen CSV de las inyecciones claustrales. |

URL de células por sección (formato por célula: `{injection_id, x, y, rx, ry, cell_area, region_name}`):
`https://macaque.digital-brain.cn/Connectivity-Atlas/cla/srv/api/v0/cell/{sample}/slice_cells_{sample}_{NNN}_20240517.json`

### Inyecciones en claustrum presentes con datos

| injection_id | muestra | hemiesp. | trazador | células marcadas (todas) |
|---|---|---|---|---|
| C075-Claustrum-FB | C075 | L | FB | 77 518 |
| C077-Claustrum-FB | C077 | R | FB | 151 542 |
| C080-Claustrum-FB | C080 | R | FB | 171 483 |
| C096-Claustrum-CTB555 | C096 | L | CTB555 | 96 288 |

Sin datos en el servidor: C114-Claustrum-CTB555 y C119-Claustrum-FB (sus
muestras no están en `samples.json`).

**Limitación importante**: en las muestras NTP la mayoría de células llevan
`region_name = "background"` (regiones corticales no anotadas por sección);
solo estructuras como `L-INS-s`, `L-Cla-s`, `R-Cla-s`, `R-INS-s` aparecen
anotadas. La descomposición regional fina (matriz región × inyección) NO está
descargable por esta API (matrices vacías).

## 2. Spatial transcriptomics (visor "Claustrum Spatial Transcriptome Atlas")

API pública (backend Rails/JSON, sin autenticación):
`https://macaque.digital-brain.cn/spatial-omics/cla/cell/`

| Fichero local | URL fuente | Contenido |
|---|---|---|
| `spatial_omics/cell_types.json` / `.csv` | `.../cla/cell/api/v1/samples/cells/types` | **Los 48 tipos celulares** (id, tipo `MARCA/subtipo/N`, subclase, clase, nº de células en Stereo-seq, densidad células/mm² en `cla`). 22 glutamatérgicos (GLUT/…), 19 GABAérgicos (GABA/…), 7 no neuronales. |
| `spatial_omics/samples.json` | `.../cla/cell/api/v1/samples/` | 1 muestra pública (monkey_f001, hemisferio L, 44 secciones T101–T99) con metadatos, imágenes DZI, tipos presentes por sección y `ebz` (tamaño de bin). |
| `spatial_omics/regions.json` | `.../cla/cell/api/v1/regions/` | Árbol de regiones del atlas espacial: `subcortex > cla` (region_id 347). **No contiene subzonas**. |
| `spatial_omics/slices/T*.json` (44 ficheros) | `.../cla/cell/{Tnn}.json` | Por sección: lista de células `{id, area:"347", x, y, type}`. Total 653 912 células con tipo (1–48) y coordenadas 2D. |
| `spatial_omics/slices/per_slice_type_counts.json` | derivado | Recuento de cada tipo por sección + bounding box de la nube de células. |
| `spatial_omics/slices/total_type_counts.json` | derivado | Recuento total por tipo (653 912 células). |
| `spatial_omics/region_polygons/*.json` (44) | `.../cla/cell/brain_region_{Tnn}_...json` | Polígono(s) del contorno `cla` (region_id 347) por sección + metadatos de alineación (`sec_para`). |

Los ficheros `total_gene_*.txt.gz` (matriz de expresión por gen) existen en el
servidor de datos pero **requieren token** (login en braindatacenter.cn).

## Integridad

- Todas las descargas HTTP 200; los JSON se validaron con `json.loads`.
- Recuentos cruzados: 48/48 tipos presentes en las 44 secciones; sumas por
  tipo en `per_slice_type_counts.json` coinciden con `cell_types.json`
  (comparar `total_type_counts.json` contra campo `count` de cada tipo).
- Nada de este contenido ha sido generado ni inferido: todos los ficheros son
  copias literales del servidor o agregaciones aritméticas de los mismos.
