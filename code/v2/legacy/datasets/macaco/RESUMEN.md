# RESUMEN — Adquisición de datos del atlas de claustrum de macaco (Cell 2025)

**Resultado global: PARCIAL (descargado)** — se obtuvo la capa de datos
cuantitativos principales por HTTP puro (sin registro, sin navegador), pero la
partición en 4 zonas del paper NO está publicada en ninguna API: requiere las
tablas suplementarias del artículo o cuenta en braindatacenter.cn
(ver `DESCARGA_MANUAL.md`).

- Fuente: https://macaque.digital-brain.cn/ (Digital Brain CEBSIT/ION, CAS)
- Paper: Lei et al., *Cell* 188(14):3863–3881.e25, 2025. DOI 10.1016/j.cell.2025.02.037
- Todo está en `replication/biological/macaque/` (detalles y URLs exactas en `MANIFEST.md`).

## Logros (datos reales, verificados)

1. **Conectividad retrógrada cruda** (`connectivity/`): 173 inyecciones
   (incluye 6 en Claustrum; 4 con datos: C075-FB, C077-FB, C080-FB,
   C096-CTB555). 113 muestras con distribución de células marcadas por sección.
   Totales claustrales: 77 518 / 151 542 / 171 483 / 96 288 células de entrada,
   con 1 204 ficheros de células por sección descargados y agregados.
2. **Los 48 tipos celulares con recuentos y densidades** (`spatial_omics/cell_types.json|csv`):
   22 glutamatérgicos (GLUT/GNB4+, GLUT/RGS6, GLUT/ZFPM2), 19 GABAérgicos
   (PVALB, SST, VIP, RELN, LAMP5, DRD2/MSN, CHC) y 7 no neuronales
   (Oligo, OPC, Astro, Microglia, Endo…), con nº de células Stereo-seq y
   densidad (células/mm²) en cla.
3. **653 912 células espaciales** (`spatial_omics/slices/T*.json`, 44 secciones
   coronales del hemisferio izquierdo, monkey_f001): cada célula con
   `{x, y, type(1–48), area=347}`, más el polígono del contorno `cla` por
   sección (`region_polygons/`). El recuento por tipo coincide EXACTAMENTE con
   los totales oficiales (check cruzado sin discrepancias).

## Qué falta

- **Composición celular POR ZONA (las 4 zonas)** y **conectividad por zona**:
  el árbol de regiones del portal no tiene subzonas de `cla`; las 4 zonas
  "projection-selective" (prefrontal / visual / memory / motor) están en el
  paper y sus tablas suplementarias mmc*.xlsx, tras Cloudflare (HTTP 403 vía
  requests). La matriz región×inyección (`matrices.json`) llega vacía.
- Ficheros primarios (expresión por gen `.txt.gz`, snRNA-seq): requieren
  `access_token` de braindatacenter.cn (login gratuito).

## Cómo integrarlo al config zonal K=4 (`replication/cpcc_pytorch/cpcc/config.py: zone_layer_ranges`)

Mientras llega la descarga manual, el mapa honesto y utilizable YA es:

1. **Cuantización por eje AP (proxy de zona)** — con los datos descargados se
   puede particionar el claustrum en 4 bandas a lo largo del eje
   antero-posterior usando `per_slice_type_counts.json` (44 secciones ya
   ordenadas: T101…T99) y obtener para cada banda Z0–Z3 la composición real de
   los 48 tipos (distribución de probabilidad sobre tipos → normalizar →
   pesos del freno zonal). Es un proxy geométrico, NO la zonificación oficial.
2. **Mapa de conectividad preferente por zona** — con `claustrum_inputs_*`:
   4 inyecciones claustrales reales (2 hemisferios, 2 trazadores). El paper
   asocia las zonas a redes (prefrontal / visual / memory / motor); cuando se
   obtenga la tabla de asignación inyección→zona, los totales por inyección ya
   descargados dan la fuerza de entrada por zona para calibrar K_z de cada
   Z0–Z3.
3. **Estructura sugerida en config.py** (sin modificar aún):
   `zone_celltype_weights: tuple[dict[str, float], ...]` (4 dicts tipo→peso,
   derivados del punto 1 o de las tablas mmc cuando estén) y
   `zone_input_gain: tuple[float, float, float, float]` (del punto 2),
   manteniendo `zone_layer_ranges` como está hasta confirmar el mapeo
   zona-atlas → Z0–Z3 (probable orden AP: Z0=anterior … Z3=posterior, a
   confirmar con Fig. del paper).
4. **Regla anti-invención**: nada de los valores de zona se parametriza hasta
   tener (a) las tablas suplementarias o (b) la definición espacial exacta de
   las zonas. El proxy AP del punto 1 debe marcarse como tal en el código
   (`# PROXY: AP-binned composition, not the paper's projection zones`).

## Próximo paso recomendado

Descarga manual (navegador) de las tablas mmc*.xlsx de ScienceDirect
(instrucciones en `DESCARGA_MANUAL.md`) o registro en braindatacenter.cn para
el dataset completo; con ello la partición oficial de 4 zonas sustituye al
proxy AP y se cierra el pipeline zona→config.
