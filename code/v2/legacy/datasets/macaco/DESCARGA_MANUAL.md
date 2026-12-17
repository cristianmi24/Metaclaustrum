# DESCARGA MANUAL — Lo que NO es accesible sin registro / JS (no inventado)

Estado de la adquisición automatizada (Python requests, sin navegador):
- ✅ Conectividad retrograda cruda y metadatos (ver MANIFEST.md).
- ✅ 48 tipos celulares + 653 912 células espaciales (tipo + coordenadas) en 44 secciones.
- ❌ **Composición celular por ZONA (las 4 zonas del paper)** — no expuesta por ninguna API pública del portal.
- ❌ **Conectividad por zona** (matriz región × zona de inyección claustral).
- ❌ Matriz de conectividad región × inyección completa (`matrices.json` llega vacía).
- ❌ Ficheros primarios Stereo-seq / snRNA-seq a grane&#x6c;a (matrices de expresión, h5ad, etc.).

El portal NO define las 4 zonas programáticamente: el árbol de regiones solo
contiene `cla` (region_id 347) sin subdivisiones, y las 4 "projection-selective
zones" del paper (conectividad preferente con redes **prefrontal, visual,
memory-related y motora**) están descritas en el artículo y sus tablas
suplementarias, que están tras Cloudflare (cell.com / sciencedirect.com
devuelven HTTP 403 a clientes sin navegador).

## Qué tabla necesitamos exactamente

Del suplemento de Lei et al., Cell 2025 (DOI 10.1016/j.cell.2025.02.037):

1. **Tabla de composición por zona**: para cada una de las 4 zonas
   (p. ej., "Zone 1–4" o como las nombren los autores), nº/porcentaje de las
   48 tipos celulares (o al menos de las subclases Excit/GABA/no-neuronal).
   Suele ser una tabla suplementaria Excel (formato mmc*.xlsx en ScienceDirect).
2. **Tabla de conectividad por zona**: para cada zona, las regiones diana con
   su fracción de células retrógradamente marcadas (FLN o recuentos), o la
   matriz zona × región.
3. Si las zonas están definidas espacialmente: los cortes/coordenadas que
   delimitan cada zona (p. ej., rangos de secciones TNN o ejes medial-lateral /
   dorsal-ventral) para poder reproducir la partición con los datos que ya
   tenemos.

## URLs exactas para la descarga manual

### Artículo y suplementos (requiere navegador; Cloudflare)
- Artículo (HTML): https://www.cell.com/cell/fulltext/S0092-8674(25)00273-9
- Artículo (PDF viewer): https://www.cell.com/action/showPdf?pii=S0092-8674%2825%2900273-9
- ScienceDirect (con enlaces "Supplementary material" mmc*.xlsx):
  https://www.sciencedirect.com/science/article/pii/S0092867425002739
- PubMed (acceso gratuito al abstract y enlaces): https://pubmed.ncbi.nlm.nih.gov/40185102/

### Datos primarios (requiere registro gratuito)
- Portal de descarga del artículo: https://macaque.digital-brain.cn/claustrum
  → tarjetas "Whole-brain Connectivity of Monkey Claustrum" y
  "Claustrum Spatial Transcriptome Atlas" → botón Download.
- Dataset de transcriptómica espacial de macaco en Brain Science Data Center
  (ID interno del portal): https://www.braindatacenter.cn/datacenter/web/#/dataSet/details?id=1663381185152036865
- DOI CSTR de los datasets (resuelven a braindatacenter):
  - Conectividad/cromatina accesible: https://cstr.cn/33145.11.BSDC.1712543826.1775452935091625986
    (→ dataset id=1777893671145807873)
  - Otro dataset enlazado en el visor: https://cstr.cn/33145.11.BSDC.1699432473.1712760331765706754
    (→ dataset id=1781218410903871489)
- Registro: crear cuenta en https://www.braindatacenter.cn/ . Los ficheros de
  descarga se sirven con un `access_token` de sesión en la URL, p. ej.:
  `https://www.braindatacenter.cn/resource/1629164258869/dataset/<...>/stereoseq/celltypeTransfer/<access_token>/<fichero>.tsv.gz`
  (sin token el servidor responde `{"code":50006,"message":"用户未登录, 请先登录"}` = "no autenticado").
- Contacto alternativo declarado por el portal: digitalbrain@ion.ac.cn /
  https://www.digital-brain.cn/contact?from=macaque_spatial_omics

## Pasos de descarga manual recomendados

1. Abrir en navegador la página de ScienceDirect del artículo y expandir
   "Supplementary material"; descargar las tablas mmc*.xlsx (buscar la que
   contenga la composición por zona y la de conectividad por zona).
2. Si las tablas no bastan, registrarse en braindatacenter.cn, ir al dataset
   del portal (`id=1663381185152036865` vía el botón Download del visor
   "Claustrum Spatial Transcriptome Atlas") y descargar:
   - el fichero de anotación de tipos por célula con zona (si existe), y/o
   - `celltypeTransfer` TSV, y la matriz de conectividad exportada del visor
     "Whole-brain Connectivity" (la web permite descargar la matriz interactiva).
3. Guardar los ficheros en `replication/biological/macaque/` y actualizar
   `MANIFEST.md` con URL exacta, fecha y licencia/citación.

## Qué NO debemos hacer

No reconstruir "las 4 zonas" a mano a partir de suposiciones: la única
definición publicada de las zonas es del paper (zonas de proyección-selectivas
prefrontal / visual / memory / motor). Mientras no se obtenga la tabla o la
definición espacial, cualquier asignación zona→(tipos, conectividad) sería una
invención. Los datos descargados permiten, como máximo, calcular composición
por SECCIÓN (eje AP) y conectividad total por inyección claustral (ver RESUMEN.md).
