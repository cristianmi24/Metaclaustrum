# Metaclaustrum — conectividad observada del claustro del macaco

**Fuente:** Zhiming Shen (2025), Macaque Claustrum Connectome, Single-cell, and Spatial Transcriptomics Dataset. Brain Science Data Center, Chinese Academy of Sciences. DOI: 10.12412/BSDC.1714460320.30001. Datos originales aportados por el usuario. Mantener atribución y revisar las condiciones de uso antes de publicar o redistribuir datos derivados.

## Resultado reproducible

Se volvieron a leer los JSON celulares originales del archivo reducido y se verificó que los recuentos conjuntos coincidían exactamente con la extracción previa. Se cruzó el identificador de inyección con el fichero de metadatos (171 identificadores). Coincidieron 97 de 99 identificadores observados, correspondientes a 189896 de 191478 registros. Dos identificadores sin correspondencia (1582 registros) se conservan en la matriz por inyección, pero se excluyen de la matriz por área de destino. Las 13 etiquetas de región se preservan textualmente, incluidas variantes de escritura; no son 13 regiones independientes verificadas. Se encontraron 22 registros idénticos dentro de un corte; se informa una matriz de sensibilidad que elimina esas copias exactas, sin asumir que representan neuronas duplicadas.

## Archivos

- `results/audit.json`: procedencia, integridad, cobertura y advertencias.
- `results/counts_by_sample_slice_injection_region.csv`: recuentos conjuntos, metadatos y sensibilidad a copias exactas.
- `results/injection_by_region_counts.csv`: 99 identificadores observados × 13 etiquetas originales; suma 191478.
- `results/injection_by_region_fractions.csv`: fracciones dentro de cada inyección.
- `results/injection_by_region_exact_dedup_counts.csv` y `_fractions.csv`: sensibilidad a copias exactas.
- `results/target_area_by_region_matched_counts.csv`: 66 etiquetas de área de inyección verificadas × 13 etiquetas originales; suma 189896.
- `results/target_area_by_region_matched_fractions.csv`: fracciones dentro de cada área agrupada; no controla el volumen de inyección.
- `results/injection_metadata_coverage.csv`: cobertura de las inyecciones registradas; vacío indica no observado, no cero biológico.
- `results/unmatched_injections.csv`: recuentos sin correspondencia exacta.

## Reejecución

```bash
pip install pandas openpyxl
python build_matrix.py --cells Macaco_celulas_conectividad.zip --injections injection_sites_info.csv --out results
```

## Límites científicos

Los recuentos corresponden a registros de marcaje retrógrado del archivo, no a neuronas necesariamente únicas, fuerza sináptica, conectividad bidireccional, FLN normalizado por total de células extrínsecas ni medidas absolutas entre animales. Las fracciones son descriptivas condicionadas a los registros presentes. Los ceros no prueban ausencia anatómica de conexiones. El atlas no incluye en esta extracción las cuatro zonas selectivas de proyección, ni una transformación espacial común que permita asignar las coordenadas a esas zonas. No debe confundirse la región del claustro observada con el área de inyección o con una partición funcional del modelo. Los resultados computacionales anteriores no han sido recalculados con esta matriz.
