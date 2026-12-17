# Metaclaustrum V2 — paquete de investigación
**Autores indicados para el manuscrito:** Manuel Caro y Ana Otalvaro.

Esta versión es una **reformulación experimental**, no una reproducción exacta de la arquitectura CPCC original de 7.6e8 parámetros ni una validación de zonas anatómicas reales. Mantiene los datos y scripts V1 en `legacy/`. Los resultados V1 no se mezclan con V2.

## Ejecución
Python 3.10+; para replicar la ejecución CPU se utilizó Python 3.12 y PyTorch 2.16.0+cpu. Instale las dependencias según la plataforma:
```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_experiments.py --train 2400 --val 300 --test 600 --epochs 35 --hub-epochs 16 --layers 8 --zones 1 2 4 8 --seeds 0 1 2 --threads 2 --out results/v2_reproduction
python run_shift.py --run results/v2_reproduction
python benchmark_latency.py --run results/v2_reproduction
OPENBLAS_NUM_THREADS=1 python audit_biology.py --bootstrap 100
```
No necesita descargar corpus para la prueba lógica. Puede usar CUDA con `--device cuda`; la comparación publicada aquí es CPU y los resultados pueden variar ligeramente por hardware y versión. Use un directorio de salida nuevo para no sobrescribir la evidencia entregada.

## Archivos
- `dataset.py`: generador de sistemas de restricciones binarias; oráculo exhaustivo independiente y conjuntos disjuntos por sistema (sin acceso al oráculo durante inferencia); opciones semánticas verdadera/falsa visibles como mapeo de clases y abstención separada; prueba balanceada.
- `model.py`: red cortical diferenciable de ocho niveles con errores entre capas, prior superior, actualizaciones de gradiente local exactas, hub recurrente variacional por canal, integración exponencial exacta y enrutamiento local/global/rotado.
- `run_experiments.py`: entrenamiento limpio, mejor checkpoint por pérdida de validación, calibración independiente en controles limpios, test sin reajuste; comparación 1, 2, 4, 8 zonas, enrutamiento invertido, desactivado, confianza cortical y Transformer compacto, ruido gaussiano.
- `run_shift.py`: evaluación con 13–15 restricciones no observadas en entrenamiento (3–12); pesos y umbrales congelados.
- `benchmark_latency.py`: medición CPU por elemento, con calentamiento y orden rotado, sin extrapolar consumo energético.
- `metrics.py`: AUROC, AUPRC, AURC, exactitud en casos resolubles, cobertura, riesgo selectivo, abstención correcta e incorrecta y pasos lógicos. El riesgo penaliza cualquier respuesta a una pregunta no resoluble. AURC ranking diagnóstico de horizonte fijo; decisión real puede finalizar antes.
- `audit_biology.py`: SVD centrada/no centrada de la matriz de densidad de ratón; bootstrap descriptivo por filas.
- `tests/`: pruebas de separación, oráculo, gradiente analítico, conectividad de gradientes y funcionamiento del freno sobre estímulo artificial.
- `results/v2/`: datos generados, historial, métricas, predicciones por elemento, checkpoints y configuración por semilla; `summary.json` agrega semillas.
- `results/biology_offline.json`: auditoría offline de la matriz suministrada.
- `legacy/`: datos y scripts originales sin cambiar; el archivo denominado allen_humano contiene matriz de ratón según los metadatos y procedimiento de procedencia. No es matriz humana. El cache completo de Allen no se adjuntó. Los scripts de adquisición históricos pueden necesitar red, rutas y servicios vigentes. El export original de experimentos V1 tiene una estructura plana que requiere restaurar la carpeta experiments para reproducir sus imports.

## Decisiones y límites
1. La versión V2 elimina el error de sobrescritura de la pérdida: la CE y la reconstrucción cortical forman una suma explícita. El hub se entrena aparte; no se duplica ningún parámetro en el optimizador.
2. Los gradientes corticales son diferenciables y se verifican con autograd. El criterio de parada es RMS de gradiente absoluto, no una razón consigo misma.
3. Los cuatro canales son una hipótesis de ingeniería inspirada en el atlas, no zonas anatómicas identificadas. El control invertido no equivale a una matriz anatómica aleatoria; son comparaciones de enrutamiento.
4. Umbral del monitor por canal: percentil 80 de puntuaciones en calibración limpia; umbral de decisión: percentil 95 del máximo integrado en la misma calibración. No se usan etiquetas de impasse para entrenar ni para calibrar. No hay boosts por categoría.
5. Las muestras se procesan por lotes; el enmascaramiento simula parada lógica pero no elimina el trabajo de GPU/CPU para elementos inactivos. No se afirma ahorro energético ni se comparan GFLOPs con V1.
6. Los datos son estructurados, no lenguaje natural ni una validación de alucinaciones en LLM. La comparación por número de canales usa la misma corteza pero distintos parámetros del hub; el Transformer no está igualado en parámetros. La prueba de ruido y la de densidad son exploratorias.
7. El manuscrito reporta lo observado (incluidos resultados desfavorables). Para NMI se necesita generalización externa, comparación de cómputo igualada, más semillas, intervalos pareados y confirmación de afiliaciones/declaraciones.

Los resultados anteriores nunca se sustituyen por valores nuevos sin una ejecución registrada.
