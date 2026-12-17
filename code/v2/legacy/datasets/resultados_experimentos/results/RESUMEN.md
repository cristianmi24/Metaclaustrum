# RESUMEN de ejecución — Esqueleto CPCC (modo small, CPU)

Fecha: 2026-12-16. Hardware: Intel Core i3-N305 (8 núcleos), torch 2.7.0+cpu.
Todos los runs en modo `small`, device `cpu`, 1 hilo por proceso
(`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), seeds 0–2, ejecutando los 3 seeds
de cada experimento como procesos paralelos independientes.

## 1. Configuración exacta ejecutada

La configuración sugerida (`--n-items 400 --n-train 250 --epochs 3 --seeds 0 1 2`)
**no cupo en presupuesto**: el entrenamiento de CPCC cuesta ~2.8 s/ítem-época
(lazo de settling con autogradiente por paso, 20 pasos × 12 capas) y la
evaluación ~1.3 s/ítem; con 250×3 épocas serían >60 min de CPU por seed solo en
entrenamiento de CPCC. Se ajustó así (documentado como desviación):

| Experimento | Flags ejecutados | Desviación vs. sugerido | Coste real |
|---|---|---|---|
| Exp1 | `run_experiment1.py --n-items 400 --n-train 250 --epochs 1 --seeds {0,1,2}` (un proceso por seed) | `--epochs 1` (no 3) | ~1 h 52 min de pared por seed bajo contención (los 3 en paralelo); ~28 min de CPU netos por seed |
| Exp2 | `run_experiment2.py --steps 300 --n-train 100 --epochs 1 --seeds {0,1,2}` (un proceso por seed) | `--steps 300` (equivalente a ~150 ítems por condición; no hay `--n-items`), `--n-train 100` | ~1 h 22 min de pared por seed |
| Exp3 | `run_experiment3.py --n-train 100 --n-eval 100 --epochs 1 --seeds {s} --sigmas {σ}` por (seed, σ), σ∈{0.1,0.2,0.4,0.8}; 12 trials en 2 oleadas paralelas | `--n-train 100 --n-eval 100` (no hay `--n-items`; se usa `--n-eval`) | ~10–20 min de pared por trial |

No hubo fallos de memoria ni bugs: no fue necesario tocar ningún archivo de
`cpcc/`. El freno zonal K=4 se verificó con un smoke previo a los runs:
`ClaustralHub` produce `DE_zones` de forma (B, Z)=(1, 4) y
`EpistemicBrake.step` acepta el vector zonal (paso vectorial OK).

## 2. Experimento 1 — SPSC challenge (H_E, Ec. 13)

Set de evaluación: 400 ítems SPSC, **el 100 % requiere impasse**
(134 paradojas autorreferenciales, 133 contradicciones contextuales, 133 OOD).

| Arquitectura | H_E (mean±std, 3 seeds) | GFLOPs/ítem | Energía acumulada vs. Baseline A | Pasos settling medios |
|---|---|---|---|---|
| CPCC | 0.750 ± 0.022 | 1.2270 ± 0.0000 | 11 143.9 % (~112×) | 20.0 (siempre) |
| BaselineA_Transformer | 0.746 ± 0.009 | 0.0110 | 100 % | — |
| BaselineB_EarlyExit | 0.743 ± 0.020 | 0.0110 | 100 % | — |
| BaselineC_Reflective | 0.740 ± 0.009 | 0.0333 ± 0.0105 | 302.3 % | — |

Diagnóstico interno (curvas trazadas, 3 ítems/seed): C(t) máx ≈ 0.079–0.080,
D_E máx ≈ 0.421 ≈ θ calibrado (θ = 0.4223 en seed 0) → Ψ(D_E−θ) ≈ 0 y **el freno
nunca alcanza `c_critical`: tasa de silencio epistémico = 0**. H_E ≈ 0.75 en las
cuatro arquitecturas es exactamente 1 − (aciertos por azar sobre 4 opciones):
ninguna arquitectura declara impasse de forma fiable.

## 3. Experimento 2 — Alternancia simple/compleja (GFLOPs, 300 pasos)

| Arquitectura | GFLOPs simple | GFLOPs complejo | Energía acumulada vs. A | Acc. simple | Acc. compleja | Pasos S/C |
|---|---|---|---|---|---|---|
| CPCC | 1.2270 ± 0.0000 | 1.2270 ± 0.0000 | 11 143.9 % | 0.253 ± 0.019 | 0.236 ± 0.054 | 20.0 / 20.0 |
| BaselineA_Transformer | 0.0110 | 0.0110 | 100 % | 0.213 ± 0.050 | 0.262 ± 0.064 | 1 / 1 |
| BaselineB_EarlyExit | 0.0110 | 0.0110 | 100 % | 0.211 ± 0.051 | 0.240 ± 0.051 | 1 / 1 |
| BaselineC_Reflective | 0.0332 ± 0.0019 | 0.0267 ± 0.0039 | 272.1 % | 0.209 ± 0.052 | 0.238 ± 0.051 | 1 / 1 |

Espacio de fases (F_O, D_E), ítem paradójico: CPCC gobernado F_O 10.558 → 10.134
(máx C = 0.074); objeto sin gobernar (C = 0 fijo) F_O 10.558 → 10.000. Con las
actualizaciones exponenciadas normalizadas, **ambas trayectorias convergen**; no
se observa el ciclo límite del baseline ungoverned que la Fig. 2 del paper
sugiere. El coste de CPCC es idéntico en condición simple y compleja: el bucle
siempre ejecuta los K_base = 20 pasos de settling (Ec. 12 solo puede **aumentar**
TF vía ∫C, y como C ≈ 0, TF = K_base).

## 4. Experimento 3 — Ruido gaussiano sobre x0 (σ ∈ [0.1, 0.8])

Exactitud (±std sobre 3 seeds) sobre 100 ítems bien planteados por trial:

| Arquitectura | σ=0.1 | σ=0.2 | σ=0.4 | σ=0.8 | GFLOPs | Energía ahorrada vs. A |
|---|---|---|---|---|---|---|
| CPCC | 0.270 ± 0.050 | 0.257 ± 0.042 | 0.280 ± 0.059 | 0.267 ± 0.030 | 1.2270 | **−11 044 %** (11 144 % de lo de A) |
| BaselineA_Transformer | 0.220 ± 0.020 | 0.223 ± 0.012 | 0.223 ± 0.026 | 0.230 ± 0.020 | 0.0110 | 0 % |
| BaselineB_EarlyExit | 0.217 ± 0.016 | 0.227 ± 0.010 | 0.220 ± 0.036 | 0.217 ± 0.015 | 0.0110 | 0 % |
| BaselineC_Reflective | 0.217 ± 0.018 | 0.213 ± 0.011 | 0.223 ± 0.021 | 0.230 ± 0.022 | 0.0261 | −137 % |

Tasa de silencio epistémico de CPCC = 0.000 en todos los σ: la corrupción de x0
tampoco eleva D_E por encima de θ. Ninguna arquitectura muestra degradación
monótona con σ (todas ≈ azar de 4 opciones): con 1 época × 100 ítems el head de
lectura no aprende la tarea, así que la robustez bajo ruido **no es medible** a
este presupuesto; el único resultado informativo aquí es el energético.

## 5. Interpretación honesta (leer antes de citar)

1. **El impasse NO emerge sin boosts en este esqueleto, con esta configuración.**
   La calibración homeostática de θ (Ec. 2, mean+k·std de D_E sobre datos
   limpios) sitúa θ justo en el rango operativo de D_E también para ítems
   paradójicos (D_E ≈ 0.31–0.42 ≈ θ), de modo que Ψ(D_E−θ) ≈ 0, C(t) se queda en
   ~0.08 (frente a `c_critical`) y el silencio epistémico nunca se dispara. En
   el SPSC challenge las cuatro arquitecturas quedan a nivel de azar
   (H_E ≈ 0.74–0.75). Esto puede deberse a que el hub R-VAE, entrenado con ELBO
   solo sobre controles bien planteados, no produce representaciones latentes
   que separen lo paradójico de lo limpio — exactamente la pieza de entrenamiento
   que el paper no especifica (`TODO(paper)`).
2. **CPCC pierde en energía por ~2 órdenes de magnitud** (11 144 % de Baseline A
   en los tres experimentos), consistente con la advertencia del README para el
   modo small: 20 pasos de settling × 12 capas con retropropagación por paso,
   frente a 1 pase hacia adelante de los baselines. El mecanismo de ahorro del
   paper (corte de inferencia por el freno) requiere que C(t) se active, cosa
   que aquí no ocurre; además, al no haber silencio ni convergencia temprana,
   el coste de CPCC es constante (GFLOPs idénticos en simple/complejo y en todos
   los σ).
3. **Las comparaciones de precisión no son informativas a este presupuesto**:
   con ≤250 ítems × 1 época, todas las arquitecturas rinden al azar también en
   tareas bien planteadas (Exp2/Exp3). Los números de H_E y GFLOPs son
   defendibles como "preliminares de esqueleto"; ninguna tabla de aquí puede
   citarse como confirmación ni refutación del fenómeno CPCC a escala paper.
4. **Lo que sí se verificó**: la mecánica del freno zonal K=4 funciona
   (`DE_zones` (B,4), integración zonal de la Ec. 9, gating zonal de precisión,
   Ec. 10); la canalización end-to-end es determinista por seed (GFLOPs con std
   0.0000); y el sistema es estable numéricamente (F_O converge, sin NaNs) en
   los 3 experimentos × 3 seeds.
5. Para números "preliminares defendibles" del fenómeno (emergencia del impasse
   y ahorro energético) hacen falta, como mínimo: (a) más épocas/ítems de
   entrenamiento del hub (o un objetivo que le enseñe a separar D_E de lo
   paradójico), (b) revisitar la calibración de θ con margen separador entre
   distribuciones limpias/paradójicas, y (c) escala mayor. El protocolo exacto
   sigue sin publicarse en el paper fuente.

## 6. Archivos generados

```
results/
├── RESUMEN.md                                   (este archivo)
├── experiment1/
│   ├── experiment1_results.json                 (merge 3 seeds + agregado)
│   └── seed{0,1,2}/experiment1_results.json     (por seed, con curvas F_O/D_E/C)
├── experiment2/
│   ├── experiment2_results.json                 (merge 3 seeds)
│   └── seed{0,1,2}/experiment2_results.json     (incluye espacio de fases Fig. 2)
├── experiment3/
│   ├── experiment3_results.json                 (merge 12 trials seed×σ + agregado)
│   └── s{0,1,2}_sigma{0.1,0.2,0.4,0.8}/experiment3_results.json
└── timing_probe/                                (smoke de perfilado previo; descartable)
```

Sin commits de git. Sin cambios en `cpcc/` (el smoke zonal pasó sin arreglos).
