# CPCC-PyTorch — Esqueleto de reimplementación independiente

Reimplementación en PyTorch del framework **CPCC (Cortico-Claustrum Predictive
Coding)** descrito en el manuscrito *“Endogenous Metacognitive Governance via
Cortico-Claustrum Predictive Coding Loops”* (Caro et al., manuscrito en
`../../scratch/full_paper_text.txt`).

## ⚠️ Estado del proyecto (leer primero)

1. **Reimplementación independiente, NO réplica exacta.** El manuscrito declara
   (Sección *Data and Code Availability*) que el código oficial vive en
   `github.com/edutlan/cpcc-metacognition-core` y en Zenodo; sin embargo, **ese
   repositorio no está disponible públicamente ni forma parte de este árbol de
   trabajo**, y no se ha podido verificar. Nada de este directorio fue derivado
   de código original: todo es reconstrucción a partir de las ecuaciones 1–14
   del texto.
2. **El paper no publica el generador del dataset SPSC** (5.000 ítems con
   paradojas autorreferenciales, contradicciones irresolubles y prompts OOD).
   `cpcc/spsc_generator.py` es una **propuesta operacional propia**, no el
   generador original. Igualmente, `M_syntax` y `M_epistemic` (Ec. 13) no están
   operacionalizadas en el paper; en `cpcc/metrics.py` se proponen y documentan
   implementaciones concretas (checker de gramática + verificador lógico sobre
   etiquetas del dataset).
3. **Los hiperparámetros no especificados en el paper** (dimensiones `d_l`,
   forma exacta de `g_l`, `β_l`, `γ`, `λ`, `K_base`, `τ_c`, `α`, `η_0`,
   constantes de expresión génica, etc.) están marcados con `TODO(paper)` en el
   código y son configurables desde `cpcc/config.CPCCConfig`. Los valores por
   defecto son supuestos explícitos, no datos del paper.
4. Los resultados numéricos de este esqueleto **no** deben esperarse iguales a
   los del paper (p. ej. H_E = 0.0 %, −65.2 % de energía): dependen de los
   supuestos anteriores y del entrenamiento real, que aquí solo está esbozado.
   En concreto, en modo `small` **el CPCC sin entrenar cuesta MÁS GFLOPs por
   episodio que los baselines** (20 pasos de settling × 12 capas con
   retropropagación por paso), lo inverso a la Tabla 1 del paper; los ahorros
   del paper requieren el sistema completo entrenado a escala `paper`, cuyo
   protocolo de entrenamiento no se publica (`TODO(paper)`).

## Requisitos de hardware

| Modo (`CPCCConfig.mode`) | Parámetros aprox. | Hardware |
|---|---|---|
| `"small"` | ~10⁵–10⁶ | CPU / laptop; útil para tests y depuración |
| `"paper"` | ~7.6×10⁸ | GPU A100/H100 (40–80 GB) recomendada; el bucle de inferencia con autogradiente por paso de settling no cabe cómodamente en GPUs de consumo |

Estimación de escala modo `paper`: L=12 capas × (bloque multi-head attention
4·d² + MLP generativo 2·d²) con d≈3256 ⇒ ≈7.4×10⁸ parámetros. La composición
exacta de los 7.6×10⁸ del paper no se publica (`TODO(paper)`).

## Estructura

```
cpcc_pytorch/
├── README.md
├── requirements.txt
├── cpcc/
│   ├── __init__.py
│   ├── config.py            # CPCCConfig: TODO el sistema parametrizable
│   ├── cortical_lattice.py  # PredictiveCodingNet — Ecs. 3–6 (objeto nivel)
│   ├── l6_sensors.py        # L6Car3SensorBank — Ec. 1 (sensores virtuales)
│   ├── claustral_hub.py     # ClaustralHub (R-VAE K=3) — Ecs. 7–8
│   ├── epistemic_brake.py   # EpistemicBrake — Ecs. 2, 9–12 (freno epistémico)
│   ├── spsc_generator.py    # Generador SPSC (propuesta operacional)
│   ├── metrics.py           # H_E (Ec. 13), M_syntax, M_epistemic, FLOPs
│   ├── baselines.py         # Baselines A/B/C del paper (Secc. 4.1)
│   └── agent.py             # CPCCAgent: integra objeto+meta nivel en bucle
└── experiments/
    ├── common.py            # seeds, E/S JSON, utilidades compartidas
    ├── run_experiment1.py   # SPSC challenge (Figuras 1; Tabla 1: H_E)
    ├── run_experiment2.py   # Alternancia simple/compleja + GFLOPs (Fig. 2)
    └── run_experiment3.py   # Ruido gaussiano σ∈[0.1,0.8] sobre x0 (Fig. 3)
```

## Instalación y ejecución

```bash
python -m venv .venv && source .venv/bin/activate   # o .venv\Scripts\activate en Windows
pip install -r requirements.txt

# Smoke test rápido (modo small, CPU):
python experiments/run_experiment1.py --n-items 200 --small

# Experimentos completos (modo small):
python experiments/run_experiment1.py --seeds 0 1 2
python experiments/run_experiment2.py --steps 4000
python experiments/run_experiment3.py --sigmas 0.1 0.2 0.4 0.8
```

Los resultados se escriben en `results/` (JSON con métricas agregadas y
trayectorias F_O / D_E / C(t) para reproducir las Figuras 1–3).

Para escala paper: `CPCCConfig(mode="paper")` en código, o
`--mode paper` donde se indique. **Requiere GPU A100/H100** y ajustar
`batch_size`; no probado en este esqueleto.

## Diseño clave y correspondencia con las ecuaciones

| Módulo | Ecuación | Nota |
|---|---|---|
| `L6Car3SensorBank` | Ec. 1 | Integración exponencial con `τ_adapt=120 ms`; muestreo 10 Hz (Secc. 4.1) |
| `EpistemicBrake.homeostatic_threshold` | Ec. 2 | `θ = α·[(Gnao1+Oprk1)/Gria1]⁻¹`; calibrado a θ=1.2 (Fig. 1) |
| `PredictiveCodingNet` | Ecs. 3–6 | `g_l` MLPs por capa, Π_l diagonales aprendibles, descenso de gradiente sobre F_O con actualización exponencial |
| `ClaustralHub` | Ecs. 7–8 | R-VAE GRU, K=3, reparameterización real, D_E = KL analítica vs N(0,I). **Extensión zonal**: cabezas por zona → `DE_zones` (B, Z) |
| `EpistemicBrake.step` | Ec. 9 | ODE `τ_c Ċ = −C + Ψ(D_E−θ)`, integrador RK4 (o Euler). **Zonal**: una C_z por zona (K=4); `C` = max_z C_z |
| `EpistemicBrake.rescale_precision` | Ec. 10 | `Π_l = Π_basal·exp(−β_l·C_z)` — cada capa es gateada por la C_z de su zona |
| `EpistemicBrake.eta` | Ec. 11 | `η = η_0/(1+γ·C)` |
| `EpistemicBrake.time_allocation` | Ec. 12 | `TF = K_base·(1+λ·∫C dt)` |
| `metrics.hallucination_index` | Ec. 13 | `H_E = (1/N)·Σ I(M_syntax ∧ ¬M_epistemic)` |

**El freno epistémico no tiene boosts artificiales**: C(t) emerge exclusivamente
de la dinámica D_E(t)−θ (Ec. 9); no hay umbrales heurísticos inyectados por
tarea ni señales de etiqueta durante la inferencia.

## Freno zonal (K=4) — extensión original

Extensión implementada sobre el paper fuente (que usa un escalar C(t)): **cuatro
zonas claustrales**, inspiradas en el atlas claustral de macaco (Cell 2025: 4
zonas con composición celular y conectividad preferencial distintas), cada una
gatea una clase de error cortical:

| Zona | Capas (0-based) | Clase de error |
|---|---|---|
| Z0 sensorial | 0–3 | errores sensoriales primarios |
| Z1 semántica | 4–7 | contradicciones semánticas/assoc. |
| Z2 contextual | 8–9 | interfaz claustro-receptora |
| Z3 OOD/L6Car3 | 10–11 | errores estructurales OOD |

- `ClaustralHub` produce `DE_zones` (B, Z) mediante cabezas zonales sobre el
  encoder GRU compartido (con pooling de S_L6 por zona como entrada extra).
- `EpistemicBrake.step` acepta `DE` escalar (broadcast; caso de paper) o
  vector por zona; cada zona integra su propia Ec. 9.
- `precision_scale(layer)` usa la C_z de la zona de esa capa (Ec. 10 zonal).
- Los receptores por defecto (Gnao1=11.74, Oprk1=1.93, Gria1=20.99) son los
  valores MEDIDOS en CLA=583 por `replication/biological/verify_allen_data.py`
  (el "3× premium" del paper fue refutado); α=1.843 calibra θ=1.2 (Fig. 1).

Verificado (smoke test, modo small): bajo paradoja solo se activan las zonas
semántica y OOD (C_z=1.28/0.59; sensorial 0.0, Π intacta); bajo ruido solo la
sensorial (C_z=0.79). Compatibilidad escalar preservada (`step(DE_escalar)`
equivale a `n_zones=1`).

## Divergencias y supuestos documentados

Ver los docstrings `TODO(paper)` / `DIVERGENCIA` de cada módulo. Resumen:

- **Π_l diagonal** (el paper no especifica estructura; matriz densa sería
  O(d_l²) por capa).
- **Actualización de estados exponenciada** (`x ← x ⊙ exp(−η∇F_O)`) por
  estabilidad numérica; el paso aditivo literal de la Ec. 6 está disponible
  (`update_rule="additive"`).
- **Señal del sensor**: por defecto `jacobian_probe` (sondeo barato del
  integrando ‖∇_{x_l}ε_l‖² de la Ec. 1); alternativas `temporal_variance` y
  `error_energy` documentadas en `l6_sensors.py`.
- **Exp. 2**: la Tabla 1 del paper reporta *ahorro* de FLOPs en condiciones
  paradójicas, mientras la Ec. 12 *aumenta* K con C(t). Se implementa la Ec. 12
  tal cual; el ahorro emerge porque η(t)→0 hace que el settling converja
  (criterio de parada por norma de actualización) y porque el freno corta la
  inferencia (silencio epistémico).
- **Salida**: la inferencia es sobre estados internos; el head de lectura y la
  capa de embedding no están especificados en el paper (`TODO(paper)`).

## Referencias

- Manuscrito CPCC (texto completo en `../../scratch/full_paper_text.txt`).
- Allen Institute for Brain Science: Cell Types Database, Mouse Brain
  Connectivity Atlas (restricciones biológicas citadas en el paper, Secc. 2).
