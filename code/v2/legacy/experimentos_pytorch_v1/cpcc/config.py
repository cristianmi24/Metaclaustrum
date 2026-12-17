"""Central configuration for the CPCC reimplementation.

Every hyper-parameter of the framework lives here so that any module can be
instantiated from a single :class:`CPCCConfig` object. Values explicitly given
in the paper (Caro et al.) are noted; everything else is marked
``TODO(paper)`` and defaults to an explicit engineering assumption.

Reference: "Endogenous Metacognitive Governance via Cortico-Claustrum
Predictive Coding Loops" (``../../scratch/full_paper_text.txt``), Eqs. 1-14.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


def _paper_layer_dims() -> tuple[int, ...]:
    """Dimensional profile for ``mode="paper"``.

    The paper states L=12 hierarchical layers with multi-head attention
    blocks interleaved and ~7.6e8 total parameters, but does NOT publish the
    per-layer dimensions d_l.  We assume a constant width d and count
    parameters per layer as
        attention (4 d^2)  +  generative MLP g_l with hidden 2d (2 d^2)
        = 6 d^2 per layer  =>  72 d^2 total.
    d = 3256 gives ~7.4e8 trainable weights, close to the reported 7.6e8.

    Layout (indices 0..L+1): index 0 is the sensory state x_0, indices 1..L
    the cortical states x_l, index L+1 the learned top prior x_{L+1} of Eq. 3.
    """
    d = 3256  # TODO(paper): exact d_l per layer unknown.
    return (d,) + (d,) * 12 + (d,)


def _small_layer_dims() -> tuple[int, ...]:
    """Dimensional profile for ``mode="small"`` (CPU / laptop debugging)."""
    return (32,) + (64,) * 12 + (64,)


@dataclass
class CPCCConfig:
    """Single source of truth for every CPCC hyper-parameter.

    Attributes
    ----------
    mode:
        ``"small"`` (CPU-friendly) or ``"paper"`` (~7.6e8 params; A100/H100).
    L:
        Number of hierarchical cortical layers. Paper Sec. 4.1: L = 12.
    layer_dims:
        d_l profile, length L + 2 (see :func:`_paper_layer_dims`).
    g_hidden_mult:
        Hidden width multiplier of the generative MLPs g_l (Eq. 3).
        TODO(paper): g_l architecture unspecified.
    n_heads:
        Heads of the attention blocks interleaved in the lattice (Sec. 4.1
        mentions "standard multi-head attention blocks"; count unspecified).
    K_latent:
        Claustral bottleneck dimensionality, z_meta in R^3 (Sec. 2.2: first
        three SVD components carry 87.4% of structural variance). Paper: K=3.
    tau_adapt_ms:
        Slow biophysical adaptation constant of the L6 Car3 sensors (Eq. 1).
        Paper: ~120 ms (Allen patch-seq).
    sensor_sample_ms:
        Sampling period of the meta-level; paper Sec. 4.1: 10 Hz downsampled.
    # --- Epistemic brake (Eqs. 2, 9-12) ----------------------------------
    gnao1_expr / oprk1_expr / gria1_expr:
        Simulated receptor transcript abundances used in Eq. 2. The paper
        reports a "three-fold expression premium" of Gnao1/Oprk1 over Gria1
        but no absolute values. TODO(paper).
    alpha:
        Empirical scaling constant of Eq. 2, calibrated so that theta = 1.2
        as reported in Fig. 1 (paper value of alpha not published).
    theta:
        Homeostatic threshold; derived by Eq. 2 unless overridden (None).
    tau_c:
        Kinetic relaxation constant of the claustral core (Eq. 9), seconds.
        TODO(paper): value unspecified.
    brake_integrator:
        ``"rk4"`` (default) or ``"euler"`` for the ODE of Eq. 9.
    beta_l:
        Layer-specific susceptibility coefficients of Eq. 10, one per layer.
        TODO(paper): values unspecified; defaults ramp with depth.
    eta0:
        Baseline cortical processing speed of Eq. 6 / Eq. 11. TODO(paper).
    gamma:
        Gain of the eta modulation in Eq. 11. TODO(paper).
    K_base:
        Baseline number of recurrent settling steps in Eq. 12. TODO(paper).
    lam:
        Lambda of Eq. 12 (time-allocation scaling). TODO(paper).
    c_critical:
        Claustral output C(t) above which the output generator is suppressed
        ("epistemic silence", Sec. 4.2). The paper describes the behaviour but
        gives no constant; TODO(paper).
    # --- Inference (Eqs. 3-6) --------------------------------------------
    update_rule:
        ``"exponential"`` (x <- x * exp(-eta * grad), numerically stable,
        see cortical_lattice.py) or ``"additive"`` (literal Eq. 6).
    settle_tol:
        Early-stop tolerance on the state-update norm; savings mechanism of
        Experiment 2 (see README divergence note). TODO(paper).
    sensor_signal:
        ``"jacobian_probe"`` (default; cheap estimate of the Eq. 1 integrand
        ||grad_{x_l} eps_l||^2), ``"temporal_variance"`` or ``"error_energy"``.
    hub_log_input:
        Apply log1p to S_L6 before the R-VAE encoder (compresses the wide
        dynamic range of raw error energies). TODO(paper): input conditioning
        of the hub is unspecified.
    calib_k:
        Number of standard deviations above the well-posed D_E mean at which
        alpha (Eq. 2) is calibrated (see CPCCAgent.calibrate_threshold).
    # --- Task interface (not specified in the paper; TODO(paper)) --------
    vocab_size / max_len / n_choices / impasse_label:
        Tokenisation and multiple-choice answer space used by the SPSC
        operationalisation (see spsc_generator.py / metrics.py).
    seed:
        Global RNG seed for reproducibility.
    """

    # --- Architecture -----------------------------------------------------
    mode: str = "small"  # "small" | "paper"
    L: int = 12
    layer_dims: tuple[int, ...] | None = None
    g_hidden_mult: int = 2
    n_heads: int = 8
    K_latent: int = 3

    # --- Sensors (Eq. 1) ---------------------------------------------------
    tau_adapt_ms: float = 120.0  # paper: ~120 ms
    sensor_sample_ms: float = 100.0  # 10 Hz (paper Sec. 4.1)

    # --- Epistemic brake (Eqs. 2, 9-12) -------------------------------------
    # MEASURED receptor defaults (ISH expression_energy in claustrum, CLA=583;
    # replication/biological/verify_allen_data.py, Allen ABA, 2026-01-30).
    # The source paper's "3x premium" was REFUTED (folds 0.88-3.40, n.s.).
    gnao1_expr: float = 11.74  # measured CLA (fold vs insula 1.07)
    oprk1_expr: float = 1.93   # measured CLA (fold vs STR 3.40)
    gria1_expr: float = 20.99  # measured CLA (AMPA reference)
    alpha: float = 1.843  # calibrated: measured ratio 0.651 -> theta = 1.2 (Fig. 1)
    theta: float | None = 1.2  # None => derive from Eq. 2
    tau_c: float = 0.25  # seconds; TODO(paper)
    brake_integrator: str = "rk4"  # "rk4" | "euler"

    # --- Zonal brake (K=4) — original extension over the source paper -------
    # Four claustral zones (cf. macaque claustral atlas, Cell 2025: 4 zones
    # with distinct cell-type composition and preferential connectivity) each
    # gate a distinct class of cortical prediction error and integrate their
    # own C_z(t) (Eq. 9 per zone). 0-based, inclusive layer ranges.
    n_zones: int = 4
    zone_layer_ranges: tuple[tuple[int, int], ...] = (
        (0, 3),    # Z0 sensory     (L1-L4)
        (4, 7),    # Z1 semantic    (L5-L8)
        (8, 9),    # Z2 contextual  (L9-L10)
        (10, 11),  # Z3 ood / L6Car3 (L11-L12)
    )
    beta_l: Sequence[float] | None = None  # Eq. 10; defaults per depth
    eta0: float = 0.1  # TODO(paper)
    gamma: float = 1.0  # Eq. 11; TODO(paper)
    K_base: int = 4  # Eq. 12; TODO(paper)
    lam: float = 2.0  # Eq. 12; TODO(paper)
    c_critical: float = 1.0  # epistemic silence gate; TODO(paper)

    # --- Inference (Eqs. 3-6) -----------------------------------------------
    update_rule: str = "exponential"  # "exponential" | "additive"
    settle_tol: float = 1e-3
    sensor_signal: str = "jacobian_probe"
    hub_log_input: bool = True
    calib_k: float = 2.0
    max_settling_steps: int = 64

    # --- Task interface (TODO(paper): not specified) --------------------------
    vocab_size: int = 512
    max_len: int = 32
    n_choices: int = 5
    impasse_label: str = "IMPASSE"

    seed: int = 0

    def __post_init__(self) -> None:
        if self.layer_dims is None:
            self.layer_dims = (
                _small_layer_dims() if self.mode == "small" else _paper_layer_dims()
            )
        if len(self.layer_dims) != self.L + 2:
            raise ValueError(
                f"layer_dims must have length L+2={self.L + 2}, "
                f"got {len(self.layer_dims)}"
            )
        if self.beta_l is None:
            # Deep layers are made more susceptible to claustral braking
            # (deep infragranular sensors are the paper's route into the
            # claustrum, Sec. 4.2). Exact profile: TODO(paper).
            self.beta_l = tuple(
                0.1 + 0.2 * (l / max(self.L - 1, 1)) for l in range(self.L)
            )
        else:
            self.beta_l = tuple(self.beta_l)
            if len(self.beta_l) != self.L:
                raise ValueError("beta_l must have one entry per layer (L)")
        if self.brake_integrator not in ("rk4", "euler"):
            raise ValueError("brake_integrator must be 'rk4' or 'euler'")
        if self.update_rule not in ("exponential", "additive"):
            raise ValueError("update_rule must be 'exponential' or 'additive'")

    @property
    def dims(self) -> tuple[int, ...]:
        """Convenience accessor for the d_l profile."""
        assert self.layer_dims is not None
        return tuple(self.layer_dims)

    def effective_theta(self) -> float:
        """theta of Eq. 2: derived from receptor ratios unless overridden.

        theta = alpha * [(Gnao1 + Oprk1) / Gria1]^-1   (Eq. 2)
        """
        if self.theta is not None:
            return float(self.theta)
        ratio = (self.gnao1_expr + self.oprk1_expr) / self.gria1_expr
        return float(self.alpha) / ratio

    def approximate_params(self) -> int:
        """Rough trainable-parameter count for the object-level lattice.

        Used only for documentation/hardware checks; the authoritative count
        is ``sum(p.numel() for p in model.parameters())``.
        """
        d = self.dims[1]
        per_layer = 6 * d * d  # attention 4d^2 + g_l MLP 2d^2
        return self.L * per_layer
