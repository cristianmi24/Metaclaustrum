"""The Epistemic Brake: claustral inhibitory core dynamics (Eqs. 2, 9-12).

    theta = alpha * [(Gnao1 + Oprk1) / Gria1]^-1                     (Eq. 2)
    tau_c * dC/dt = -C(t) + Psi(D_E(t) - theta)                      (Eq. 9)
    Pi_l(t) = Pi_basal * exp(-beta_l * C(t))                         (Eq. 10)
    eta(t)  = eta_0 / (1 + gamma * C(t))                             (Eq. 11)
    TF_TimeAllocation = K_base * (1 + lambda * Integral C dt)        (Eq. 12)

where Psi(.) is a rectified linear operator ensuring C(t) >= 0.

IMPORTANT DESIGN CONSTRAINT (see README): the brake must EMERGE from the
dynamics.  There are no artificial boosts, no task-label leakage and no
hand-tuned per-input gates anywhere in this module: C(t) is driven solely by
D_E(t) - theta through the ODE of Eq. 9, and theta is fixed by the receptor
ratios of Eq. 2 (Allen Institute transcript densities).

The ODE of Eq. 9 is integrated with RK4 by default (Euler available), with
D_E held constant over each integration interval (zero-order hold, valid for
the 10 Hz sampling period).
"""
from __future__ import annotations

from dataclasses import dataclass

from cpcc.config import CPCCConfig


@dataclass(frozen=True)
class ReceptorProfile:
    """Simulated transcript abundances for Eq. 2.

    The paper reports a three-fold expression premium of the inhibitory
    GPCR transcripts Gnao1 (G_i alpha subunit) and Oprk1 (kappa opioid
    receptor) over the AMPA baseline Gria1 in the claustral matrix
    (paper Sec. 2.3), but publishes no absolute values (TODO(paper)).
    """

    gnao1: float = 3.0
    oprk1: float = 3.0
    gria1: float = 1.0
    alpha: float = 7.2  # calibrated so that theta = 1.2 (paper Fig. 1)


class EpistemicBrake:
    """Stateful, parameter-free dynamical controller (Eqs. 9-12).

    Not an ``nn.Module`` on purpose: the brake's kinetics are fixed by
    biology-motivated constants, not learned. Making beta_l learnable is a
    possible extension (TODO(paper)).
    """

    def __init__(self, config: CPCCConfig) -> None:
        self.config = config
        self.tau_c = config.tau_c
        self.theta = config.effective_theta()
        self.n_zones = config.n_zones
        self.zone_ranges = config.zone_layer_ranges
        self.receptors = ReceptorProfile(
            gnao1=config.gnao1_expr,
            oprk1=config.oprk1_expr,
            gria1=config.gria1_expr,
            alpha=config.alpha,
        )
        # State variables — ZONAL: one inhibitory core C_z per claustral zone
        # (original extension; the source paper's scalar C(t) corresponds to
        # n_zones=1). self.C is kept in sync as max_z C_z for backward
        # compatibility with the scalar interface.
        self.C_zones: list[float] = [0.0] * self.n_zones
        self.C = 0.0
        self.integral_C = 0.0  # running Integral C(t') dt' of Eq. 12
        self.t = 0.0  # seconds since episode start

    # ------------------------------------------------------------------ #
    # Zonal topology
    # ------------------------------------------------------------------ #
    def zone_of_layer(self, layer: int) -> int:
        """0-based cortical layer index -> claustral zone index."""
        for z, (a, b) in enumerate(self.zone_ranges):
            if a <= layer <= b:
                return z
        return self.n_zones - 1

    # ------------------------------------------------------------------ #
    # Eq. 2
    # ------------------------------------------------------------------ #
    @staticmethod
    def homeostatic_threshold(receptors: ReceptorProfile) -> float:
        """theta = alpha * [(Gnao1 + Oprk1) / Gria1]^-1  (Eq. 2).

        Biophysical reading: a high inhibitory-to-excitatory receptor ratio
        LOWERS the threshold, making the brake trigger earlier (GIRK
        hyperpolarisation lowers the gain of excitatory drive).
        """
        ratio = (receptors.gnao1 + receptors.oprk1) / receptors.gria1
        return receptors.alpha / ratio

    # ------------------------------------------------------------------ #
    # Eq. 9 (zonal)
    # ------------------------------------------------------------------ #
    def _dC_dt(self, C: float, DE: float, zone: int = 0) -> float:
        """Right-hand side of Eq. 9 with Psi = ReLU (ensures C >= 0)."""
        return (-C + max(DE - self.theta, 0.0)) / self.tau_c

    def _step_zone(self, zone: int, DE_z: float, dt_s: float) -> float:
        """Integrate Eq. 9 for one zone (RK4 zero-order hold, or Euler)."""
        c = self.C_zones[zone]
        if self.config.brake_integrator == "euler":
            new_c = max(c + dt_s * self._dC_dt(c, DE_z, zone), 0.0)
        else:  # RK4
            k1 = self._dC_dt(c, DE_z, zone)
            k2 = self._dC_dt(c + 0.5 * dt_s * k1, DE_z, zone)
            k3 = self._dC_dt(c + 0.5 * dt_s * k2, DE_z, zone)
            k4 = self._dC_dt(c + dt_s * k3, DE_z, zone)
            new_c = max(c + (dt_s / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), 0.0)
        self.C_zones[zone] = new_c
        return new_c

    def step(self, DE: float | list[float], dt_s: float) -> float:
        """Advance the claustral core by dt_s seconds; returns new max C(t).

        ZONAL (original extension): ``DE`` may be a scalar (broadcast to all
        zones — equivalent to the paper's single-zone formulation) or a
        per-zone sequence of disharmonies D_E^z (preferred; each zone then
        integrates its own C_z of Eq. 9).
        """
        if isinstance(DE, (list, tuple)):
            de_zones = list(DE) + [0.0] * max(0, self.n_zones - len(DE))
        else:
            de_zones = [float(DE)] * self.n_zones
        for z in range(self.n_zones):
            self._step_zone(z, de_zones[z], dt_s)
        self.C = max(self.C_zones)
        # Trapezoidal accumulation of Integral C dt for Eq. 12 (on max C).
        prev = getattr(self, "_prev_C", self.C)
        self.integral_C += 0.5 * (prev + self.C) * dt_s
        self._prev_C = self.C
        self.t += dt_s
        return self.C

    # ------------------------------------------------------------------ #
    # Eqs. 10-12 (the two closed-loop modulations onto the object level)
    # ------------------------------------------------------------------ #
    def precision_scale(self, layer: int, C: float | None = None) -> float:
        """Scalar factor exp(-beta_l * C_z) of Eq. 10 (multiplies Pi_basal).

        ZONAL (original extension): the layer is gated by the C_z of its
        claustral zone, not by the global C.
        """
        c = self.C_zones[self.zone_of_layer(layer)] if C is None else C
        beta_l = self.config.beta_l
        assert beta_l is not None
        return float(pow(2.718281828459045, -beta_l[layer] * c))

    def eta(self, C: float | None = None) -> float:
        """Modulated cortical processing speed eta(t) of Eq. 11."""
        c = self.C if C is None else C
        return self.config.eta0 / (1.0 + self.config.gamma * c)

    def time_allocation(self) -> float:
        """TF TimeAllocation of Eq. 12: number of settling steps allowed.

        TF = K_base * (1 + lambda * Integral_{t0}^{tf} C(t') dt')

        NOTE (README divergence): Eq. 12 *extends* settling under high C,
        while Table 1 of the paper reports *savings* on paradoxes. Both are
        reconciled operationally by the early-stop criterion (eta -> 0 makes
        settling converge) and by the epistemic-silence gate below.
        """
        return self.config.K_base * (1.0 + self.config.lam * self.integral_C)

    # ------------------------------------------------------------------ #
    # Epistemic silence (paper Sec. 4.2: C(t) suppresses the output
    # generator and forces a declaration of structural impasse).
    # TODO(paper): the exact suppression criterion is unspecified; we use a
    # fixed C threshold. No task-dependent boost is applied.
    # ------------------------------------------------------------------ #
    def output_suppressed(self, C: float | None = None) -> bool:
        """True when the claustral core forces 'epistemic silence'."""
        c = self.C if C is None else C
        return c > self.config.c_critical

    def reset(self) -> None:
        self.C_zones = [0.0] * self.n_zones
        self.C = 0.0
        self.integral_C = 0.0
        self.t = 0.0
        if hasattr(self, "_prev_C"):
            del self._prev_C
