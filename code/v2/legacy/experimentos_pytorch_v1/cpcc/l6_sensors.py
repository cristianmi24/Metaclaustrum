"""Virtual L6 Car3 cortical sensors (Eq. 1 of the CPCC paper).

    S_l6^(i)(t) = Integral_{t-dt}^{t} exp(-(t - t')/tau_adapt)
                  * || grad_{x_i} eps_i(t') ||^2 dt'                 (Eq. 1)

with tau_adapt ~ 120 ms (slow spike-frequency adaptation of L6 Car3
pyramidal neurons, Allen patch-seq; paper Sec. 2.1).  The sensors do NOT
sample external features: they read only internal prediction-error dynamics,
insulating the meta-level from high-frequency noise.

Discretisation: with sampling period dt,
    S_l(t) = exp(-dt / tau_adapt) * S_l(t - dt) + dt * integrand_l(t)

Integrand options (see CPCCConfig.sensor_signal):
  * "jacobian_probe" (default): cheap VJP probe ||(d eps_l/d x_l)^T 1||^2,
    computed by the lattice; closest affordable estimate of the literal
    ||grad_{x_l} eps_l||^2. TODO(paper): exact integrand cost at paper scale.
  * "temporal_variance": variance of the per-layer error energy over the
    sliding window (the reading of Eq. 1 adopted in the replication brief).
  * "error_energy": instantaneous ||eps_l||^2.

The bank also implements the 10 Hz downsampling of paper Sec. 4.1: samples
are only accepted every ``sensor_sample_ms``.
"""
from __future__ import annotations

from collections import deque

import torch

from cpcc.config import CPCCConfig


class L6Car3SensorBank:
    """One leaky integrator per cortical layer (Eq. 1).

    This is a stateful (non-learnable) component: the biological sensor has
    no trainable parameters in the paper, hence it is a plain class rather
    than an ``nn.Module``.
    """

    def __init__(self, config: CPCCConfig) -> None:
        self.config = config
        self.L = config.L
        self.tau_adapt_ms = config.tau_adapt_ms
        self.sample_ms = config.sensor_sample_ms
        # Window used for the temporal-variance variant (one biological
        # window Delta_t; TODO(paper): window length unspecified).
        self.window = max(int(round(1000.0 / self.sample_ms)), 1)
        # S_l in mV-units of accumulated error energy; start at rest.
        self._s = torch.zeros(self.L)
        self._eps_sq_history: deque[torch.Tensor] = deque(maxlen=self.window)
        self._ms_since_sample = 0.0
        self.n_samples = 0

    def reset(self) -> None:
        self._s.zero_()
        self._eps_sq_history.clear()
        self._ms_since_sample = 0.0
        self.n_samples = 0

    def advance(self, dt_ms: float) -> None:
        """Advance the clock without integrating (called every settling step)."""
        self._ms_since_sample += dt_ms

    def update(
        self,
        integrand: torch.Tensor | None,
        eps_sq: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Integrate one 10 Hz sample of the Eq. 1 signal.

        Parameters
        ----------
        integrand:
            Per-layer instantaneous integrand (B, L) or (L,) for
            "jacobian_probe" / "error_energy" modes; ignored for
            "temporal_variance".
        eps_sq:
            Per-layer squared error (B, L) or (L,), needed for
            "temporal_variance".

        Returns
        -------
        S_L6(t): the unified cortical frustration vector, shape (L,).
            Returns the previous value untouched if the 10 Hz sampling gate
            has not elapsed.
        """
        self._ms_since_sample += 0.0  # clock is advanced by `advance()`
        if self._ms_since_sample + 1e-9 < self.sample_ms:
            return self.get_state()
        dt_s = self._ms_since_sample / 1000.0
        self._ms_since_sample = 0.0

        decay = float(torch.exp(torch.tensor(-dt_s * 1000.0 / self.tau_adapt_ms)))
        self._s = self._s * decay

        signal = self.config.sensor_signal
        if signal == "temporal_variance":
            if eps_sq is None:
                raise ValueError("temporal_variance mode requires eps_sq")
            v = eps_sq.detach().mean(dim=0) if eps_sq.dim() == 2 else eps_sq.detach()
            self._eps_sq_history.append(v.cpu())
            if len(self._eps_sq_history) >= 2:
                stack = torch.stack(tuple(self._eps_sq_history))
                # Sliding-window temporal variance of the error energy.
                integrand = stack.var(dim=0, unbiased=False)
            else:
                integrand = torch.zeros(self.L)
        elif signal in ("jacobian_probe", "error_energy"):
            if integrand is None:
                raise ValueError(f"sensor_signal={signal} requires an integrand")
            integrand = (
                integrand.detach().mean(dim=0)
                if integrand.dim() == 2
                else integrand.detach()
            )
        else:
            raise ValueError(f"unknown sensor_signal: {signal}")

        # Discretised Eq. 1: exponential integration of the error signal.
        self._s = self._s + dt_s * integrand.cpu()
        self.n_samples += 1
        return self.get_state()

    def get_state(self) -> torch.Tensor:
        """Current unified cortical frustration vector S_L6(t), shape (L,)."""
        return self._s.clone()
