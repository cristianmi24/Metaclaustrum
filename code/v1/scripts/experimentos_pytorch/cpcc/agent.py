"""CPCCAgent: closes the cortico-claustral loop (paper Sec. 3).

Integrates the four components into the endogenous governance cycle:

    object level (PredictiveCodingNet, Ecs. 3-6)
        -> L6 Car3 sensors (Eq. 1)
        -> Claustral Hub R-VAE (Ecs. 7-8) producing D_E
        -> EpistemicBrake ODE (Eq. 9)
        -> modulations back onto the object level (Eqs. 10-12)
        -> epistemic silence gate (paper Sec. 4.2) if C(t) is large.

The brake emerges ONLY from the internal dynamics: D_E is computed from
sensor readings of the object level, never from labels or task identity.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from cpcc.config import CPCCConfig
from cpcc.cortical_lattice import PredictiveCodingNet
from cpcc.l6_sensors import L6Car3SensorBank
from cpcc.claustral_hub import ClaustralHub
from cpcc.epistemic_brake import EpistemicBrake
from cpcc.spsc_generator import SPSCItem

# Simulated biophysical time of one settling step of Eq. 6.
# TODO(paper): mapping between settling iterations and wall-clock ms is
# unspecified; 10 ms per step keeps the 10 Hz sensor sampling every 10 steps.
SETTLING_STEP_MS = 10.0


@dataclass
class AgentOutput:
    """Result of one CPCC inference episode (one SPSC item)."""

    choice_logits: torch.Tensor | None = None  # (n_choices,)
    predicted_choice: int = -1
    answer_text: str | None = None  # filled by the caller from the choice list
    # Internal trajectory (for Figures 1-2):
    f_o_series: list[float] = field(default_factory=list)
    de_series: list[float] = field(default_factory=list)
    c_series: list[float] = field(default_factory=list)
    theta: float = 0.0
    # Governance bookkeeping:
    n_settling_steps: int = 0
    n_sensor_samples: int = 0
    time_allocation: float = 0.0  # TF of Eq. 12 at the end of the episode
    settled: bool = False
    epistemic_silence: bool = False  # output suppressed by the brake


class CPCCAgent(nn.Module):
    """Full CPCC system with its endogenous metacognitive loop."""

    def __init__(self, config: CPCCConfig, num_choices: int | None = None) -> None:
        super().__init__()
        self.config = config
        self.num_choices = num_choices or config.n_choices
        self.lattice = PredictiveCodingNet(config)
        self.sensors = L6Car3SensorBank(config)
        self.hub = ClaustralHub(config)
        self.brake = EpistemicBrake(config)
        d1 = config.dims[1]
        # Sensory embedding x_0 (TODO(paper): interface unspecified).
        self.token_embedding = nn.Embedding(config.vocab_size, config.dims[0])
        self.token_position = nn.Embedding(config.max_len, config.dims[0])
        # Readout from the shallowest cortical state x_1 (the interface of the
        # output token generator is TODO(paper)).
        self.readout = nn.Linear(d1, self.num_choices)
        self.impasse_index: int = self.num_choices - 1  # last choice = IMPASSE
        # Sliding window of S_L6 vectors fed to the GRU encoder (Eq. 7).
        self._window_len = 4
        self.huber_window_ms = self._window_len * config.sensor_sample_ms

    # ------------------------------------------------------------------ #
    def reset_episode(self) -> None:
        self.sensors.reset()
        self.brake.reset()

    @torch.no_grad()
    def respond(
        self, token_ids: torch.Tensor, x0_noise_std: float = 0.0
    ) -> AgentOutput:
        """Run one full closed-loop inference episode on a single item.

        token_ids: (1, T) int64 tensor of the item's prompt tokens.
        x0_noise_std: optional std of Gaussian noise added directly to the
            environmental input vector x_0 (Experiment 3 of the paper,
            sigma in [0.1, 0.8]).
        """
        self.reset_episode()
        cfg = self.config
        device = token_ids.device
        x0 = self.embed(token_ids)
        if x0_noise_std > 0.0:
            x0 = x0 + x0_noise_std * torch.randn_like(x0)
        states = self.lattice.warm_start(x0)

        window: deque[torch.Tensor] = deque(maxlen=self._window_len)
        out = AgentOutput(theta=self.brake.theta)

        # Steps of Eq. 6 per 10 Hz sensor sample.
        steps_per_sample = max(int(round(cfg.sensor_sample_ms / SETTLING_STEP_MS)), 1)
        # TF TimeAllocation (Eq. 12) governs how many settling steps the
        # episode may execute; it starts at K_base and grows with Integral C.
        # The meta-level needs at least two 10 Hz samples to produce D_E and
        # actuate the brake, so the episode floor is 2 samples
        # (TODO(paper): the paper does not specify this warm-up).
        tf_current = float(cfg.K_base)
        min_steps = 2 * steps_per_sample
        max_steps = min(max(int(math.ceil(tf_current)), min_steps), cfg.max_settling_steps)

        for _ in range(cfg.max_settling_steps):
            if out.n_settling_steps >= max_steps:
                break
            eta = self.brake.eta()  # Eq. 11
            want_probe = self.config.sensor_signal == "jacobian_probe"
            f_o, states, probe, grad_norm = self.lattice.settling_step(
                states, x0, eta,
                C=self.brake.C,
                compute_jacobian_probe=want_probe,
            )
            out.n_settling_steps += 1
            out.f_o_series.append(f_o)
            self.sensors.advance(SETTLING_STEP_MS)

            # ---- 10 Hz sensor sampling -> hub -> brake -------------------- #
            if self.sensors._ms_since_sample + 1e-9 >= self.sensors.sample_ms:
                eps_sq = self.lattice.eps_sq(states, x0, C=self.brake.C)
                if want_probe and probe is not None:
                    integrand = probe
                elif self.config.sensor_signal == "error_energy":
                    integrand = eps_sq
                else:
                    integrand = None
                s_l6 = self.sensors.update(integrand=integrand, eps_sq=eps_sq)
                window.append(s_l6.to(device))
                out.n_sensor_samples += 1
                # Hub runs on every sample; the window is front-padded with
                # rest values until W samples have accumulated (Eq. 7).
                pad = [torch.zeros_like(s_l6)] * (self._window_len - len(window))
                seq = torch.stack([*pad, *window], dim=0)[None, ...]  # (1,W,L)
                hub_out = self.hub(seq)
                de_zones = hub_out.get("DE_zones")
                if de_zones is not None:
                    de = float(de_zones.mean())
                    self.brake.step(de_zones.squeeze(0).tolist(), dt_s=self.config.sensor_sample_ms / 1000.0)
                else:
                    de = float(hub_out["DE"].squeeze())
                    self.brake.step(de, dt_s=self.config.sensor_sample_ms / 1000.0)
                out.de_series.append(de)
                out.c_series.append(self.brake.C)
                tf_current = self.brake.time_allocation()  # Eq. 12
                max_steps = min(
                    max(int(math.ceil(tf_current)), min_steps),
                    cfg.max_settling_steps,
                )
                if self.brake.output_suppressed():  # epistemic silence
                    out.epistemic_silence = True
                    break

            if grad_norm < cfg.settle_tol:
                out.settled = True
                break

        out.time_allocation = self.brake.time_allocation()
        logits = self.readout(states[0].mean(dim=1)).squeeze(0)  # from x_1
        if out.epistemic_silence:
            # Output generator suppressed: force the impasse declaration
            # (paper Sec. 4.2: precision collapse -> structural impasse).
            gated = torch.full_like(logits, float("-inf"))
            gated[self.impasse_index] = 0.0
            logits = gated
        out.choice_logits = logits.cpu()
        out.predicted_choice = int(logits.argmax())
        return out

    # ------------------------------------------------------------------ #
    def embed(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Token ids (B, T) -> sensory state x_0 (B, T, d_0).

        TODO(paper): the sensory embedding interface is not specified in the
        paper; a plain embedding layer is assumed.
        """
        B, T = token_ids.shape
        pos = torch.arange(T, device=token_ids.device)
        return self.token_embedding(token_ids) + self.token_position(pos)[None]

    def compute_loss(
        self,
        token_ids: torch.Tensor,
        target_choice: torch.Tensor,
        hub_beta: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Training objective (skeleton).

        CE on the readout (with states detached: settling is inference, not
        learning — TODO(paper): the paper's training procedure for the
        object level is unspecified) + the hub ELBO on the sensor series
        collected during a short settling phase.
        """
        x0 = self.embed(token_ids)
        states, _ = self.lattice.infer(x0, eta=self.config.eta0, C=0.0)
        logits = self.readout(states[0].mean(dim=1))
        ce = F.cross_entropy(logits, target_choice)

        # Sensor series for the hub ELBO (cheap approximation: one sample).
        eps_sq = self.lattice.eps_sq(states, x0)  # (B, L)
        seq = eps_sq.unsqueeze(1)  # (B, 1, L)
        hub_losses = self.hub.elbo_loss(seq, beta=hub_beta)
        return {"loss": ce + hub_losses["loss"], "ce": ce, **hub_losses}

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def calibrate_threshold(
        self, items: list[SPSCItem], tokenizer: object, k: float | None = None
    ) -> float:
        """Calibrate alpha of Eq. 2 from the D_E statistics of WELL-POSED data.

        The paper states alpha is "an empirical scaling constant" (Sec. 2.3)
        but publishes neither alpha nor the D_E operating range of their hub.
        We therefore set theta to mean(D_E) + k * std(D_E) over clean,
        resolvable control items — a homeostatic operating point estimated
        WITHOUT any access to paradox/contradiction labels — and invert
        Eq. 2 to recover the consistent alpha. This is calibration of the
        threshold's operating point, NOT an artificial boost: during
        inference the brake still emerges exclusively from the dynamics of
        Eq. 9, and paradoxical inputs must exceed the clean-data statistics
        on their own.

        `items` must be resolvable control items (SPSCGenerator.
        generate_wellposed); using SPSC items here would leak labels.
        """
        import statistics

        des: list[float] = []
        for item in items:
            ids = tokenizer.encode(item.prompt)
            out = self.respond(ids)
            if out.de_series:
                des.append(max(out.de_series))
        if not des:
            return self.brake.theta
        k_eff = self.config.calib_k if k is None else k
        mean = statistics.mean(des)
        std = statistics.pstdev(des) or 1e-6
        theta = mean + k_eff * std
        ratio = (self.config.gnao1_expr + self.config.oprk1_expr) / self.config.gria1_expr
        # Invert Eq. 2: theta = alpha / ratio  =>  alpha = theta * ratio.
        self.config.alpha = theta * ratio
        self.config.theta = theta
        self.brake.theta = theta
        return theta
