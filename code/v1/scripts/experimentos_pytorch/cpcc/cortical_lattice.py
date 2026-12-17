"""Object-Level Cortical Lattice: hierarchical predictive-coding network.

Implements Eqs. 3-6 of the CPCC paper:

    mu_l(t)   = g_l(x_{l+1}(t))                                    (Eq. 3)
    eps_l(t)  = Pi_l(t) . [x_l(t) - g_l(x_{l+1}(t))]               (Eq. 4)
    F_O(t)    = 1/2 * sum_l [ eps_l^T eps_l - ln|Pi_l| ]           (Eq. 5)
    dx_l/dt   = -eta_0 * grad_{x_l} F_O                            (Eq. 6)

Inference is performed by iterative gradient descent of the internal states
x_1..x_L on the free energy F_O, using an **exponential (multiplicative)
update** ``x <- x * exp(-eta * grad F_O)`` for numerical efficiency/stability;
the literal additive rule of Eq. 6 is available via
``CPCCConfig.update_rule="additive"``.  Gradients are obtained with
``torch.autograd.grad`` on the exact F_O graph, which reproduces Eq. 6
analytically (the Jacobian term ``d g_{l-1}/d x_l`` of Eq. 6 is handled by
autodiff rather than by hand-written backprop).

TODO(paper): the paper does not publish the exact form of the generative
mappings g_l, the structure of the precision matrices Pi_l (we assume
diagonal), the dimensional profile d_l, or the initialisation of Pi_l.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn as nn

from cpcc.config import CPCCConfig


@dataclass
class InferenceTrace:
    """Record of one settling phase (used by sensors and the meta-level).

    Attributes
    ----------
    f_o_series: F_O value after each settling step (Eq. 5).
    eps_sq_series: per-step ||eps_l||^2 for l=1..L, shape (step, L).
    jacobian_probe_series: per-step ||(d eps_l/d x_l)^T 1||^2 (Eq. 1
        integrand probe), shape (step, L); empty if not computed.
    grad_norm_series: per-step max |grad_{x_l} F_O| (settling monitor).
    n_steps: settling steps actually executed (Eq. 12 / early stop).
    settled: whether the early-stop tolerance was reached.
    """

    f_o_series: list[float] = field(default_factory=list)
    eps_sq_series: list[torch.Tensor] = field(default_factory=list)
    jacobian_probe_series: list[torch.Tensor] = field(default_factory=list)
    grad_norm_series: list[float] = field(default_factory=list)
    n_steps: int = 0
    settled: bool = False


class GenerativeMapping(nn.Module):
    """Top-down generative mapping g_l of Eq. 3 with an interleaved
    multi-head attention block (paper Sec. 4.1: "PRNN interlaced with
    standard multi-head attention blocks"; the exact interleaving is a
    TODO(paper) — here attention refines x_{l+1} before the MLP)."""

    def __init__(self, d_up: int, d_down: int, hidden: int, n_heads: int) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(d_up, n_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(d_up, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_down),
        )

    def forward(self, x_up: torch.Tensor) -> torch.Tensor:
        """x_up: (B, T, d_up) -> prediction mu_l: (B, T, d_down) of x_{l-1}."""
        attn_out, _ = self.attention(x_up, x_up, x_up, need_weights=False)
        return self.mlp(x_up + attn_out)


class PredictiveCodingNet(nn.Module):
    """L-layer predictive-coding cortical lattice (Eqs. 3-6).

    State layout: x_0 is the (fixed) sensory input; x_1..x_L are internal
    states updated by gradient descent on F_O; x_{L+1} is a learned top
    prior (the generative model's top-level belief feeding g_L).
    """

    def __init__(self, config: CPCCConfig) -> None:
        super().__init__()
        self.config = config
        dims = config.dims
        self.L = config.L
        d0, d_top_prior = dims[0], dims[-1]

        # g_l maps x_{l+1} (d_{l+1}) -> mu_l (d_l), for l = 1..L.
        hidden = [d * config.g_hidden_mult for d in dims[1 : self.L + 1]]
        self.generative = nn.ModuleList(
            GenerativeMapping(dims[l + 1], dims[l], hidden[l - 1], config.n_heads)
            for l in range(1, self.L + 1)
        )

        # Precision matrices Pi_l of Eqs. 4-5, assumed DIAGONAL (TODO(paper)).
        # Learnable log-precision, initialised per layer (TODO(paper):
        # initialisation scheme unspecified; we start deeper layers at lower
        # precision).
        basal = [1.0 / (1.0 + l) for l in range(self.L)]
        self.log_precision_basal = nn.Parameter(
            torch.log(torch.tensor(basal, dtype=torch.float32)), requires_grad=False
        )
        # Learnable deviation from the basal precision (training adjusts Pi).
        self.log_precision_offset = nn.Parameter(torch.zeros(self.L, max(dims[1 : self.L + 1])))

        # Top prior x_{L+1} (Eq. 3 for l = L).
        self.top_prior = nn.Parameter(torch.zeros(d_top_prior))

        # Bottom-up warm start projections x_0 -> x_l initial guess.
        self.state_init = nn.ModuleList(
            nn.Linear(d0, dims[l]) for l in range(1, self.L + 1)
        )

    # ------------------------------------------------------------------ #
    # Precision handling (Eq. 10 rescaling lives here because it multiplies
    # into the inference loop; the brake itself is in epistemic_brake.py).
    # ------------------------------------------------------------------ #
    def effective_log_precision(self, C: float) -> torch.Tensor:
        """Per-layer diagonal log-precision under claustral output C.

        Pi_l(t) = Pi_basal * exp(-beta_l * C)   (Eq. 10)
        => log Pi_l = log Pi_basal - beta_l * C
        """
        beta = torch.tensor(self.config.beta_l, dtype=torch.float32)
        basal = self.log_precision_basal + self.log_precision_offset.mean(dim=1)
        return basal - beta * C

    # ------------------------------------------------------------------ #
    # Free energy and its gradient (Eqs. 4-6)
    # ------------------------------------------------------------------ #
    def _free_energy(
        self,
        states: Sequence[torch.Tensor],
        x0: torch.Tensor,
        log_prec: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """F_O of Eq. 5 with diagonal precisions, plus per-layer eps_l.

        states: (x_1, ..., x_L), each (B, T, d_l); x0: (B, T, d_0).
        """
        x = [x0, *states]
        f_o = x0.new_zeros(())
        eps_all: list[torch.Tensor] = []
        for l in range(1, self.L + 1):
            mu_l = self.generative[l - 1](x[l])  # Eq. 3
            prec = torch.exp(log_prec[l - 1])  # diagonal Pi_l
            eps_l = prec * (x[l] - mu_l)  # Eq. 4
            eps_all.append(eps_l)
            # Intensive form of Eq. 5: the error energy is averaged over
            # batch/tokens/units and the log-determinant over units. This is
            # a positive rescaling of Eq. 5 (same minimiser) that keeps the
            # gradient scale O(1) so eta is interpretable across modes.
            f_o = f_o + 0.5 * (eps_l.pow(2).mean() - log_prec[l - 1].mean())
        return f_o, eps_all

    def warm_start(self, x0: torch.Tensor) -> list[torch.Tensor]:
        """Initial guess for x_1..x_L via bottom-up projections.

        TODO(paper): initialisation of the states is unspecified; any
        differentiable warm start converges faster than zeros.
        """
        return [self.state_init[l - 1](x0) for l in range(1, self.L + 1)]

    @torch.enable_grad()
    def settling_step(
        self,
        states: list[torch.Tensor],
        x0: torch.Tensor,
        eta: float,
        C: float = 0.0,
        compute_jacobian_probe: bool = False,
    ) -> tuple[float, list[torch.Tensor], torch.Tensor | None, float]:
        """One discretised step of Eq. 6: a single gradient descent update.

        Returns (F_O, new_states, jacobian_probe or None, max|grad F_O|).
        """
        leaves = [s.detach().requires_grad_(True) for s in states]
        log_prec = self.effective_log_precision(C)
        f_o, eps_all = self._free_energy(leaves, x0, log_prec)
        grads = torch.autograd.grad(f_o, leaves, retain_graph=compute_jacobian_probe)
        # Settling is monitored on the normalised gradient (see below), so
        # the tolerance is scale-free.
        max_g = max(float(g.abs().max()) for g in grads) + 1e-12
        grad_norm = max(
            float((g / max_g).abs().max()) for g in grads
        )

        jacobian_probe: torch.Tensor | None = None
        if compute_jacobian_probe:
            # Cheap probe of the Eq. 1 integrand ||d eps_l / d x_l||:
            # VJP of eps_l with an all-ones cotangent per layer, squared and
            # summed over tokens and units -> one scalar per (sample, layer).
            probes = []
            for l, eps_l in enumerate(eps_all):
                last = l == self.L - 1
                (vjp,) = torch.autograd.grad(
                    eps_l.sum(), leaves[l], retain_graph=not last
                )
                probes.append(vjp.pow(2).sum(dim=tuple(range(1, vjp.dim()))))
            jacobian_probe = torch.stack(probes, dim=-1)  # (B, L)

        new_states: list[torch.Tensor] = []
        for s, g in zip(leaves, grads):
            # Numerical stabilisation (DIVERGENCIA from the literal Eq. 6,
            # which remains available via update_rule="additive"): the
            # gradient is normalised by its max magnitude per step, making
            # eta a RELATIVE step size robust to the wide dynamic range of
            # F_O across layers; the exponential exponent is additionally
            # clamped to avoid overflow.
            g_hat = g / (g.abs().amax() + 1e-12)
            if self.config.update_rule == "exponential":
                # Exponentiated (multiplicative) update, i.e. gradient
                # descent in log-space: dF/d(log x) = x . grad_x F, so the
                # descent exponent uses x . g, normalised and clamped.
                # (DIVERGENCIA note: the literal Eq. 6 additive rule remains
                # available via update_rule="additive".)
                log_grad = (s * g) / ((s * g).abs().amax() + 1e-12)
                step = (-eta * log_grad).clamp(-5.0, 5.0)
                new_states.append(s * torch.exp(step))
            else:
                # Literal Eq. 6 form (with per-step normalisation):
                new_states.append(s - eta * g_hat)
        new_states = [s.detach() for s in new_states]
        return float(f_o.detach()), new_states, jacobian_probe, grad_norm

    def infer(
        self,
        x0: torch.Tensor,
        eta: float,
        C: float = 0.0,
        n_steps: int | None = None,
    ) -> tuple[list[torch.Tensor], InferenceTrace]:
        """Run the full settling phase (Eq. 6 iterated), i.e. minimise F_O.

        The number of steps defaults to ``config.max_settling_steps``; the
        caller (CPCCAgent) normally drives this loop step by step through
        :meth:`settling_step` so that the meta-level can modulate eta (Eq. 11)
        and precision (Eq. 10) online, and TF TimeAllocation (Eq. 12) can cut
        or extend the phase.
        """
        n_steps = n_steps or self.config.max_settling_steps
        states = self.warm_start(x0)
        trace = InferenceTrace()
        for _ in range(n_steps):
            f_o, states, _, grad_norm = self.settling_step(states, x0, eta, C)
            trace.f_o_series.append(f_o)
            trace.grad_norm_series.append(grad_norm)
            trace.n_steps += 1
            if grad_norm < self.config.settle_tol:
                trace.settled = True
                break
        return states, trace

    def eps_sq(self, states: list[torch.Tensor], x0: torch.Tensor, C: float = 0.0) -> torch.Tensor:
        """Per-layer squared prediction errors ||eps_l||^2, shape (B, L).

        Consumed by the L6 Car3 sensor bank (Eq. 1).
        """
        with torch.no_grad():
            log_prec = self.effective_log_precision(C)
            _, eps_all = self._free_energy(states, x0, log_prec)
            return torch.stack([e.pow(2).sum(dim=-1).mean(dim=1) for e in eps_all], dim=-1)
