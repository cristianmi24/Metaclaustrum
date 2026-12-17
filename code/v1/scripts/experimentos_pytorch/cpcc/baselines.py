"""Baseline architectures of paper Sec. 4.1, implemented as simple,
self-contained PyTorch models over the same multiple-choice SPSC interface:

  * Baseline A — Standard Transformer: static, non-adaptive execution.
  * Baseline B — Dynamic Early-Exit: entropy-threshold early exit per block.
  * Baseline C — Multi-Agent Reflective Loop: repeated self-evaluation
    passes (CoT-style), multiplying the FLOPs footprint.

All baselines share the object-level's token interface and answer head so
that H_E (Eq. 13) and GFLOPs accounting are directly comparable.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from cpcc.config import CPCCConfig


class TokenEncoder(nn.Module):
    """Shared token embedding + learned positional encoding.

    TODO(paper): the paper does not specify the input interface of the
    object-level lattice; we assume a standard token embedding.
    """

    def __init__(self, vocab_size: int, d_model: int, max_len: int) -> None:
        super().__init__()
        self.token = nn.Embedding(vocab_size, d_model)
        self.position = nn.Embedding(max_len, d_model)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        B, T = token_ids.shape
        pos = torch.arange(T, device=token_ids.device)
        return self.token(token_ids) + self.position(pos)[None, :, :]


class TransformerBaseline(nn.Module):
    """Baseline A: standard auto-regressive-style Transformer encoder with
    static, non-adaptive layer execution (paper Sec. 4.1)."""

    def __init__(self, config: CPCCConfig, n_layers: int = 4) -> None:
        super().__init__()
        self.config = config
        d_model = config.dims[1]
        self.encoder = TokenEncoder(config.vocab_size, d_model, config.max_len)
        block = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=config.n_heads, dim_feedforward=4 * d_model,
            batch_first=True, norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(block, num_layers=n_layers)
        self.head = nn.Linear(d_model, config.n_choices)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        h = self.blocks(self.encoder(token_ids))
        return self.head(h.mean(dim=1))


class EarlyExitBaseline(nn.Module):
    """Baseline B: entropy-based early exit over stacked blocks.

    Paper Sec. 4.1: "entropy-based early-exit thresholds optimized via
    reinforcement learning". TODO(paper): the RL training of the threshold is
    unspecified; we expose a fixed threshold (calibratable on a validation
    split) and report the number of blocks executed, which drives the FLOPs
    accounting.
    """

    def __init__(self, config: CPCCConfig, n_layers: int = 4) -> None:
        super().__init__()
        self.config = config
        d_model = config.dims[1]
        self.encoder = TokenEncoder(config.vocab_size, d_model, config.max_len)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                d_model=d_model, nhead=config.n_heads,
                dim_feedforward=4 * d_model, batch_first=True, norm_first=True,
            )
            for _ in range(n_layers)
        )
        self.intermediate_heads = nn.ModuleList(
            nn.Linear(d_model, config.n_choices) for _ in range(n_layers)
        )
        self.exit_entropy_threshold: float = 0.35  # TODO(paper): RL-optimised

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Returns (logits, n_blocks_executed)."""
        h = self.encoder(token_ids)
        n_exec = 0
        logits = self.intermediate_heads[-1](h.mean(dim=1))
        for i, block in enumerate(self.blocks):
            h = block(h)
            n_exec += 1
            logits = self.intermediate_heads[i](h.mean(dim=1))
            entropy = float(-(F.log_softmax(logits, -1) * logits.softmax(-1)).sum(-1).mean())
            if entropy < self.exit_entropy_threshold:
                break
        return logits, n_exec


class ReflectiveMultiAgentBaseline(nn.Module):
    """Baseline C: multi-agent reflective loop with CoT-style self-monitoring
    executed via a secondary evaluator (paper Sec. 4.1).

    Each reflection pass is an extra full forward pass plus an evaluator
    pass, so the FLOPs footprint scales with (1 + n_reflections) x 2 — this
    reproduces (structurally) the energy blow-up reported in Table 1 for
    Baseline C. TODO(paper): the reflective prompting protocol is described
    only qualitatively.
    """

    def __init__(self, config: CPCCConfig, n_layers: int = 4) -> None:
        super().__init__()
        self.config = config
        self.base = TransformerBaseline(config, n_layers=n_layers)
        d_model = config.dims[1]
        # Secondary evaluator: scores consistency of a candidate answer given
        # the context (a 'supervisor' head on the same trunk).
        self.verifier = nn.Linear(d_model, config.n_choices)
        self.max_reflections: int = 3  # TODO(paper): loop bound unspecified
        self.approval_threshold: float = 0.5

    def forward(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
        """Returns (logits, n_forward_passes)."""
        h = self.base.encoder(token_ids)
        n_passes = 0
        logits = torch.zeros(token_ids.shape[0], self.config.n_choices)
        approved = False
        for _ in range(1 + self.max_reflections):
            h = self.base.blocks(h)  # trunk pass (agent)
            pooled = h.mean(dim=1)
            logits = self.base.head(pooled)
            n_passes += 1
            scores = torch.softmax(self.verifier(pooled), dim=-1)  # supervisor
            consistency = float(scores.max(dim=-1).values.mean())
            if consistency >= self.approval_threshold:
                approved = True
                break
        # Blend candidate logits with the evaluator's verdicts (CoT-style
        # secondary routine; not part of the object-level trunk).
        logits = 0.5 * logits + 0.5 * self.verifier(h.mean(dim=1))
        return logits, n_passes + (0 if approved else 1)
