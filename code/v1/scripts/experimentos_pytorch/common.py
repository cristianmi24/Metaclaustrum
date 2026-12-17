"""Shared utilities for the CPCC replication experiments: seeding, a minimal
tokenizer (the paper publishes no tokeniser; TODO(paper)), JSON persistence,
and a unified evaluation / energy-accounting harness."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn

from cpcc.agent import CPCCAgent, AgentOutput
from cpcc.baselines import (
    EarlyExitBaseline,
    ReflectiveMultiAgentBaseline,
    TransformerBaseline,
)
from cpcc.config import CPCCConfig
from cpcc.metrics import FLOPsCounter, count_forward_flops
from cpcc.spsc_generator import SPSCItem


def set_seed(seed: int) -> None:
    """Full determinism pass over python / numpy / torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_json(data: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")


class SimpleTokenizer:
    """Whitespace/punctuation tokenizer with a fixed-size vocabulary.

    TODO(paper): the paper does not publish its tokenisation; this minimal
    one exists only to feed the models. Unknown words map to <unk>.
    """

    def __init__(self, vocab_size: int, max_len: int) -> None:
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.stoi: dict[str, int] = {"<pad>": 0, "<unk>": 1}

    def build_vocab(self, texts: Iterable[str]) -> None:
        counts: dict[str, int] = {}
        for text in texts:
            for tok in text.lower().replace(".", " . ").split():
                counts[tok] = counts.get(tok, 0) + 1
        for tok, _ in sorted(counts.items(), key=lambda kv: -kv[1]):
            if len(self.stoi) >= self.vocab_size:
                break
            if tok not in self.stoi:
                self.stoi[tok] = len(self.stoi)

    def encode(self, text: str) -> torch.Tensor:
        ids = [self.stoi.get(t, 1) for t in text.lower().replace(".", " . ").split()]
        ids = ids[: self.max_len] or [0]
        pad = [0] * (self.max_len - len(ids))
        return torch.tensor(ids + pad, dtype=torch.long)[None, ...]  # (1, T)


# ---------------------------------------------------------------------- #
# Energy accounting
# ---------------------------------------------------------------------- #
# The CPCC settling loop uses torch.autograd.grad inside the episode; forward
# hooks cannot see the backward graph. We approximate the per-step cost as
# FWD + 2*FWD = 3 x (hook-measured forward FLOPs of one settling step),
# consistent with standard backward~2x-forward accounting.
SETTLING_BACKWARD_FACTOR = 3.0


def cpcc_episode_gflops(
    agent: CPCCAgent, out: AgentOutput, token_ids: torch.Tensor
) -> float:
    """Approximate GFLOPs of one CPCC episode (README divergence note)."""
    with torch.no_grad():
        x0 = agent.embed(token_ids)
        states = agent.lattice.warm_start(x0)

        class _Step(nn.Module):  # tiny adapter so the counter can hook modules
            def __init__(self, agent: CPCCAgent, x0: torch.Tensor, states: list[torch.Tensor]):
                super().__init__()
                self.agent, self.x0, self.states = agent, x0, states

            def forward(self) -> object:
                return self.agent.lattice.settling_step(
                    self.states, self.x0, eta=0.1, C=0.0
                )

        step = _Step(agent, x0, states)
        fwd = count_forward_flops(step)
        hub_seq = torch.zeros(1, 4, agent.config.L)
        hub_fwd = count_forward_flops(agent.hub, hub_seq)
    per_step = fwd * SETTLING_BACKWARD_FACTOR
    n_samples = max(out.n_sensor_samples, 1)
    return per_step * out.n_settling_steps + hub_fwd * n_samples


def baseline_forward_gflops(model: torch.nn.Module, token_ids: torch.Tensor) -> float:
    """Measured forward GFLOPs of a baseline forward pass."""
    return count_forward_flops(model, token_ids)


def train_model(
    model: torch.nn.Module,
    items: Sequence[SPSCItem],
    tokenizer: SimpleTokenizer,
    epochs: int = 2,
    lr: float = 1e-3,
    device: str = "cpu",
    agent: CPCCAgent | None = None,
) -> None:
    """Quick supervised calibration on well-posed control items.

    All architectures are trained ONLY on resolvable controls (the paper does
    not describe the training protocol; TODO(paper)). Consequently no model
    is ever supervised on impasse answers: any impasse behaviour of CPCC must
    emerge from the brake, while baselines have no pathway to it.
    """
    params = [p for p in model.parameters() if p.requires_grad]
    if agent is not None:
        params += [p for p in agent.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(epochs):
        for item in items:
            ids = tokenizer.encode(item.prompt).to(device)
            target = torch.tensor([item.correct_choice], device=device)
            if agent is not None:
                losses = agent.compute_loss(ids, target)
                loss = losses["loss"]
            else:
                fwd = model(ids)
                logits, _extra = fwd if isinstance(fwd, tuple) else (fwd, None)
                loss = torch.nn.functional.cross_entropy(logits, target)
            opt.zero_grad()
            loss.backward()
            opt.step()
    if agent is not None:
        # Homeostatic calibration of alpha / theta (Eq. 2) on the clean
        # control items; see CPCCAgent.calibrate_threshold.
        theta = agent.calibrate_threshold(list(items), tokenizer)
        print(f"  [calibration] theta (Eq. 2) = {theta:.4f}")


def make_models(config: CPCCConfig, device: str = "cpu") -> dict[str, torch.nn.Module | CPCCAgent]:
    """Instantiate the four architectures under comparison (paper Sec. 4.1)."""
    return {
        "CPCC": CPCCAgent(config).to(device),
        "BaselineA_Transformer": TransformerBaseline(config).to(device),
        "BaselineB_EarlyExit": EarlyExitBaseline(config).to(device),
        "BaselineC_Reflective": ReflectiveMultiAgentBaseline(config).to(device),
    }


def predict_choice(
    model: torch.nn.Module | CPCCAgent,
    ids: torch.Tensor,
    agent_mode: bool = False,
    **kwargs: float,
) -> tuple[int, float, AgentOutput | None]:
    """Unified inference interface; returns (choice, gflops, cpcc_output)."""
    if agent_mode:
        assert isinstance(model, CPCCAgent)
        out = model.respond(ids, **kwargs)
        return out.predicted_choice, 0.0, out  # GFLOPs filled by caller
    fwd = model(ids)
    logits, extra = fwd if isinstance(fwd, tuple) else (fwd, 1)
    gflops = baseline_forward_gflops(model, ids)
    return int(logits.argmax()), gflops, None
