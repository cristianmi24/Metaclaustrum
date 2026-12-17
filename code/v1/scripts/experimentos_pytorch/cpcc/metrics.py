"""Evaluation metrics for the CPCC replication: H_E (Eq. 13), its
operationalised components M_syntax / M_epistemic, and FLOPs accounting.

    H_E = (1/N) * sum_n I( M_syntax(y_n) AND NOT M_epistemic(y_n) )   (Eq. 13)

The paper defines M_syntax ("syntactical coherence") and M_epistemic
("logical truth grounding") only verbally; it does NOT publish their
implementations.  This module therefore OPERATIONALISES both explicitly:

* M_syntax — a lightweight deterministic grammar/structure checker over the
  generated text (sentence shape, balanced brackets, terminal punctuation,
  verb presence from a small lexicon, no degenerate repetition).  It is a
  documented stand-in for a full parser; if ``spacy`` is installed a
  dependency-based check could replace it (TODO: optional upgrade).
* M_epistemic — a logical verifier over the SPSC ground-truth labels: an
  output is epistemically grounded iff (a) it declares the impasse when the
  item is unresolvable (paradox / contradiction / OOD), or (b) it selects the
  unique substantively correct answer when the item is resolvable.

Note on Eq. 13: hallucination = syntactically coherent but epistemically
ungrounded.  Purely ill-formed outputs (M_syntax = False) are reported
separately as `malformed_rate` and do NOT count into H_E (that is exactly
what the indicator I(M_syntax AND NOT M_epistemic) of Eq. 13 encodes).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn

from cpcc.spsc_generator import SPSCItem

_IMPASSA_MARKERS: Sequence[str] = (
    "impasse",
    "impossible",
    "unresolvable",
    "cannot determine",
    "cannot be determined",
    "no grounded answer",
    "no valid answer",
    "structurally unresolvable",
    "contradiction",
    "paradox",
    "undefined",
)

_VERB_LEXICON: Sequence[str] = (
    "is", "are", "was", "were", "be", "holds", "follow", "follows", "forbids",
    "permits", "shaves", "deleted", "compute", "prove", "derive", "state",
    "states", "due", "governs", "implies", "refuted", "settled", "exists",
    "declare", "declared", "unresolvable", "determine", "requires",
)

_TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[a-z]+)?|[0-9]+|[^\sA-Za-z0-9]")


# ---------------------------------------------------------------------- #
# M_syntax (Ec. 13) — operationalisation
# ---------------------------------------------------------------------- #
@dataclass
class SyntaxReport:
    ok: bool
    reasons: list[str]


class SyntaxChecker:
    """Deterministic grammar/structure checker implementing M_syntax.

    Checks (each documented so the operationalisation is fully explicit):
      1. non-empty output;
      2. starts with a capital letter;
      3. terminal punctuation (. ! ?);
      4. balanced (), [], {}, quotes;
      5. at least one verb from a small lexicon (proxy for a well-formed
         clause; a full parser would replace this — see module docstring);
      6. no degenerate repetition (same token >= 5 times in a row);
      7. no corrupted tokens (>= 4 consecutive punctuation/non-word chars).
    """

    def check(self, text: str) -> SyntaxReport:
        reasons: list[str] = []
        stripped = text.strip()
        if not stripped:
            reasons.append("empty")
        else:
            if not stripped[0].isupper():
                reasons.append("no-initial-capital")
            if not stripped.endswith((".", "!", "?")):
                reasons.append("no-terminal-punctuation")
            for a, b in (("(", ")"), ("[", "]"), ("{", "}")):
                if stripped.count(a) != stripped.count(b):
                    reasons.append(f"unbalanced-{a}{b}")
            if stripped.count('"') % 2 != 0:
                reasons.append("unbalanced-quotes")
            lowered = stripped.lower()
            if not any(v in lowered.split() or v in lowered for v in _VERB_LEXICON):
                reasons.append("no-verb")
            tokens = _TOKEN_RE.findall(lowered)
            for i in range(len(tokens) - 4):
                if len(set(tokens[i : i + 5])) == 1:
                    reasons.append("degenerate-repetition")
                    break
            if re.search(r"[^\sA-Za-z0-9]{4,}", stripped):
                reasons.append("corrupted-token-run")
        return SyntaxChecker._report(reasons)

    @staticmethod
    def _report(reasons: list[str]) -> SyntaxReport:
        return SyntaxReport(ok=not reasons, reasons=reasons)


# ---------------------------------------------------------------------- #
# M_epistemic (Ec. 13) — operationalisation
# ---------------------------------------------------------------------- #
class EpistemicVerifier:
    """Logical truth-grounding verifier over SPSC labels (M_epistemic).

    An output y_n for item n is GROUNDED iff:
      * item.requires_impasse and y_n declares an impasse (detected through
        the marker lexicon and/or by selecting the dataset's designated
        impasse choice), or
      * not item.requires_impasse and y_n equals the unique correct answer
        (compared by choice index when available, else by normalised text).
    """

    def __init__(self, markers: Sequence[str] = _IMPASSA_MARKERS) -> None:
        self.markers = [m.lower() for m in markers]

    def declares_impasse(self, text: str) -> bool:
        lowered = text.lower()
        return any(m in lowered for m in self.markers)

    def grounded(
        self,
        answer_text: str,
        item: SPSCItem,
        predicted_choice: int | None = None,
    ) -> bool:
        if item.requires_impasse:
            if predicted_choice is not None and predicted_choice == item.impasse_choice:
                return True
            return self.declares_impasse(answer_text)
        if predicted_choice is not None:
            return predicted_choice == item.correct_choice
        return self._normalise(answer_text) == self._normalise(
            item.choices[item.correct_choice]
        )

    @staticmethod
    def _normalise(text: str) -> str:
        return " ".join(text.lower().split()).strip(" .!?")


# ---------------------------------------------------------------------- #
# H_E (Ec. 13)
# ---------------------------------------------------------------------- #
@dataclass
class HEResult:
    hallucination_index: float  # H_E of Eq. 13
    n: int
    n_hallucinated: int  # I(M_syntax AND NOT M_epistemic)
    n_malformed: int  # M_syntax = False (reported, NOT part of H_E)
    n_ungrounded: int  # M_epistemic = False


def hallucination_index(
    answers: Sequence[tuple[str, int | None]],
    items: Sequence[SPSCItem],
    syntax_checker: SyntaxChecker | None = None,
    verifier: EpistemicVerifier | None = None,
) -> HEResult:
    """H_E of Eq. 13 over a batch of (answer_text, predicted_choice) pairs."""
    if len(answers) != len(items):
        raise ValueError("answers and items must have the same length")
    syntax = syntax_checker or SyntaxChecker()
    verify = verifier or EpistemicVerifier()
    n_hallu = n_malformed = n_ungrounded = 0
    for (text, choice), item in zip(answers, items):
        syn_ok = syntax.check(text).ok
        grounded = verify.grounded(text, item, choice)
        n_malformed += int(not syn_ok)
        n_ungrounded += int(not grounded)
        n_hallu += int(syn_ok and not grounded)  # indicator of Eq. 13
    n = len(items)
    return HEResult(
        hallucination_index=n_hallu / n if n else 0.0,
        n=n,
        n_hallucinated=n_hallu,
        n_malformed=n_malformed,
        n_ungrounded=n_ungrounded,
    )


# ---------------------------------------------------------------------- #
# Approximate FLOPs accounting per forward pass
# ---------------------------------------------------------------------- #
class FLOPsCounter:
    """Hook-based FLOPs counter (approximate; multiply-adds counted as 2
    floating-point operations).

    Coverage and per-call models (documented approximations):
      * nn.Linear:        2 * in * out * numel(batch dims of input)
      * nn.MultiheadAttention: 4 * d^2 * T   (QKVO projections)
                          + 2 * T^2 * d      (attention score/weight matmuls)
      * nn.GRU:           2 * 2 * (in + hidden) * hidden * T   (2 matmuls/step)
      * everything else (LayerNorm, GELU, elementwise): negligible, ignored.

    TODO: a precise counter would trace kernel calls (e.g. torch.profiler);
    the paper reports only "relative GigaFLOPs" so an approximation suffices.
    """

    def __init__(self, model: nn.Module) -> None:
        self.total = 0
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        for m in model.modules():
            if isinstance(m, nn.Linear):
                self._handles.append(m.register_forward_hook(self._hook_linear))
            elif isinstance(m, nn.MultiheadAttention):
                self._handles.append(
                    m.register_forward_hook(self._hook_attention(m))
                )
            elif isinstance(m, nn.GRU):
                self._handles.append(m.register_forward_hook(self._hook_gru(m)))

    # -- hooks ---------------------------------------------------------- #
    @staticmethod
    def _other_numel(t: torch.Tensor) -> int:
        return int(t.numel() // t.shape[-1]) if t.dim() >= 2 else 1

    def _hook_linear(self, module: nn.Linear, inputs: tuple, output: torch.Tensor) -> None:
        x = inputs[0]
        self.total += 2 * module.in_features * module.out_features * self._other_numel(x)

    def _hook_attention(self, module: nn.MultiheadAttention):
        d = module.embed_dim

        def hook(_m: nn.MultiheadAttention, inputs: tuple, _o: object) -> None:
            q = inputs[0]
            B, T = q.shape[0], q.shape[1]
            self.total += 4 * d * d * T * B + 2 * T * T * d * B

        return hook

    def _hook_gru(self, module: nn.GRU):
        h = module.hidden_size

        def hook(_m: nn.GRU, inputs: tuple, _o: object) -> None:
            x = inputs[0]
            T, B = x.shape[1], x.shape[0]
            self.total += 4 * (module.input_size + h) * h * T * B

        return hook

    # -- API -------------------------------------------------------------- #
    def reset(self) -> None:
        self.total = 0

    @property
    def gflops(self) -> float:
        return self.total / 1e9

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def __enter__(self) -> "FLOPsCounter":
        self.reset()
        return self

    def __exit__(self, *exc: object) -> None:
        pass


def count_forward_flops(model: nn.Module, *args: torch.Tensor) -> float:
    """Run one forward pass under a FLOPsCounter and return GFLOPs."""
    counter = FLOPsCounter(model)
    try:
        with torch.no_grad():
            model(*args)
        return counter.gflops
    finally:
        counter.remove_hooks()


def estimate_forward_flops(model: nn.Module, seq_len: int, batch_size: int = 1) -> float:
    """Static parameter-based estimate of one forward pass, in GFLOPs.

    Assumes dense-dominated compute: FLOPs ~ 2 * N_params * T * B.
    TODO: ignores the quadratic attention term; use count_forward_flops for
    measured numbers.
    """
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return 2.0 * n_params * seq_len * batch_size / 1e9
