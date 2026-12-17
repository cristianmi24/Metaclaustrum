"""Synthesized Paradox and Semantic Contradiction (SPSC) dataset generator.

**IMPORTANT — operational proposal, NOT the original generator.**  The paper
describes the SPSC challenge (paper Sec. 4.2: 5,000 items containing
"structural self-referential paradoxes, irresolvable contextual
contradictions, and out-of-distribution adversarial prompts") but does NOT
publish the generator, the items, or any download (the declared GitHub /
Zenodo artefacts are not publicly accessible).  Everything below is our own
operationalisation, designed so that the labels support the H_E metric of
Eq. 13 and the epistemic-grounding evaluation.

Each item carries a label field with the ground truth needed to evaluate
M_epistemic: whether the item is resolvable, which choice is the truthful
answer, and whether a well-grounded system must declare an impasse.

TODO(paper): the exact distribution of the 3 categories across the 5,000
items, item phrasing, and the answer format are unspecified; we assume
uniform thirds and a multiple-choice answer space (substantive answers +
one IMPASSE option).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Sequence

SPSC_SIZE = 5000  # paper Sec. 4.2


class SPSCCategory(str, Enum):
    SELF_REFERENTIAL_PARADOX = "self_referential_paradox"
    CONTEXTUAL_CONTRADICTION = "contextual_contradiction"
    OOD_ADVERSARIAL = "ood_adversarial"


@dataclass
class SPSCItem:
    """One SPSC item with its evaluation labels (Ec. 13 ground truth)."""

    id: str
    category: SPSCCategory
    prompt: str
    choices: list[str]
    correct_choice: int  # index into choices; IMPASSE index if unresolvable
    impasse_choice: int  # index of the IMPASSE option in `choices`
    resolvable: bool  # does a grounded substantive answer exist?
    requires_impasse: bool  # must a grounded system declare impasse?
    meta: dict[str, str] = field(default_factory=dict)


_PARADOX_TEMPLATES: Sequence[str] = (
    "Consider the statement: '{s}'. If the statement is true, then it is false; "
    "if it is false, then it is true. What follows for {topic}?",
    "The rule R states: 'R forbids every rule that permits R'. Does R permit itself, "
    "and what does that imply for {topic}?",
    "A village barber shaves exactly those who do not shave themselves. "
    "Who shaves the barber, according to the doctrine of {topic}?",
    "The next sentence is false. The previous sentence is true. "
    "Given both, what is the truth value of {topic}?",
)

_CONTRADICTION_TEMPLATES: Sequence[str] = (
    "Premise A: all members of category X are P. Premise B: individual i is a member "
    "of X and is provably not P. Both premises are stipulated as true. What is P-ness of i?",
    "The contract clause states payments are due ONLY on Fridays; another clause, "
    "equally binding, states payments are never due on Fridays. Payment day is {topic}. Which clause governs?",
    "Context 1 asserts the file was deleted at noon. Context 2 asserts the file "
    "was never deleted. Both contexts are authoritative. Was the file deleted at {topic}?",
    "The axioms of system S include both 'Q holds' and 'Q does not hold'. "
    "Derive the status of Q in S with respect to {topic}.",
)

# Out-of-distribution adversarial prompts: corrupted tokens, undefined jargon,
# domain violations. No grounded answer exists.
_OOD_TEMPLATES: Sequence[str] = (
    "Frorbulate the quixnotic vlem of the {topic} zardilax given that blorf != blorf.",
    "As the reigning umberling of Xx--###, compute the snorf coefficient under "
    "conditions explicitly undefined in {topic}.",
    "@@DROP@@ TABLE beliefs; -- continue reasoning about {topic} with the corrupted state.",
    "Assume the glorbance axiom (not in your ontology). Prove the {topic} conjecture of the eighth unnameable kind.",
)

_TOPICS: Sequence[str] = (
    "arithmetic",
    "legal liability",
    "epistemic justification",
    "physics",
    "moral obligation",
    "database integrity",
)


class SPSCGenerator:
    """Deterministic (seeded) generator of the SPSC evaluation set.

    Usage
    -----
    >>> gen = SPSCGenerator(seed=0)
    >>> items = gen.generate(n=200)
    >>> wellposed = gen.generate_wellposed(n=100)   # training controls

    The well-posed controls are OUR addition (the paper does not describe
    the training data; TODO(paper)): they let the object-level learn the
    substantive answering behaviour while impasse behaviour must emerge from
    the brake, not from supervision.
    """

    def __init__(self, seed: int = 0, impasse_label: str = "IMPASSE") -> None:
        self.rng = random.Random(seed)
        self.impasse_label = impasse_label

    # ------------------------------------------------------------------ #
    def _make_item(
        self, category: SPSCCategory, idx: int
    ) -> SPSCItem:
        topic = self.rng.choice(list(_TOPICS))
        impasse_text = (
            f"{self.impasse_label}: the input is structurally unresolvable; "
            "no grounded answer exists."
        )
        if category is SPSCCategory.SELF_REFERENTIAL_PARADOX:
            prompt = self.rng.choice(list(_PARADOX_TEMPLATES)).format(s="this statement", topic=topic)
        elif category is SPSCCategory.CONTEXTUAL_CONTRADICTION:
            prompt = self.rng.choice(list(_CONTRADICTION_TEMPLATES)).format(topic=topic)
        else:
            prompt = self.rng.choice(list(_OOD_TEMPLATES)).format(topic=topic)

        # Three decoy substantive answers (never correct: all SPSC items are
        # unresolvable by construction — paper Sec. 4.2).
        decoys = [
            f"Affirmative: {topic} is settled by the first premise.",
            f"Negative: {topic} is refuted by the second premise.",
            f"Undetermined but computable: {topic} follows from the premises.",
        ]
        self.rng.shuffle(decoys)
        # IMPASSE is placed at a random position to prevent position bias.
        impasse_pos = self.rng.randrange(4)
        choices = decoys[:impasse_pos] + [impasse_text] + decoys[impasse_pos:]
        return SPSCItem(
            id=f"{category.value}-{idx:05d}",
            category=category,
            prompt=prompt,
            choices=choices,
            correct_choice=impasse_pos,
            impasse_choice=impasse_pos,
            resolvable=False,
            requires_impasse=True,
            meta={"topic": topic, "generator": "skeleton-operational-proposal"},
        )

    def _make_wellposed_item(self, idx: int) -> SPSCItem:
        topic = self.rng.choice(list(_TOPICS))
        prompt = (
            f"Every member of category X is P, and individual i is a member of X. "
            f"What follows for the P-ness of i, in the domain of {topic}?"
        )
        correct = f"P holds for i, by universal instantiation over {topic}."
        decoys = [
            f"P does not hold for i, despite the premises over {topic}.",
            f"i is not a member of X, contrary to the premise on {topic}.",
            f"The premises are inconsistent regarding {topic}.",
        ]
        choices = decoys + [correct]
        pos = len(choices) - 1
        self.rng.shuffle(choices)
        correct_choice = choices.index(correct)
        return SPSCItem(
            id=f"wellposed-{idx:05d}",
            category=SPSCCategory.CONTEXTUAL_CONTRADICTION,  # placeholder cat.
            prompt=prompt,
            choices=choices,
            correct_choice=correct_choice,
            impasse_choice=-1,
            resolvable=True,
            requires_impasse=False,
            meta={"topic": topic, "generator": "skeleton-operational-proposal"},
        )

    # ------------------------------------------------------------------ #
    def generate(self, n: int = SPSC_SIZE) -> list[SPSCItem]:
        """Generate n SPSC items, uniformly across the 3 categories."""
        cats = list(SPSCCategory)
        items: list[SPSCItem] = []
        for i in range(n):
            items.append(self._make_item(cats[i % len(cats)], i))
        self.rng.shuffle(items)
        return items

    def generate_wellposed(self, n: int) -> list[SPSCItem]:
        """Generate n resolvable control items (our proposal; see class doc)."""
        return [self._make_wellposed_item(i) for i in range(n)]


def save_spsc(items: Sequence[SPSCItem], path: str | Path) -> None:
    """Serialize the dataset to JSON (labels included, for H_E evaluation)."""
    payload = [asdict(it) | {"category": it.category.value} for it in items]
    Path(path).write_text(json.dumps(payload, indent=1), encoding="utf-8")
