"""CPCC: Cortico-Claustrum Predictive Coding — independent PyTorch skeleton.

Reimplementation of the framework described in "Endogenous Metacognitive
Governance via Cortico-Claustrum Predictive Coding Loops" (Eqs. 1-14).

This is an independent reimplementation, NOT an exact replica: the paper's
official code (github.com/edutlan/cpcc-metacognition-core, per its Data and
Code Availability section) was not available when this package was written,
and the SPSC dataset generator is unspecified in the paper.
"""

from cpcc.config import CPCCConfig
from cpcc.cortical_lattice import PredictiveCodingNet, InferenceTrace
from cpcc.l6_sensors import L6Car3SensorBank
from cpcc.claustral_hub import ClaustralHub
from cpcc.epistemic_brake import EpistemicBrake, ReceptorProfile
from cpcc.spsc_generator import SPSCGenerator, SPSCItem, SPSCCategory
from cpcc.metrics import (
    SyntaxChecker,
    EpistemicVerifier,
    hallucination_index,
    FLOPsCounter,
    estimate_forward_flops,
)
from cpcc.baselines import (
    TransformerBaseline,
    EarlyExitBaseline,
    ReflectiveMultiAgentBaseline,
)
from cpcc.agent import CPCCAgent, AgentOutput

__version__ = "0.1.0"

__all__ = [
    "CPCCConfig",
    "PredictiveCodingNet",
    "InferenceTrace",
    "L6Car3SensorBank",
    "ClaustralHub",
    "EpistemicBrake",
    "ReceptorProfile",
    "SPSCGenerator",
    "SPSCItem",
    "SPSCCategory",
    "SyntaxChecker",
    "EpistemicVerifier",
    "hallucination_index",
    "FLOPsCounter",
    "estimate_forward_flops",
    "TransformerBaseline",
    "EarlyExitBaseline",
    "ReflectiveMultiAgentBaseline",
    "CPCCAgent",
    "AgentOutput",
]
