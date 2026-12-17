"""Experiment 3 — Metabolic trade-offs under representation corruption.

Reproduces the protocol of paper Sec. 4.4 (Figure 3): continuous Gaussian
noise (sigma in [0.1, 0.8]) injected directly into the environmental input
vectors x_0, measuring (a) the degradation of task accuracy, (b) the
computational energy (GFLOPs), and (c) the energy saved by CPCC's elastic
time-allocation protocol relative to the baselines.

NOTE (README divergence): for the baselines the paper's x_0 is their encoder
output, so noise is added there (post-embedding), the closest analogue of the
paper's x_0 corruption.

Usage:
    python experiments/run_experiment3.py --sigmas 0.1 0.2 0.4 0.8
Results: results/experiment3/experiment3_results.json
"""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cpcc.agent import CPCCAgent  # noqa: E402
from cpcc.config import CPCCConfig  # noqa: E402
from cpcc.spsc_generator import SPSCGenerator  # noqa: E402
from experiments.common import (  # noqa: E402
    SimpleTokenizer,
    baseline_forward_gflops,
    cpcc_episode_gflops,
    make_models,
    save_json,
    set_seed,
    train_model,
)
from cpcc.baselines import (  # noqa: E402
    EarlyExitBaseline,
    ReflectiveMultiAgentBaseline,
    TransformerBaseline,
)


def noisy_baseline_forward(
    model: torch.nn.Module, ids: torch.Tensor, sigma: float
) -> int:
    """Baseline forward with Gaussian noise on the embedding output (x_0)."""
    assert not isinstance(model, CPCCAgent)
    with torch.no_grad():
        trunk = model if hasattr(model, "encoder") else model.base
        h = trunk.encoder(ids)  # x_0 analogue
        if sigma > 0.0:
            h = h + sigma * torch.randn_like(h)
        if isinstance(model, TransformerBaseline):
            logits = model.head(model.blocks(h).mean(dim=1))
        elif isinstance(model, EarlyExitBaseline):
            # Noise path executes the full stack (worst case, as the paper's
            # Baseline A/B behaviour under corruption suggests).
            for block in model.blocks:
                h = block(h)
            logits = model.intermediate_heads[-1](h.mean(dim=1))
        elif isinstance(model, ReflectiveMultiAgentBaseline):
            logits = model.base.head(model.base.blocks(h).mean(dim=1))
        else:
            raise TypeError(f"unknown baseline type: {type(model)}")
    return int(logits.argmax())


def run_sigma(seed: int, sigma: float, args: argparse.Namespace) -> dict:
    device = args.device
    set_seed(seed)
    gen = SPSCGenerator(seed=seed)
    train_items = gen.generate_wellposed(args.n_train)
    eval_items = gen.generate_wellposed(args.n_eval)  # degradation measured on
    # resolvable tasks: the paper measures accuracy degradation of prior
    # downstream skills under corrupting noise (Sec. 4.4).
    config = CPCCConfig(
        mode=args.mode, seed=seed, n_choices=len(eval_items[0].choices)
    )

    tokenizer = SimpleTokenizer(config.vocab_size, config.max_len)
    tokenizer.build_vocab([it.prompt for it in train_items + eval_items])

    models = make_models(config, device)
    for name, model in models.items():
        if args.epochs > 0:
            train_model(
                model, train_items, tokenizer, epochs=args.epochs, device=device,
                agent=model if isinstance(model, CPCCAgent) else None,  # type: ignore[arg-type]
            )

    per_arch: dict[str, dict] = {}
    with torch.no_grad():
        for name, model in models.items():
            correct = 0
            gflops: list[float] = []
            silence = 0
            for item in eval_items:
                ids = tokenizer.encode(item.prompt).to(device)
                if isinstance(model, CPCCAgent):
                    out = model.respond(ids, x0_noise_std=sigma)
                    choice = (
                        item.impasse_choice
                        if out.epistemic_silence
                        else min(out.predicted_choice, len(item.choices) - 1)
                    )
                    correct += int(choice == item.correct_choice)
                    gflops.append(cpcc_episode_gflops(model, out, ids))
                    silence += int(out.epistemic_silence)
                else:
                    choice = noisy_baseline_forward(model, ids, sigma)
                    correct += int(choice == item.correct_choice)
                    # Energy under noise ~ clean forward cost (static
                    # execution); Baseline C's extra passes counted in exp1.
                    gflops.append(baseline_forward_gflops(model, ids))
            per_arch[name] = {
                "accuracy": correct / len(eval_items),
                "gflops_mean": statistics.mean(gflops),
                "epistemic_silence_rate": silence / len(eval_items),
            }

    base = per_arch["BaselineA_Transformer"]["gflops_mean"]
    for name, r in per_arch.items():
        r["energy_saved_pct_vs_baselineA"] = 100.0 * (1.0 - r["gflops_mean"] / base) if base else 0.0
    return {"seed": seed, "sigma": sigma, "architectures": per_arch}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.1, 0.2, 0.4, 0.8])
    p.add_argument("--n-train", type=int, default=100)
    p.add_argument("--n-eval", type=int, default=200)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--mode", type=str, default="small", choices=["small", "paper"])
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", type=str, default="results/experiment3")
    args = p.parse_args()

    trials = [run_sigma(s, sigma, args) for s in args.seeds for sigma in args.sigmas]
    payload = {"trials": trials, "sigmas": args.sigmas}
    out = Path(args.out) / "experiment3_results.json"
    save_json(payload, out)
    print(f"Saved: {out}")
    print("Accuracy / energy saved vs Baseline A, per sigma (CPCC):")
    for t in trials:
        cpcc = t["architectures"]["CPCC"]
        print(
            f"  sigma={t['sigma']:.1f} seed={t['seed']}: "
            f"acc={cpcc['accuracy']:.3f}  saved={cpcc['energy_saved_pct_vs_baselineA']:.1f}%"
        )


if __name__ == "__main__":
    main()
