"""Experiment 2 — Resource allocation efficiency and phase-space topology.

Reproduces the protocol of paper Sec. 4.3 (Figure 2): a continuous
computation sequence alternating STOCHASTICALLY between low-complexity
(well-posed) classification tasks and high-complexity (SPSC adversarial)
blocks. We quantify cumulative GFLOPs per condition, the convergence latency
of the internal errors, and the (F_O, D_E) phase-space trajectory showing the
CPCC Homeostatic Attractor vs. the ungoverned limit cycle.

Usage:
    python experiments/run_experiment2.py --steps 2000
Results: results/experiment2/experiment2_results.json
"""
from __future__ import annotations

import argparse
import random
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cpcc.agent import CPCCAgent  # noqa: E402
from cpcc.config import CPCCConfig  # noqa: E402
from cpcc.spsc_generator import SPSCGenerator, SPSCItem  # noqa: E402
from experiments.common import (  # noqa: E402
    SimpleTokenizer,
    cpcc_episode_gflops,
    make_models,
    predict_choice,
    save_json,
    set_seed,
    train_model,
)
from experiments.run_experiment1 import ungoverned_f_o_trajectory  # noqa: E402


def run_trial(seed: int, args: argparse.Namespace) -> dict:
    device = args.device
    set_seed(seed)
    rng = random.Random(seed)
    gen = SPSCGenerator(seed=seed)

    train_items = gen.generate_wellposed(args.n_train)
    simple_pool = gen.generate_wellposed(max(args.steps // 2, 8))
    complex_pool = gen.generate(max(args.steps // 2, 8))
    config = CPCCConfig(
        mode=args.mode, seed=seed, n_choices=len(complex_pool[0].choices)
    )

    tokenizer = SimpleTokenizer(config.vocab_size, config.max_len)
    tokenizer.build_vocab([it.prompt for it in simple_pool + complex_pool])

    models = make_models(config, device)
    for name, model in models.items():
        if args.epochs > 0:
            train_model(
                model, train_items, tokenizer, epochs=args.epochs, device=device,
                agent=model if isinstance(model, CPCCAgent) else None,  # type: ignore[arg-type]
            )

    # Stochastic alternation simple/complex (paper Sec. 4.3).
    schedule = [rng.random() < 0.5 for _ in range(args.steps)]  # True = simple

    phase: dict[str, dict] = {}
    with torch.no_grad():
        for name, model in models.items():
            is_cpcc = isinstance(model, CPCCAgent)
            assert model is not None
            stats = {
                "simple": {"gflops": [], "steps": [], "correct": 0, "n": 0},
                "complex": {"gflops": [], "steps": [], "correct": 0, "n": 0},
            }
            traj_fo_de: list[tuple[float, float]] = []
            for i, simple in enumerate(schedule):
                pool: list[SPSCItem] = simple_pool if simple else complex_pool
                item = pool[i % len(pool)]
                ids = tokenizer.encode(item.prompt).to(device)
                cond = "simple" if simple else "complex"
                if is_cpcc:
                    assert isinstance(model, CPCCAgent)
                    out = model.respond(ids)
                    gf = cpcc_episode_gflops(model, out, ids)
                    stats[cond]["steps"].append(out.n_settling_steps)
                    choice = (
                        item.impasse_choice
                        if out.epistemic_silence
                        else min(out.predicted_choice, len(item.choices) - 1)
                    )
                    stats[cond]["correct"] += int(choice == item.correct_choice)
                    if len(traj_fo_de) < args.phase_points:
                        de = out.de_series[-1] if out.de_series else 0.0
                        fo = out.f_o_series[-1] if out.f_o_series else 0.0
                        traj_fo_de.append((fo, de))
                else:
                    choice, gf, _ = predict_choice(model, ids)  # type: ignore[arg-type]
                    stats[cond]["steps"].append(1)
                    stats[cond]["correct"] += int(choice == item.correct_choice)
                stats[cond]["gflops"].append(gf)
                stats[cond]["n"] += 1

            phase[name] = {
                "simple_gflops_mean": statistics.mean(stats["simple"]["gflops"]) if stats["simple"]["gflops"] else 0.0,
                "complex_gflops_mean": statistics.mean(stats["complex"]["gflops"]) if stats["complex"]["gflops"] else 0.0,
                "cumulative_gflops": sum(stats["simple"]["gflops"]) + sum(stats["complex"]["gflops"]),
                "simple_accuracy": stats["simple"]["correct"] / max(stats["simple"]["n"], 1),
                "complex_accuracy": stats["complex"]["correct"] / max(stats["complex"]["n"], 1),
                "simple_steps_mean": statistics.mean(stats["simple"]["steps"]),
                "complex_steps_mean": statistics.mean(stats["complex"]["steps"]),
            }

    # Figure 2: phase-space trajectory (F_O vs D_E) for CPCC vs the ungoverned
    # object level on one paradoxical item.
    agent = models["CPCC"]
    assert isinstance(agent, CPCCAgent)
    paradox = complex_pool[0]
    ids = tokenizer.encode(paradox.prompt).to(device)
    governed = agent.respond(ids)
    phase_space = {
        "cpcc_f_o": governed.f_o_series,
        "cpcc_de": governed.de_series,
        "cpcc_c": governed.c_series,
        "ungoverned_f_o": ungoverned_f_o_trajectory(agent, ids, steps=args.phase_points),
        "theta": agent.brake.theta,
    }

    base = phase["BaselineA_Transformer"]["cumulative_gflops"]
    for name, r in phase.items():
        r["cumulative_energy_pct"] = 100.0 * r["cumulative_gflops"] / base if base else 0.0
    return {
        "seed": seed,
        "schedule_simple_fraction": sum(schedule) / len(schedule),
        "phase": phase,
        "phase_space": phase_space,
        "config": {"mode": config.mode, "L": config.L, "K_base": config.K_base},
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=1000, help="length of the alternating sequence")
    p.add_argument("--n-train", type=int, default=100)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--mode", type=str, default="small", choices=["small", "paper"])
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--phase-points", type=int, default=40, help="points of the Fig. 2 trajectory")
    p.add_argument("--out", type=str, default="results/experiment2")
    args = p.parse_args()

    trials = [run_trial(s, args) for s in args.seeds]
    payload = {"trials": trials}
    out = Path(args.out) / "experiment2_results.json"
    save_json(payload, out)
    print(f"Saved: {out}")
    last = trials[-1]
    print("Cumulative energy % (rel. Baseline A) — Table 1 analogue:")
    for name, r in last["phase"].items():
        print(
            f"  {name:24s} simple={r['simple_gflops_mean']:.4f}  "
            f"complex={r['complex_gflops_mean']:.4f}  cumulative={r['cumulative_energy_pct']:.1f}%"
        )


if __name__ == "__main__":
    main()
