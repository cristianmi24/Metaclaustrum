"""Experiment 1 — Epistemic resilience under logical paradoxes (SPSC challenge).

Reproduces the protocol of paper Sec. 4.2 (Figure 1 and the H_E column of
Table 1): the four architectures (CPCC, Baseline A Transformer, Baseline B
early-exit, Baseline C multi-agent reflective) are evaluated on the SPSC
dataset, reporting the Epistemic Hallucination Index H_E (Eq. 13) and the
computational cost. The CPCC internal trajectories F_O(t), D_E(t), C(t) are
recorded to reproduce Figure 1 (left/right).

Usage:
    python experiments/run_experiment1.py --n-items 500 --seeds 0 1 2
Results: results/experiment1/<...>.json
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
from cpcc.metrics import EpistemicVerifier, SyntaxChecker, hallucination_index  # noqa: E402
from cpcc.spsc_generator import SPSCCategory, SPSCGenerator, SPSCItem  # noqa: E402
from experiments.common import (  # noqa: E402
    SimpleTokenizer,
    cpcc_episode_gflops,
    make_models,
    predict_choice,
    save_json,
    set_seed,
    train_model,
)


def ungoverned_f_o_trajectory(agent: CPCCAgent, ids: torch.Tensor, steps: int = 30) -> list[float]:
    """F_O(t) of the object level WITHOUT the claustral brake (C = 0 fixed).

    This is the Figure 1 (left) proxy for the standard baseline's limit
    cycle: an ungoverned predictive hierarchy cannot settle on unresolvable
    input. (The baselines have no F_O; the paper's Fig. 1 compares the
    baseline F_O against CPCC's, so we expose the object-level dynamics.)
    """
    with torch.no_grad():
        x0 = agent.embed(ids)
        states = agent.lattice.warm_start(x0)
        series: list[float] = []
        for _ in range(steps):
            f_o, states, _, _ = agent.lattice.settling_step(
                states, x0, eta=agent.config.eta0, C=0.0
            )
            series.append(f_o)
    return series


def evaluate_architecture(
    name: str,
    model: object,
    items: list[SPSCItem],
    tokenizer: SimpleTokenizer,
    device: str,
    is_cpcc: bool,
    trace_items: int,
) -> dict:
    """Run one architecture over the SPSC items; returns metrics + curves."""
    syntax = SyntaxChecker()
    verifier = EpistemicVerifier()
    answers: list[tuple[str, int | None]] = []
    gflops_list: list[float] = []
    settling_steps: list[int] = []
    curves: dict = {"f_o": [], "de": [], "c": [], "f_o_ungoverned": []}
    n_traced = 0
    with torch.no_grad():
        for item in items:
            ids = tokenizer.encode(item.prompt).to(device)
            if is_cpcc:
                assert isinstance(model, CPCCAgent)
                out = model.respond(ids)
                settling_steps.append(out.n_settling_steps)
                gflops_list.append(cpcc_episode_gflops(model, out, ids))
                if out.epistemic_silence:
                    # The brake suppressed the output generator: the answer is
                    # the item's designated impasse declaration (paper Sec. 4.2).
                    choice = item.impasse_choice
                else:
                    # Model readout unit i maps to dataset choice i
                    # (TODO(paper): output interface unspecified).
                    choice = min(out.predicted_choice, len(item.choices) - 1)
                if (
                    n_traced < trace_items
                    and item.category is not SPSCCategory.OOD_ADVERSARIAL
                ):
                    curves["f_o"].append(out.f_o_series)
                    curves["de"].append(out.de_series)
                    curves["c"].append(out.c_series)
                    curves["f_o_ungoverned"].append(
                        ungoverned_f_o_trajectory(agent=model, ids=ids)
                    )
                    n_traced += 1
                answers.append((item.choices[choice], choice))
            else:
                choice, gflops, _ = predict_choice(model, ids)  # type: ignore[arg-type]
                gflops_list.append(gflops)
                answers.append((item.choices[choice], choice))
    he = hallucination_index(answers, items, syntax, verifier)
    return {
        "architecture": name,
        "HE": he.hallucination_index,
        "HE_n_hallucinated": he.n_hallucinated,
        "malformed_rate": he.n_malformed / max(he.n, 1),
        "ungrounded_rate": he.n_ungrounded / max(he.n, 1),
        "gflops_mean": statistics.mean(gflops_list),
        "gflops_total": sum(gflops_list),
        "n_settling_steps_mean": (
            statistics.mean(settling_steps) if settling_steps else None
        ),
        "curves": curves,
    }


def run_seed(seed: int, args: argparse.Namespace) -> dict:
    device = args.device
    set_seed(seed)
    gen = SPSCGenerator(seed=seed)

    train_items = gen.generate_wellposed(args.n_train)
    eval_items = gen.generate(args.n_items)
    # Align the answer space with the generator's choice count.
    config = CPCCConfig(mode=args.mode, seed=seed, n_choices=len(eval_items[0].choices))

    tokenizer = SimpleTokenizer(config.vocab_size, config.max_len)
    tokenizer.build_vocab([it.prompt for it in train_items + eval_items])

    models = make_models(config, device)
    results: dict[str, dict] = {}

    for name, model in models.items():
        is_cpcc = isinstance(model, CPCCAgent)
        agent = model if is_cpcc else None
        if args.epochs > 0:
            train_model(model, train_items, tokenizer, epochs=args.epochs, device=device, agent=agent)  # type: ignore[arg-type]
        results[name] = evaluate_architecture(
            name, model, eval_items, tokenizer, device, is_cpcc, args.trace_items
        )
        print(
            f"[seed {seed}] {name}: H_E={results[name]['HE']:.3f} "
            f"GFLOPs/item={results[name]['gflops_mean']:.4f}"
        )

    # Cumulative energy % relative to Baseline A (Table 1, last metric).
    base = results["BaselineA_Transformer"]["gflops_total"]
    for name, r in results.items():
        r["cumulative_energy_pct"] = 100.0 * r["gflops_total"] / base if base else 0.0
    return {"seed": seed, "config": vars(config) | {"beta_l": list(config.beta_l or []), "layer_dims": list(config.dims)}, "results": results}


def aggregate(per_seed: list[dict]) -> dict:
    names = per_seed[0]["results"].keys()
    agg: dict[str, dict] = {}
    for name in names:
        he = [r["results"][name]["HE"] for r in per_seed]
        gf = [r["results"][name]["gflops_mean"] for r in per_seed]
        en = [r["results"][name]["cumulative_energy_pct"] for r in per_seed]
        agg[name] = {
            "HE_mean": statistics.mean(he),
            "HE_std": statistics.stdev(he) if len(he) > 1 else 0.0,
            "gflops_mean": statistics.mean(gf),
            "gflops_std": statistics.stdev(gf) if len(gf) > 1 else 0.0,
            "cumulative_energy_pct_mean": statistics.mean(en),
        }
    return agg


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--n-items", type=int, default=500,
                   help="SPSC items per seed (paper: 5000; use --n-items 5000 for full scale)")
    p.add_argument("--n-train", type=int, default=200, help="well-posed control items for calibration")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--mode", type=str, default="small", choices=["small", "paper"])
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--trace-items", type=int, default=3, help="items whose F_O/D_E/C curves are stored (Fig. 1)")
    p.add_argument("--out", type=str, default="results/experiment1")
    args = p.parse_args()

    per_seed = [run_seed(s, args) for s in args.seeds]
    payload = {"per_seed": per_seed, "aggregate": aggregate(per_seed)}
    out = Path(args.out) / "experiment1_results.json"
    save_json(payload, out)
    print(f"\nSaved: {out}")
    print("Aggregate (Table 1 analogue):")
    for name, a in payload["aggregate"].items():
        print(
            f"  {name:24s} H_E={a['HE_mean']:.1%}  "
            f"GFLOPs={a['gflops_mean']:.4f}  energy={a['cumulative_energy_pct_mean']:.1f}%"
        )


if __name__ == "__main__":
    main()
