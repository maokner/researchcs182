"""Score trained runs on the experiment 4 diagnostic (counterbalanced quartets) and its controls.

For every run directory (one with config.json and model.pt) this writes:
    diagnostic.json        metrics for the final model, with and without each ablated mixer
    diagnostic.npz         per-prompt correctness behind those metrics
    diagnostic_curve.json  quartet metrics at every saved checkpoint (with --curves)

Every quartet prompt is first verified with the independent interpreter; the script stops if any check fails.

Example:
    python scripts/diagnose.py runs/exp4/*_s1? --ablate-layers 1 --curves
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from icl import blocks as BL
from icl import diagnostic as D
from icl import quartets as Q
from icl.model import ICLModel
from icl.train import TrainConfig, resolve_device


def load_run(run_dir: Path, device: torch.device, weights: Path | None = None) -> tuple[ICLModel, TrainConfig]:
    train = json.loads((run_dir / "config.json").read_text())["train"]
    cfg = TrainConfig(**train)
    task = cfg.make_task()
    model = ICLModel(cfg.model(task.vocab_size)).to(device)
    model.load_state_dict(torch.load(weights or run_dir / "model.pt", map_location=device))
    model.eval()
    return model, cfg


def ablations(layers: str, requested: list[int]) -> dict[str, list[int]]:
    """'full' plus one entry per requested layer, named by its mixer kind, e.g. 'zero_L1_A'."""
    out = {"full": []}
    for i in requested:
        if i < len(layers):
            out[f"zero_L{i}_{layers[i]}"] = [i]
    return out


def evaluate(model, sets: dict, device, ablate: dict[str, list[int]]) -> tuple[dict, dict]:
    """Score every prompt set with the full model and with each ablation."""
    metrics, arrays = {}, {}
    for name, layers in ablate.items():
        with D.zero_mixers(model, layers):
            qc = D.score_quartets(model, sets["quartets"], device)
            fc = D.score_fourop(model, sets["fourop"], device)
            bc = {key: D.score_blocks(model, b, device) for key, b in sets["blocks"].items()}
        metrics[name] = {
            "quartets": D.summarize_quartets(qc),
            "fourop_V6_S8_D1": D.summarize_fourop(fc),
            "blocks": {key: D.summarize_blocks(c) for key, c in bc.items()},
        }
        for mode in ("hidden", "explicit"):
            arrays[f"{name}.quartets.{mode}"] = qc[mode]
            arrays[f"{name}.fourop.{mode}"] = fc[mode]
            for key, c in bc.items():
                arrays[f"{name}.blocks_{key}.{mode}"] = c[mode]
    return metrics, arrays


def make_sets(pcfg, args) -> tuple[dict, dict, dict]:
    """Fixed prompt sets, their interpreter checks and the partial-reader controls."""
    quartets = Q.eval_quartets(pcfg, args.n_quartets)
    blocks = {key: BL.eval_blocks(pcfg, args.n_blocks, pat) for key, pat in BL.PATTERNS.items()}
    check = {"quartets": Q.check_quartets(quartets, pcfg)}
    controls = {"quartets": Q.control_scores(quartets)}
    for i, (key, b) in enumerate(blocks.items()):
        check[f"blocks_{key}"] = BL.check_blocks(b, pcfg)
        fit = BL.make_blocks(np.random.default_rng([7, 2026, i]), pcfg, 10000, BL.PATTERNS[key])
        controls[f"blocks_{key}"] = BL.control_scores(b, fit)
    sets = {
        "quartets": quartets,
        "fourop": D.matched_fourop(pcfg, args.n_fourop, pcfg.max_vars, pcfg.max_stmts, 1),
        "blocks": blocks,
    }
    curve_sets = {key: BL.eval_blocks(pcfg, args.n_curve_blocks, pat) for key, pat in BL.PATTERNS.items()}
    return sets, {"checks": check, "controls": controls}, curve_sets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--n-quartets", type=int, default=4000)
    parser.add_argument("--n-fourop", type=int, default=4000)
    parser.add_argument("--n-blocks", type=int, default=1500, help="blocks per pattern")
    parser.add_argument("--n-curve-blocks", type=int, default=250, help="blocks per pattern for --curves")
    parser.add_argument("--ablate-layers", type=int, nargs="*", default=[1])
    parser.add_argument("--curves", action="store_true", help="also score every checkpoints/step_*.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-unfinished", action="store_true", help="also score runs without final_eval.json")
    args = parser.parse_args()
    device = resolve_device(args.device)

    cache: dict = {}
    for run_dir in args.runs:
        if not (run_dir / "model.pt").exists():
            print(f"skip {run_dir} (no model.pt)")
            continue
        if not (run_dir / "final_eval.json").exists() and not args.allow_unfinished:
            # model.pt is rewritten at every evaluation, so only a finished run has its final weights.
            print(f"skip {run_dir} (still training: no final_eval.json)")
            continue
        t0 = time.time()
        model, cfg = load_run(run_dir, device)
        pcfg = cfg.make_task().cfg
        if pcfg not in cache:
            cache[pcfg] = make_sets(pcfg, args)
        sets, verified, curve_sets = cache[pcfg]

        ablate = ablations(cfg.layers, args.ablate_layers)
        metrics, arrays = evaluate(model, sets, device, ablate)
        summary = {
            "layers": cfg.layers,
            "seed": cfg.seed,
            "n_quartets": args.n_quartets,
            "n_fourop_pairs": args.n_fourop,
            "n_blocks_per_pattern": args.n_blocks,
            "patterns": {k: list(v) for k, v in BL.PATTERNS.items()},
            "interpreter_check": verified["checks"],
            "controls": verified["controls"],
            "metrics": metrics,
        }
        (run_dir / "diagnostic.json").write_text(json.dumps(summary, indent=2))
        np.savez_compressed(run_dir / "diagnostic.npz", **arrays)

        if args.curves:
            curve = []
            for ckpt in sorted((run_dir / "checkpoints").glob("step_*.pt")):
                step = int(re.search(r"step_(\d+)", ckpt.name).group(1))
                model.load_state_dict(torch.load(ckpt, map_location=device))
                row = {"step": step}
                for name, layers in ablate.items():
                    with D.zero_mixers(model, layers):
                        row[name] = {
                            key: D.summarize_blocks(D.score_blocks(model, b, device)) for key, b in curve_sets.items()
                        }
                curve.append(row)
            (run_dir / "diagnostic_curve.json").write_text(json.dumps(curve, indent=2))

        full = metrics["full"]
        parts = [f"quartets {full['quartets']['hidden']['same_answer_pair_acc']:.3f}"]
        for key, m in full["blocks"].items():
            parts.append(
                f"{key} {m['hidden']['same_answer_group_acc']:.3f}/{m['explicit']['same_answer_group_acc']:.3f}"
            )
        print(f"{run_dir.name}: " + " | ".join(parts) + f" ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
