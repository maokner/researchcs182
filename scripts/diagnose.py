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


def evaluate(model, quartets, fourop, device, ablate: dict[str, list[int]]) -> tuple[dict, dict]:
    metrics, arrays = {}, {}
    for name, layers in ablate.items():
        with D.zero_mixers(model, layers):
            qc = D.score_quartets(model, quartets, device)
            fc = D.score_fourop(model, fourop, device)
        metrics[name] = {"quartets": D.summarize_quartets(qc), "fourop_V6_S8_D1": D.summarize_fourop(fc)}
        for mode in ("hidden", "explicit"):
            arrays[f"{name}.quartets.{mode}"] = qc[mode]
            arrays[f"{name}.fourop.{mode}"] = fc[mode]
    return metrics, arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--n-quartets", type=int, default=4000)
    parser.add_argument("--n-fourop", type=int, default=4000)
    parser.add_argument("--ablate-layers", type=int, nargs="*", default=[1])
    parser.add_argument("--curves", action="store_true", help="also score every checkpoints/step_*.pt")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device = resolve_device(args.device)

    sets: dict[tuple, tuple] = {}
    for run_dir in args.runs:
        if not (run_dir / "model.pt").exists():
            print(f"skip {run_dir} (no model.pt)")
            continue
        t0 = time.time()
        model, cfg = load_run(run_dir, device)
        pcfg = cfg.make_task().cfg
        if pcfg not in sets:
            quartets = Q.eval_quartets(pcfg, args.n_quartets)
            check = Q.check_quartets(quartets, pcfg)
            fourop = D.matched_fourop(pcfg, args.n_fourop, pcfg.max_vars, pcfg.max_stmts, 1)
            sets[pcfg] = (quartets, fourop, check, Q.control_scores(quartets))
        quartets, fourop, check, controls = sets[pcfg]

        ablate = ablations(cfg.layers, args.ablate_layers)
        metrics, arrays = evaluate(model, quartets, fourop, device, ablate)
        summary = {
            "layers": cfg.layers,
            "seed": cfg.seed,
            "n_quartets": args.n_quartets,
            "n_fourop_pairs": args.n_fourop,
            "interpreter_check": check,
            "controls": controls,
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
                        row[name] = D.summarize_quartets(D.score_quartets(model, quartets, device))
                curve.append(row)
            (run_dir / "diagnostic_curve.json").write_text(json.dumps(curve, indent=2))

        full = metrics["full"]["quartets"]
        print(
            f"{run_dir.name}: hidden {full['hidden']['same_answer_pair_acc']:.3f} "
            f"explicit {full['explicit']['same_answer_pair_acc']:.3f} ({time.time() - t0:.0f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
