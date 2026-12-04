"""Paired-accuracy evaluation.

For each condition (number of commands K, demonstrations per command D, nonce or direct) we build
prompt pairs that are identical except that the queried command has a different meaning in each.
A pair counts as correct only if the model answers both prompts correctly, so a model that ignores
the demonstrations scores about 0.
Evaluation prompts depend only on the condition, so every run is scored on exactly the same prompts.
"""

from __future__ import annotations

import contextlib

import numpy as np
import torch

from icl.data import TaskConfig, eval_rng, paired_spec, render, sample_spec, used_length

EVAL_CMDS = (1, 2, 4, 8)
EVAL_DEMOS = (0, 1, 2, 3, 4)


def autocast(device: torch.device) -> contextlib.AbstractContextManager:
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


@torch.no_grad()
def predict_answers(
    model: torch.nn.Module,
    tokens: np.ndarray,
    query_pos: np.ndarray,
    device: torch.device,
    chunk: int = 1024,
) -> np.ndarray:
    was_training = model.training
    model.eval()
    preds = []
    for s in range(0, len(tokens), chunk):
        t = torch.from_numpy(tokens[s : s + chunk]).to(device)
        qp = torch.from_numpy(query_pos[s : s + chunk]).to(device)
        with autocast(device):
            logits = model(t)
        preds.append(logits[torch.arange(len(t), device=device), qp].argmax(-1).cpu().numpy())
    model.train(was_training)
    return np.concatenate(preds)


def paired_correct(
    model: torch.nn.Module,
    task: TaskConfig,
    device: torch.device,
    *,
    n_cmds: int,
    n_demos: int,
    direct: bool,
    n_pairs: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-prompt correctness for both halves of each pair."""
    rng = eval_rng(n_cmds, n_demos, direct)
    spec_a = sample_spec(rng, task, n_pairs, n_cmds=n_cmds, n_demos=n_demos, direct=direct)
    spec_b = paired_spec(rng, spec_a)
    length = used_length(spec_a)
    out = []
    for spec in (spec_a, spec_b):
        batch = render(spec)
        pred = predict_answers(model, batch.tokens[:, :length], batch.query_pos, device)
        out.append(pred == batch.answer)
    return out[0], out[1]


def condition_key(direct: bool, n_cmds: int, n_demos: int) -> str:
    return f"{'direct' if direct else 'nonce'}/K{n_cmds}/D{n_demos}"


def evaluate_grid(
    model: torch.nn.Module,
    task: TaskConfig,
    device: torch.device,
    n_pairs: int,
    cmds: tuple[int, ...] = EVAL_CMDS,
    demos: tuple[int, ...] = EVAL_DEMOS,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    results = {}
    for direct in (False, True):
        for k in cmds:
            if k > task.max_cmds:
                continue
            for d in demos:
                if d > task.max_demos:
                    continue
                results[condition_key(direct, k, d)] = paired_correct(
                    model, task, device, n_cmds=k, n_demos=d, direct=direct, n_pairs=n_pairs
                )
    return results


def summarize(correct: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
    a, b = correct
    return {
        "paired_acc": float((a & b).mean()),
        "acc": float(np.concatenate([a, b]).mean()),
        "n_pairs": len(a),
    }
