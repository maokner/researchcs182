"""Paired-accuracy evaluation.

For each condition we build prompt pairs that are identical except that the made-up command has a different
meaning in each, so the two answers differ.
A pair counts as correct only if the model answers both prompts correctly, so a model that ignores the
demonstrations scores about 0.
Evaluation prompts depend only on the task and condition, so every run is scored on exactly the same prompts.
"""

from __future__ import annotations

import contextlib

import numpy as np
import torch

from icl.tasks import condition_key, eval_rng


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


def paired_correct(model, task, device: torch.device, cond: dict, n_pairs: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-prompt correctness for both halves of each pair."""
    a, b = task.paired(eval_rng(task, cond), n_pairs, cond)
    pred_a = predict_answers(model, a.tokens, a.query_pos, device)
    pred_b = predict_answers(model, b.tokens, b.query_pos, device)
    return pred_a == a.answer, pred_b == b.answer


def evaluate_grid(model, task, device: torch.device, n_pairs: int) -> dict[str, tuple[dict, np.ndarray, np.ndarray]]:
    results = {}
    for cond in task.eval_conditions():
        results[condition_key(task, cond)] = (cond, *paired_correct(model, task, device, cond, n_pairs))
    return results


def summarize(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    return {
        "paired_acc": float((correct_a & correct_b).mean()),
        "acc": float(np.concatenate([correct_a, correct_b]).mean()),
        "n_pairs": len(correct_a),
    }
