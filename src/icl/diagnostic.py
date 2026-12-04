"""Experiment 4 evaluation: counterbalanced quartets, matched four-operation pairs, and mixer ablations.

Everything here scores a trained model on fixed prompt sets that depend only on the set's size, so all runs are scored
on identical prompts.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import numpy as np
import torch

from icl import blocks as BL
from icl import programs as P
from icl import quartets as Q
from icl.data import Batch
from icl.evaluate import predict_answers

FOUROP_SEED = (5, 2026)


@contextlib.contextmanager
def zero_mixers(model: torch.nn.Module, layers: Iterable[int]) -> Iterator[None]:
    """Remove the given layers' mixer outputs from the residual stream (the MLPs still run)."""
    handles = [model.blocks[i].mixer.register_forward_hook(lambda _m, _inp, out: torch.zeros_like(out)) for i in layers]
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@dataclass(frozen=True)
class MatchedFourOp:
    """Experiment 2 style pairs (same programs, two different meanings), rendered hidden and explicit.

    Unlike the experiment 2 evaluation, the hidden and explicit versions use the very same programs.
    """

    hidden_a: Batch
    hidden_b: Batch
    explicit_a: Batch
    explicit_b: Batch


def matched_fourop(cfg: P.ProgramConfig, n: int, n_vars: int, n_stmts: int, n_demos: int = 1) -> MatchedFourOp:
    rng = np.random.default_rng([*FOUROP_SEED, n, n_vars, n_stmts, n_demos])
    prompts = P.sample_prompts(rng, cfg, n, n_vars=n_vars, n_stmts=n_stmts, n_demos=n_demos, direct=False)
    other = P.with_other_meaning(rng, prompts)

    def explicit(p: P.ProgramPrompts) -> P.ProgramPrompts:
        return P.ProgramPrompts(p.programs, p.n_demos, p.nonce, np.ones_like(p.direct), p.meaning)

    batches = [P.render(p, cfg) for p in (prompts, other, explicit(prompts), explicit(other))]
    length = max(P.used_length(b) for b in batches)
    trimmed = [Batch(b.tokens[:, :length], b.loss_mask[:, :length], b.query_pos, b.answer) for b in batches]
    return MatchedFourOp(*trimmed)


def correct(model: torch.nn.Module, batch: Batch, device: torch.device) -> np.ndarray:
    return predict_answers(model, batch.tokens, batch.query_pos, device) == batch.answer


def score_quartets(model: torch.nn.Module, q: Q.Quartets, device: torch.device) -> dict[str, np.ndarray]:
    return {"hidden": correct(model, q.hidden, device), "explicit": correct(model, q.explicit, device)}


def score_fourop(model: torch.nn.Module, f: MatchedFourOp, device: torch.device) -> dict[str, np.ndarray]:
    return {
        "hidden": correct(model, f.hidden_a, device) & correct(model, f.hidden_b, device),
        "explicit": correct(model, f.explicit_a, device) & correct(model, f.explicit_b, device),
    }


def summarize_quartets(c: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    return {mode: Q.quartet_metrics(v) for mode, v in c.items()}


def summarize_fourop(c: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    return {mode: {"paired_acc": float(v.mean()), "n_pairs": len(v)} for mode, v in c.items()}


def score_blocks(model: torch.nn.Module, b: BL.Blocks, device: torch.device) -> dict[str, np.ndarray]:
    return {"hidden": correct(model, b.hidden, device), "explicit": correct(model, b.explicit, device)}


def summarize_blocks(c: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    return {mode: BL.block_metrics(v) for mode, v in c.items()}
