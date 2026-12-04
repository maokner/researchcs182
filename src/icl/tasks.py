"""The two experiments behind one interface used by training and evaluation.

A condition is a dict of axis values plus ``direct`` (True = control prompts with the real operation name).
"""

from __future__ import annotations

import numpy as np

from icl import data, programs
from icl.data import Batch

EVAL_CMDS = (1, 2, 4, 8)


def condition_key(task, cond: dict) -> str:
    mode = "direct" if cond["direct"] else "nonce"
    return "/".join([mode] + [f"{axis}{cond[axis]}" for axis in task.axes])


def eval_rng(task, cond: dict) -> np.random.Generator:
    """Evaluation prompts depend only on the task and condition, so every run sees the same ones."""
    return np.random.default_rng([2, task.task_id, int(cond["direct"]), *(cond[a] for a in task.axes)])


def _trim(batch: Batch, length: int) -> Batch:
    return Batch(batch.tokens[:, :length], batch.loss_mask[:, :length], batch.query_pos, batch.answer)


class RulesTask:
    """Experiment 1: ``x CMD y > z`` items with K made-up commands and D examples each."""

    name, task_id, axes = "rules", 1, ("K", "D")
    vocab_size, arrow_token = data.VOCAB_SIZE, data.ARROW

    def __init__(self, cfg: data.TaskConfig) -> None:
        self.cfg = cfg
        self.seq_len = cfg.seq_len

    def train_batch(self, rng: np.random.Generator, batch_size: int) -> Batch:
        return data.render(data.sample_spec(rng, self.cfg, batch_size))

    def paired(self, rng: np.random.Generator, n: int, cond: dict) -> tuple[Batch, Batch]:
        spec_a = data.sample_spec(rng, self.cfg, n, n_cmds=cond["K"], n_demos=cond["D"], direct=cond["direct"])
        spec_b = data.paired_spec(rng, spec_a)
        length = data.used_length(spec_a)
        return _trim(data.render(spec_a), length), _trim(data.render(spec_b), length)

    def eval_conditions(self) -> list[dict]:
        return [
            {"direct": direct, "K": k, "D": d}
            for direct in (False, True)
            for k in EVAL_CMDS
            if k <= self.cfg.max_cmds
            for d in range(self.cfg.max_demos + 1)
        ]

    def quick_conditions(self) -> dict[str, dict]:
        k, d = self.cfg.max_cmds, self.cfg.max_demos
        return {
            "K1_D1": {"direct": False, "K": 1, "D": 1},
            f"K{k}_D1": {"direct": False, "K": k, "D": 1},
            f"K{k}_D{d}": {"direct": False, "K": k, "D": d},
            f"direct_K{k}_D1": {"direct": True, "K": k, "D": 1},
        }


class ProgramsTask:
    """Experiment 2: demonstration programs that use a made-up command, then a query program."""

    name, task_id, axes = "programs", 2, ("V", "S", "D")
    vocab_size, arrow_token = programs.VOCAB_SIZE, programs.ARROW

    def __init__(self, cfg: programs.ProgramConfig) -> None:
        self.cfg = cfg
        self.seq_len = cfg.seq_len
        # Sweeps vary one axis at a time around the hardest trained program size with one demonstration.
        self.reference = {"V": cfg.max_vars, "S": cfg.max_stmts, "D": 1}

    def train_batch(self, rng: np.random.Generator, batch_size: int) -> Batch:
        return programs.render(programs.sample_prompts(rng, self.cfg, batch_size), self.cfg)

    def paired(self, rng: np.random.Generator, n: int, cond: dict) -> tuple[Batch, Batch]:
        prompts = programs.sample_prompts(
            rng, self.cfg, n, n_vars=cond["V"], n_stmts=cond["S"], n_demos=cond["D"], direct=cond["direct"]
        )
        a = programs.render(prompts, self.cfg)
        b = programs.render(programs.with_other_meaning(rng, prompts), self.cfg)
        length = max(programs.used_length(a), programs.used_length(b))
        return _trim(a, length), _trim(b, length)

    def eval_conditions(self) -> list[dict]:
        sweeps = {
            "D": range(self.cfg.max_demos + 1),
            "V": range(1, self.cfg.max_vars + 1),
            "S": range(1, self.cfg.max_stmts + 1),
        }
        conds, seen = [], set()
        for direct in (False, True):
            for axis, values in sweeps.items():
                for value in values:
                    cond = {"direct": direct, **self.reference, axis: value}
                    key = condition_key(self, cond)
                    if key not in seen:
                        seen.add(key)
                        conds.append(cond)
        return conds

    def quick_conditions(self) -> dict[str, dict]:
        v, s, d = self.cfg.max_vars, self.cfg.max_stmts, self.cfg.max_demos
        return {
            "V1_S1_D1": {"direct": False, "V": 1, "S": 1, "D": 1},
            f"V{v}_S{s}_D1": {"direct": False, "V": v, "S": s, "D": 1},
            f"V{v}_S{s}_D{d}": {"direct": False, "V": v, "S": s, "D": d},
            f"direct_V{v}_S{s}_D1": {"direct": True, "V": v, "S": s, "D": 1},
        }
