"""Experiment 2: short programs where a made-up command must be learned from demonstration programs.

This follows the project proposal.
A prompt is BOS, then D demonstration programs with their answers, then a query program:

    a = 5 ; c = 2 ; b = 9 ;              V initial assignments, in random order
    ADD a 3 ; dax b 4 ; c = 7 ; ...      S body statements
    ? b > 13 |                           question: the final value of one variable

Body statements are re-assignments, real operations (KEEP / SET / ADD / DIFF, applied to a variable and a number),
or the made-up command, whose meaning is one of those four operations and is drawn fresh for every prompt.
Every program in a prompt uses the same made-up command with the same meaning.

No leakage: programs are generated without knowing the meaning.
The generator runs every program under all four meanings at once ("trajectories") and only picks numbers that keep
every trajectory in 0..30.
The question always asks about a variable whose final value differs under all four meanings,
so every demonstration identifies the meaning, and a paired prompt with another meaning always has a different answer.
In "direct" prompts the made-up command is written as its real operation name: the control condition.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from icl.data import Batch

MAX_VALUE = 30
NUM_NUMBERS = MAX_VALUE + 1

PAD = NUM_NUMBERS
BOS = PAD + 1
ASSIGN = BOS + 1
SEMI = ASSIGN + 1
QUESTION = SEMI + 1
ARROW = QUESTION + 1
END = ARROW + 1

MEANINGS = ("keep", "set", "add", "diff")
NUM_MEANINGS = len(MEANINGS)
OP_TOKEN_BASE = END + 1

NUM_VARS = 8
VAR_BASE = OP_TOKEN_BASE + NUM_MEANINGS

NUM_NONCE = 16
NONCE_BASE = VAR_BASE + NUM_VARS

VOCAB_SIZE = NONCE_BASE + NUM_NONCE

STMT_LEN = 4
QUESTION_LEN = 5

KIND_ASSIGN, KIND_OP, KIND_CMD = 0, 1, 2
_CANDIDATES = np.arange(NUM_NUMBERS)


def apply_meanings(value: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Result of every meaning, stacked on a new leading axis of size NUM_MEANINGS."""
    return np.stack([value + 0 * n, n + 0 * value, value + n, np.abs(value - n)])


@dataclass(frozen=True)
class ProgramConfig:
    min_vars: int = 1
    max_vars: int = 6
    min_stmts: int = 1
    max_stmts: int = 8
    min_demos: int = 1
    max_demos: int = 4
    direct_prob: float = 0.25
    cmd_prob: float = 0.4
    op_prob: float = 0.4

    def __post_init__(self) -> None:
        if not 1 <= self.min_vars <= self.max_vars <= NUM_VARS:
            raise ValueError(f"need 1 <= min_vars <= max_vars <= {NUM_VARS}")
        if not 1 <= self.min_stmts <= self.max_stmts:
            raise ValueError("need 1 <= min_stmts <= max_stmts")
        if not 0 <= self.min_demos <= self.max_demos:
            raise ValueError("need 0 <= min_demos <= max_demos")
        if self.cmd_prob + self.op_prob > 1:
            raise ValueError("cmd_prob + op_prob must be <= 1")

    @property
    def max_program_len(self) -> int:
        return STMT_LEN * (self.max_vars + self.max_stmts) + QUESTION_LEN

    @property
    def seq_len(self) -> int:
        return 1 + (self.max_demos + 1) * self.max_program_len


@dataclass(frozen=True)
class Programs:
    """R independently generated programs, before choosing a meaning. T = max_vars + max_stmts statement slots."""

    var_tok: np.ndarray  # (R, max_vars) token of each variable index
    kind: np.ndarray  # (R, T) statement kind
    var: np.ndarray  # (R, T) variable index
    num: np.ndarray  # (R, T) number operand
    op: np.ndarray  # (R, T) real operation, for KIND_OP statements
    active: np.ndarray  # (R, T) bool, statement is part of the program
    qvar: np.ndarray  # (R,) variable asked about
    answers: np.ndarray  # (R, NUM_MEANINGS) final value of qvar under each meaning


def _pick(rng: np.random.Generator, valid: np.ndarray) -> np.ndarray:
    """Uniformly pick one True column per row."""
    keys = np.where(valid, rng.random(valid.shape), -1.0)
    return keys.argmax(1)


def _generate_once(rng: np.random.Generator, cfg: ProgramConfig, V: np.ndarray, S: np.ndarray):
    R, Vm, Sm, M = len(V), cfg.max_vars, cfg.max_stmts, NUM_MEANINGS
    T = Vm + Sm
    rows = np.arange(R)
    kind = np.zeros((R, T), np.int64)
    var = np.zeros((R, T), np.int64)
    num = np.zeros((R, T), np.int64)
    op = np.zeros((R, T), np.int64)
    active = np.zeros((R, T), bool)
    vals = np.zeros((R, Vm, M), np.int64)

    # Initial assignments of the V active variables (indices 0..V-1), in random order.
    order = np.argsort(np.where(np.arange(Vm)[None, :] < V[:, None], rng.random((R, Vm)), 2.0), axis=1)
    for i in range(Vm):
        act = i < V
        v = order[:, i]
        n = rng.integers(1, MAX_VALUE + 1, R)
        kind[:, i], var[:, i], num[:, i], active[:, i] = KIND_ASSIGN, v, n, act
        vals[rows[act], v[act]] = n[act, None]

    # Body statements; one random position is forced to use the made-up command.
    forced = (rng.random(R) * S).astype(np.int64)
    traj = np.arange(M)
    for j in range(Sm):
        t = Vm + j
        act = j < S
        u = rng.random(R)
        k = np.where(u < cfg.cmd_prob, KIND_CMD, np.where(u < cfg.cmd_prob + cfg.op_prob, KIND_OP, KIND_ASSIGN))
        k = np.where(j == forced, KIND_CMD, k)
        v = (rng.random(R) * V).astype(np.int64)
        o = rng.integers(0, M, R)
        cur = vals[rows, v]  # (R, M) current value under each trajectory

        outs = apply_meanings(cur[:, :, None], _CANDIDATES[None, None, :])  # (meaning, R, traj, n)
        in_range = outs <= MAX_VALUE
        op_valid = in_range[o, rows].all(1)  # real op o must stay in range on every trajectory
        cmd_valid = in_range[traj, :, traj].all(0)  # trajectory j applies meaning j
        valid = np.where(
            (k == KIND_CMD)[:, None], cmd_valid, np.where((k == KIND_OP)[:, None], op_valid, _CANDIDATES >= 1)
        )
        nonzero = valid & (_CANDIDATES >= 1)
        valid = np.where(nonzero.any(1, keepdims=True), nonzero, valid)
        n = _pick(rng, valid)

        results = apply_meanings(cur, n[:, None])  # (meaning, R, traj)
        new = np.where(
            (k == KIND_CMD)[:, None],
            results[traj, :, traj].T,
            np.where((k == KIND_OP)[:, None], results[o, rows], n[:, None]),
        )
        vals[rows[act], v[act]] = new[act]
        kind[:, t], var[:, t], num[:, t], op[:, t], active[:, t] = k, v, n, o, act

    distinct = np.arange(Vm)[None, :] < V[:, None]
    for a in range(M):
        for b in range(a + 1, M):
            distinct &= vals[:, :, a] != vals[:, :, b]
    ok = distinct.any(1)
    qvar = _pick(rng, distinct)
    var_tok = np.argsort(rng.random((R, NUM_VARS)), axis=1)[:, :Vm] + VAR_BASE
    progs = Programs(var_tok, kind, var, num, op, active, qvar, vals[rows, qvar])
    return progs, ok


def generate_programs(rng: np.random.Generator, cfg: ProgramConfig, V: np.ndarray, S: np.ndarray) -> Programs:
    """Generate one program per row; rows with no usable question variable are regenerated."""
    progs, ok = _generate_once(rng, cfg, V, S)
    fields = {f: getattr(progs, f).copy() for f in Programs.__dataclass_fields__}
    for _ in range(50):
        bad = np.nonzero(~ok)[0]
        if len(bad) == 0:
            return Programs(**fields)
        redo, redo_ok = _generate_once(rng, cfg, V[bad], S[bad])
        for f in fields:
            fields[f][bad] = getattr(redo, f)
        ok[bad] = redo_ok
    raise RuntimeError("could not generate programs with a meaning-dependent question")


@dataclass(frozen=True)
class ProgramPrompts:
    programs: Programs  # B * (max_demos + 1) rows, prompt-major
    n_demos: np.ndarray  # (B,)
    nonce: np.ndarray  # (B,) made-up command token
    direct: np.ndarray  # (B,) bool
    meaning: np.ndarray  # (B,)


def sample_prompts(
    rng: np.random.Generator,
    cfg: ProgramConfig,
    batch_size: int,
    *,
    n_vars: int | None = None,
    n_stmts: int | None = None,
    n_demos: int | None = None,
    direct: bool | None = None,
) -> ProgramPrompts:
    B, P = batch_size, cfg.max_demos + 1

    def per_prompt(fixed, lo, hi, name):
        if fixed is None:
            return rng.integers(lo, hi + 1, B)
        if not lo <= fixed <= hi and name != "n_demos":
            raise ValueError(f"{name} must be in [{lo}, {hi}]")
        return np.full(B, fixed)

    V = per_prompt(n_vars, cfg.min_vars, cfg.max_vars, "n_vars")
    S = per_prompt(n_stmts, cfg.min_stmts, cfg.max_stmts, "n_stmts")
    D = per_prompt(n_demos, cfg.min_demos, cfg.max_demos, "n_demos")
    if not (cfg.max_demos >= D).all():
        raise ValueError(f"n_demos must be <= {cfg.max_demos}")
    programs = generate_programs(rng, cfg, np.repeat(V, P), np.repeat(S, P))
    return ProgramPrompts(
        programs=programs,
        n_demos=D,
        nonce=rng.integers(NONCE_BASE, NONCE_BASE + NUM_NONCE, B),
        direct=rng.random(B) < cfg.direct_prob if direct is None else np.full(B, direct),
        meaning=rng.integers(0, NUM_MEANINGS, B),
    )


def with_other_meaning(rng: np.random.Generator, prompts: ProgramPrompts) -> ProgramPrompts:
    """The same programs with a different meaning for the made-up command (for paired evaluation)."""
    other = (prompts.meaning + rng.integers(1, NUM_MEANINGS, len(prompts.meaning))) % NUM_MEANINGS
    return ProgramPrompts(prompts.programs, prompts.n_demos, prompts.nonce, prompts.direct, other)


def render(prompts: ProgramPrompts, cfg: ProgramConfig) -> Batch:
    p = prompts.programs
    B, P = len(prompts.meaning), cfg.max_demos + 1
    R, T = p.kind.shape
    rows = np.arange(R)
    meaning = np.repeat(prompts.meaning, P)
    cmd_tok = np.where(np.repeat(prompts.direct, P), OP_TOKEN_BASE + meaning, np.repeat(prompts.nonce, P))

    var_tok = np.take_along_axis(p.var_tok, p.var, 1)
    head = np.where(p.kind == KIND_ASSIGN, var_tok, np.where(p.kind == KIND_OP, OP_TOKEN_BASE + p.op, cmd_tok[:, None]))
    second = np.where(p.kind == KIND_ASSIGN, ASSIGN, var_tok)
    stmts = np.stack([head, second, p.num, np.full_like(head, SEMI)], axis=-1).reshape(R, T * STMT_LEN)
    answer = p.answers[rows, meaning]
    question = np.stack(
        [np.full(R, QUESTION), p.var_tok[rows, p.qvar], np.full(R, ARROW), answer, np.full(R, END)], axis=-1
    )
    tokens = np.concatenate([stmts, question], axis=1)  # (R, Lp)
    keep = np.concatenate([np.repeat(p.active, STMT_LEN, axis=1), np.ones((R, QUESTION_LEN), bool)], axis=1)
    is_arrow = np.zeros_like(keep)
    is_arrow[:, T * STMT_LEN + 2] = True

    # Programs after the query are not part of the prompt.
    prog_idx = np.tile(np.arange(P), B)
    in_prompt = prog_idx <= np.repeat(prompts.n_demos, P)
    keep &= in_prompt[:, None]
    is_query = (prog_idx == np.repeat(prompts.n_demos, P))[:, None] & is_arrow

    def per_prompt(a):
        return a.reshape(B, -1)

    tokens = np.concatenate([np.full((B, 1), BOS), per_prompt(tokens)], axis=1)
    keep = np.concatenate([np.ones((B, 1), bool), per_prompt(keep)], axis=1)
    is_arrow = np.concatenate([np.zeros((B, 1), bool), per_prompt(is_arrow)], axis=1) & keep
    is_query = np.concatenate([np.zeros((B, 1), bool), per_prompt(is_query)], axis=1)

    # Move kept tokens to the front of each row, preserving order, and pad the rest.
    order = np.argsort(~keep, axis=1, kind="stable")
    tokens = np.where(np.take_along_axis(keep, order, 1), np.take_along_axis(tokens, order, 1), PAD)
    loss_mask = np.take_along_axis(is_arrow, order, 1)
    query_pos = np.take_along_axis(is_query, order, 1).argmax(1)
    return Batch(
        tokens=tokens[:, : cfg.seq_len].astype(np.int64),
        loss_mask=loss_mask[:, : cfg.seq_len],
        query_pos=query_pos,
        answer=answer.reshape(B, P)[np.arange(B), prompts.n_demos],
    )


def used_length(batch: Batch) -> int:
    return int((batch.tokens != PAD).sum(1).max())
