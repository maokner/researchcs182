"""Synthetic in-context rule-learning task.

Each prompt is a sequence of items of the form ``x CMD y > z ;``.
``CMD`` is a made-up command token whose meaning is drawn fresh for every prompt,
so the only way to know what it does is to read the earlier items (demonstrations) that use it.
The last item is the query; the model must predict its ``z``.

Design rules (see README for the reasoning):

* All numbers are single tokens in ``0..MAX_VALUE``.
* Every input pair ``(x, y)`` is drawn from one shared region where every meaning stays in range
  and every meaning gives a different answer.
  So the inputs carry no information about the meaning, and a single demonstration fully identifies it.
* In "direct" prompts the made-up command is replaced by the real operation name.
  That is the control: it tests program execution without any rule inference.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

MAX_VALUE = 30
NUM_NUMBERS = MAX_VALUE + 1

PAD = NUM_NUMBERS
BOS = PAD + 1
ARROW = BOS + 1
SEP = ARROW + 1

MEANINGS = ("keep", "set", "add", "diff")
NUM_MEANINGS = len(MEANINGS)
OP_TOKEN_BASE = SEP + 1

NUM_NONCE = 16
NONCE_BASE = OP_TOKEN_BASE + NUM_MEANINGS

VOCAB_SIZE = NONCE_BASE + NUM_NONCE

ITEM_LEN = 6
# Offset of the ARROW token inside an item; the model predicts z at this position.
ARROW_OFFSET = 3


def apply_meanings(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the result of every meaning, stacked on a new leading axis of size NUM_MEANINGS."""
    return np.stack([x, y, x + y, np.abs(x - y)])


def _build_pair_table() -> tuple[np.ndarray, np.ndarray]:
    xs, ys = np.meshgrid(np.arange(NUM_NUMBERS), np.arange(NUM_NUMBERS), indexing="ij")
    xs, ys = xs.ravel(), ys.ravel()
    outs = apply_meanings(xs, ys)
    ok = (outs >= 0).all(0) & (outs <= MAX_VALUE).all(0)
    for i in range(NUM_MEANINGS):
        for j in range(i + 1, NUM_MEANINGS):
            ok &= outs[i] != outs[j]
    return xs[ok].astype(np.int64), ys[ok].astype(np.int64)


PAIR_X, PAIR_Y = _build_pair_table()
NUM_PAIRS = len(PAIR_X)


@dataclass(frozen=True)
class TaskConfig:
    """Ranges for the number of distinct made-up commands and demonstrations per command in a prompt."""

    min_cmds: int = 1
    max_cmds: int = 8
    min_demos: int = 1
    max_demos: int = 4
    direct_prob: float = 0.25

    def __post_init__(self) -> None:
        if not 1 <= self.min_cmds <= self.max_cmds <= NUM_NONCE:
            raise ValueError(f"need 1 <= min_cmds <= max_cmds <= {NUM_NONCE}")
        if not 0 <= self.min_demos <= self.max_demos:
            raise ValueError("need 0 <= min_demos <= max_demos")
        if not 0.0 <= self.direct_prob <= 1.0:
            raise ValueError("direct_prob must be in [0, 1]")

    @property
    def max_items(self) -> int:
        return self.max_cmds * self.max_demos + 1

    @property
    def seq_len(self) -> int:
        return 1 + self.max_items * ITEM_LEN


@dataclass(frozen=True)
class PromptSpec:
    """Everything that defines a batch of prompts, before rendering to tokens.

    Shapes: B = batch, I = item slots, C = command slots.
    """

    item_cmd: np.ndarray  # (B, I) command slot of each item, -1 for padding
    x: np.ndarray  # (B, I)
    y: np.ndarray  # (B, I)
    meanings: np.ndarray  # (B, C) meaning index of each command slot
    nonce: np.ndarray  # (B, C) made-up token of each command slot
    direct: np.ndarray  # (B,) bool, True = commands are written as their real operation names
    query_item: np.ndarray  # (B,) index of the query item


@dataclass(frozen=True)
class Batch:
    tokens: np.ndarray  # (B, L) int64
    loss_mask: np.ndarray  # (B, L) bool, True where the next token is an answer z
    query_pos: np.ndarray  # (B,) position whose next-token prediction is the query answer
    answer: np.ndarray  # (B,) query answer token


def sample_spec(
    rng: np.random.Generator,
    cfg: TaskConfig,
    batch_size: int,
    *,
    n_cmds: int | None = None,
    n_demos: int | None = None,
    direct: bool | None = None,
) -> PromptSpec:
    """Sample prompts. Fixing ``n_cmds`` / ``n_demos`` / ``direct`` gives the evaluation conditions."""
    B, C, D, I = batch_size, cfg.max_cmds, cfg.max_demos, cfg.max_items
    rows = np.arange(B)

    if n_cmds is None:
        k = rng.integers(cfg.min_cmds, cfg.max_cmds + 1, B)
    else:
        if not 1 <= n_cmds <= C:
            raise ValueError(f"n_cmds must be in [1, {C}]")
        k = np.full(B, n_cmds)
    if n_demos is None:
        d = rng.integers(cfg.min_demos, cfg.max_demos + 1, (B, C))
    else:
        if not 0 <= n_demos <= D:
            raise ValueError(f"n_demos must be in [0, {D}]")
        d = np.full((B, C), n_demos)
    d = np.where(np.arange(C)[None, :] < k[:, None], d, 0)

    # Lay out D demo slots per command, keep the used ones, and shuffle them into a random order.
    slot_cmd = np.repeat(np.arange(C), D)
    slot_used = (np.arange(C * D) % D)[None, :] < d[:, slot_cmd]
    keys = np.where(slot_used, rng.random((B, C * D)), 2.0)
    order = np.argsort(keys, axis=1)
    demo_cmd = np.where(np.take_along_axis(slot_used, order, 1), slot_cmd[order], -1)
    n_demo_items = slot_used.sum(1)

    item_cmd = np.full((B, I), -1, dtype=np.int64)
    item_cmd[:, : C * D] = demo_cmd
    query_cmd = (rng.random(B) * k).astype(np.int64)
    item_cmd[rows, n_demo_items] = query_cmd

    pair = rng.integers(0, NUM_PAIRS, (B, I))
    nonce = np.argsort(rng.random((B, NUM_NONCE)), axis=1)[:, :C] + NONCE_BASE
    direct_arr = rng.random(B) < cfg.direct_prob if direct is None else np.full(B, direct)

    return PromptSpec(
        item_cmd=item_cmd,
        x=PAIR_X[pair],
        y=PAIR_Y[pair],
        meanings=rng.integers(0, NUM_MEANINGS, (B, C)),
        nonce=nonce.astype(np.int64),
        direct=direct_arr,
        query_item=n_demo_items.astype(np.int64),
    )


def paired_spec(rng: np.random.Generator, spec: PromptSpec) -> PromptSpec:
    """Same prompts, but the queried command gets a different meaning.

    Only the answers of that command's items (and its token, in direct prompts) change.
    Because input pairs are disambiguating, the two query answers always differ.
    """
    rows = np.arange(len(spec.query_item))
    query_cmd = spec.item_cmd[rows, spec.query_item]
    current = spec.meanings[rows, query_cmd]
    other = (current + rng.integers(1, NUM_MEANINGS, len(rows))) % NUM_MEANINGS
    meanings = spec.meanings.copy()
    meanings[rows, query_cmd] = other
    return replace(spec, meanings=meanings)


def render(spec: PromptSpec) -> Batch:
    B, I = spec.item_cmd.shape
    rows = np.arange(B)
    valid = spec.item_cmd >= 0
    cmd = np.maximum(spec.item_cmd, 0)

    meaning = np.take_along_axis(spec.meanings, cmd, 1)
    z = np.take_along_axis(apply_meanings(spec.x, spec.y), meaning[None], 0)[0]
    cmd_tok = np.where(spec.direct[:, None], OP_TOKEN_BASE + meaning, np.take_along_axis(spec.nonce, cmd, 1))

    items = np.stack(
        [spec.x, cmd_tok, spec.y, np.full_like(z, ARROW), z, np.full_like(z, SEP)],
        axis=-1,
    )
    items[~valid] = PAD
    tokens = np.concatenate([np.full((B, 1), BOS), items.reshape(B, I * ITEM_LEN)], axis=1)

    loss_mask = np.zeros(tokens.shape, dtype=bool)
    loss_mask[:, 1 + ARROW_OFFSET :: ITEM_LEN] = valid

    return Batch(
        tokens=tokens.astype(np.int64),
        loss_mask=loss_mask,
        query_pos=1 + spec.query_item * ITEM_LEN + ARROW_OFFSET,
        answer=z[rows, spec.query_item],
    )


def used_length(spec: PromptSpec) -> int:
    """Number of token positions actually used by the longest prompt in the batch."""
    return int(1 + (spec.query_item.max() + 1) * ITEM_LEN)


def train_rng(seed: int, step: int) -> np.random.Generator:
    return np.random.default_rng([0, seed, step])


def val_rng(chunk: int) -> np.random.Generator:
    """Validation data is the same for every run, regardless of the training seed."""
    return np.random.default_rng([1, chunk])


def eval_rng(n_cmds: int, n_demos: int, direct: bool) -> np.random.Generator:
    """Evaluation prompts are the same for every run, so runs can be compared prompt by prompt."""
    return np.random.default_rng([2, n_cmds, n_demos, int(direct)])
