"""Answer-matched four-way blocks: the quartet design extended to all four operations.

The KEEP/SET quartets (``quartets.py``) remove the answer cue but leave no headroom: trained models solve them.
Blocks keep the same counterbalancing over all four meanings, where the hidden-vs-explicit gap is several points.

A block picks a shown answer A and four demonstration bodies, one per meaning k, such that applying k to body k
gives A:

    KEEP body  a = A ... dax a v      (KEEP gives A)
    SET  body  a = u ... dax a A      (SET gives A)
    ADD  body  a = u ... dax a A-u    (ADD gives A)
    DIFF body  a = u ... dax a u+A    (DIFF gives A; or u-A)

Every body is crossed with every meaning, so a block has 16 prompts that share names, distractors, the made-up command
token and the query program.
Its four "diagonal" members (body k with meaning k) all show the same answer A with four different meanings, and the
query needs four different answers, so a reader that uses only the shown answer gets at most one of them right.
Every body appears with all four meanings, so a reader that ignores the shown answer gets exactly one of each body's
four members right.

More generally, a ``pattern`` lists the statements applied to the asked variable after its assignment, in order:
"cmd" for the made-up command or a real operation name.
For example ``("cmd", "add")`` gives ``a = u ; dax a v ; ADD a w`` (with distractor statements in between), and
body k is built so that the whole sequence ends at A when the command means k.
In experiment 2, one-demonstration errors that disappear when the command is written explicitly are concentrated in
demonstrations where a real operation follows the made-up command on the asked variable, so such patterns are where
inferring the meaning is hard.

Each body satisfies the experiment 2 rules: every meaning stays in 0..30 and the four meanings give four different
values, so every demonstration identifies its meaning.

Member m = 4 * body + meaning; prompt arrays are block-major (prompt i = block i // 16, member i % 16).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from icl import programs as P
from icl import quartets as Q
from icl.data import Batch

M = P.NUM_MEANINGS
N_MEMBERS = M * M
MEMBER_BODY = np.repeat(np.arange(M), M)
MEMBER_MEANING = np.tile(np.arange(M), M)
DIAGONAL = np.arange(M) * (M + 1)  # members (k, k): same shown answer, four meanings
EVAL_SEED = (6, 2026)


CMD = "cmd"
Pattern = tuple[str, ...]

# Evaluation patterns. "X" alone is solved by trained models; the others hide the command's effect behind (or after)
# a real operation and are where one-example inference is hard.
PATTERNS: dict[str, Pattern] = {
    "X": (CMD,),
    "X_add": (CMD, "add"),
    "X_diff": (CMD, "diff"),
    "add_X": ("add", CMD),
}
HARD_PATTERNS = ("X_add", "X_diff", "add_X")


def _check_pattern(pattern: Pattern) -> None:
    if not pattern or CMD not in pattern or any(p != CMD and p not in P.MEANINGS for p in pattern):
        raise ValueError(f"pattern needs 'cmd' and real operation names from {P.MEANINGS}, got {pattern}")


def pattern_finals(bodies: np.ndarray, pattern: Pattern) -> tuple[np.ndarray, np.ndarray]:
    """Final value under each meaning (meaning, n) and whether every step stays in range under every meaning."""
    val = np.repeat(bodies[None, :, 0], M, axis=0)
    ok = np.ones(bodies.shape[0], bool)
    for i, step in enumerate(pattern, start=1):
        op = [k if step == CMD else P.MEANINGS.index(step) for k in range(M)]
        val = np.stack([P.apply_meanings(val[k], bodies[:, i])[op[k]] for k in range(M)])
        ok &= (val <= P.MAX_VALUE).all(0)
    return val, ok


def _valid_bodies(pattern: Pattern, n_samples: int = 400_000) -> np.ndarray:
    """Distinct valid bodies (start, one operand per step), sampled: in range under every meaning at every step, with
    four different final values (so the demonstration identifies the meaning)."""
    rng = np.random.default_rng([8, *(P.MEANINGS.index(p) + 1 if p != CMD else 0 for p in pattern)])
    cand = rng.integers(1, P.NUM_NUMBERS, (n_samples, len(pattern) + 1))
    finals, ok = pattern_finals(cand, pattern)
    for a in range(M):
        for b in range(a + 1, M):
            ok &= finals[a] != finals[b]
    return np.unique(cand[ok], axis=0)


_TABLES: dict[Pattern, dict[int, list[np.ndarray]]] = {}


def body_table(pattern: Pattern) -> dict[int, list[np.ndarray]]:
    """For each answer A with at least two valid bodies for every meaning: the candidate bodies per meaning."""
    _check_pattern(pattern)
    if pattern not in _TABLES:
        bodies = _valid_bodies(pattern)
        finals, _ = pattern_finals(bodies, pattern)
        table = {}
        for a in range(P.NUM_NUMBERS):
            cands = [bodies[finals[k] == a] for k in range(M)]
            if all(len(c) >= 2 for c in cands):
                table[a] = cands
        _TABLES[pattern] = table
    return _TABLES[pattern]


@dataclass(frozen=True)
class Blocks:
    hidden: Batch  # (16N, L)
    explicit: Batch  # (16N, L)
    answer: np.ndarray  # (N,) the diagonal's shown answer
    bodies: np.ndarray  # (N, 4, 1 + len(pattern)) (start, operands...) of the body built for each meaning
    shown: np.ndarray  # (16N,)
    meaning: np.ndarray  # (16N,)
    query_answers: np.ndarray  # (N, 4) query answer under each meaning

    @property
    def n(self) -> int:
        return len(self.answer)


def sample_bodies(rng: np.random.Generator, n: int, pattern: Pattern) -> tuple[np.ndarray, np.ndarray]:
    table = body_table(pattern)
    answers = np.array(sorted(table))
    answer = answers[rng.integers(0, len(answers), n)]
    bodies = np.zeros((n, M, 1 + len(pattern)), np.int64)
    for i, a in enumerate(answer):
        for k, cands in enumerate(table[a]):
            bodies[i, k] = cands[rng.integers(0, len(cands))]
    return answer, bodies


def make_scaffold(rng: np.random.Generator, cfg: P.ProgramConfig, n: int, pattern: Pattern):
    """Distractor programs with the asked variable's assignment and the pattern's statements inserted.

    Returns (scaffold Programs, init slot (n,), pattern statement slots (n, len(pattern)) in program order).
    """
    Vm, Sm = cfg.max_vars, cfg.max_stmts
    chain = len(pattern)
    if not 1 <= chain <= Sm:
        raise ValueError(f"pattern length must be in [1, {Sm}]")
    dis = P.generate_programs(rng, cfg, np.full(n, Vm - 1), np.full(n, Sm - chain))
    qvar = Vm - 1
    init_slot = rng.integers(0, Vm, n)
    cmd_pos = np.sort(np.argsort(rng.random((n, Sm)), axis=1)[:, :chain], axis=1)  # distinct body positions
    fields = {f: getattr(dis, f) for f in ("kind", "var", "num", "op", "active")}
    step_kind = [P.KIND_CMD if p == CMD else P.KIND_OP for p in pattern]
    step_op = [0 if p == CMD else P.MEANINGS.index(p) for p in pattern]
    new_vals = {
        "kind": (P.KIND_ASSIGN, step_kind),
        "var": (qvar, [qvar] * chain),
        "num": (0, [0] * chain),
        "op": (0, step_op),
        "active": (True, [True] * chain),
    }
    for f, (init_v, step_v) in new_vals.items():
        a = Q._insert(fields[f], 0, Vm - 1, init_slot, np.full(n, init_v, dtype=fields[f].dtype))
        for i in range(chain):
            a = Q._insert(a, Vm, Sm - chain + i, cmd_pos[:, i], np.full(n, step_v[i], dtype=a.dtype))
        fields[f] = a
    scaffold = P.Programs(dis.var_tok, **fields, qvar=np.full(n, qvar), answers=np.zeros((n, M), np.int64))
    return scaffold, init_slot, Vm + cmd_pos


def make_blocks(rng: np.random.Generator, cfg: P.ProgramConfig, n: int, pattern: Pattern = (CMD,)) -> Blocks:
    pattern = tuple(pattern)
    chain = len(pattern)
    scaffold, init_slot, cmd_t = make_scaffold(rng, cfg, n, pattern)
    answer, bodies = sample_bodies(rng, n, pattern)
    query = P.generate_programs(rng, cfg, np.full(n, cfg.max_vars), np.full(n, cfg.max_stmts))
    nonce = rng.integers(P.NONCE_BASE, P.NONCE_BASE + P.NUM_NONCE, n)

    block_idx = np.repeat(np.arange(n), N_MEMBERS)
    body = MEMBER_BODY[np.tile(np.arange(N_MEMBERS), n)]
    meaning = MEMBER_MEANING[np.tile(np.arange(N_MEMBERS), n)]
    member_bodies = bodies[block_idx, body]  # (16n, 1 + chain)
    rows = np.arange(len(block_idx))
    demo = Q._take_rows(scaffold, block_idx)
    num = demo.num.copy()
    num[rows, init_slot[block_idx]] = member_bodies[:, 0]
    for i in range(chain):
        num[rows, cmd_t[block_idx, i]] = member_bodies[:, 1 + i]
    finals, _ = pattern_finals(member_bodies, pattern)
    demo = P.Programs(demo.var_tok, demo.kind, demo.var, num, demo.op, demo.active, demo.qvar, finals.T)
    programs = Q._stack_prompts(demo, Q._take_rows(query, block_idx), cfg)

    def render(direct: bool) -> Batch:
        prompts = P.ProgramPrompts(
            programs=programs,
            n_demos=np.ones(len(block_idx), np.int64),
            nonce=nonce[block_idx],
            direct=np.full(len(block_idx), direct),
            meaning=meaning,
        )
        return Q._trim(P.render(prompts, cfg))

    return Blocks(
        hidden=render(False),
        explicit=render(True),
        answer=answer,
        bodies=bodies,
        shown=finals[meaning, rows],
        meaning=meaning,
        query_answers=query.answers,
    )


def eval_blocks(cfg: P.ProgramConfig, n: int, pattern: Pattern = (CMD,)) -> Blocks:
    """The fixed evaluation set used for every model."""
    code = [P.MEANINGS.index(p) + 1 if p != CMD else 0 for p in pattern]
    return make_blocks(np.random.default_rng([*EVAL_SEED, n, *code]), cfg, n, pattern)


def block_metrics(correct: np.ndarray) -> dict[str, float]:
    """Metrics from per-prompt correctness of shape (16N,), block-major."""
    c = np.asarray(correct, bool).reshape(-1, M, M)  # (block, body, meaning)
    diag = c[:, np.arange(M), np.arange(M)]
    return {
        "same_answer_group_acc": float(diag.all(1).mean()),  # primary
        "block_acc": float(c.all((1, 2)).mean()),
        "same_body_group_acc": float(c.all(2).mean()),  # each body under all four meanings
        "diagonal_item_acc": float(diag.mean()),
        "item_acc": float(c.mean()),
        **{f"{P.MEANINGS[k]}_acc": float(c[:, :, k].mean()) for k in range(M)},
        "n_blocks": int(len(c)),
    }


def check_blocks(b: Blocks, cfg: P.ProgramConfig) -> dict[str, int]:
    """Verify every block with the independent interpreter. Raises AssertionError on the first violation."""
    from icl import interpreter as I

    n_checked = 0
    for bi in range(b.n):
        rows = range(N_MEMBERS * bi, N_MEMBERS * (bi + 1))
        nonces, bodies, queries, demo_shown = set(), {}, [], {}
        for m, r in enumerate(rows):
            hidden = b.hidden.tokens[r].tolist()
            explicit = b.explicit.tokens[r].tolist()
            meaning = I.MEANING_NAMES[b.meaning[r]]
            progs = I.parse(hidden)
            assert len(progs) == 2, "one demonstration and one query"
            demo, query = progs
            ns = I.nonce_tokens(progs)
            assert len(ns) == 1
            nonces |= ns
            assert any(s.is_nonce for s in demo.statements) and any(s.is_nonce for s in query.statements)
            for prog in (demo, query):
                assert len(prog.statements) == cfg.max_vars + cfg.max_stmts
                assert all(s.is_assign for s in prog.statements[: cfg.max_vars])
                assert len({s.head for s in prog.statements[: cfg.max_vars]}) == cfg.max_vars
                for name in I.MEANING_NAMES:
                    assert I.execute(prog, name).in_range
                assert len({I.execute(prog, name).answer for name in I.MEANING_NAMES}) == 4
            assert I.consistent_meanings(demo) == [meaning], "the demonstration identifies the meaning uniquely"
            assert demo.shown == b.shown[r]
            assert b.hidden.answer[r] == b.explicit.answer[r] == I.execute(query, meaning).answer
            assert b.hidden.query_pos[r] == query.arrow_pos == b.explicit.query_pos[r]
            (nonce,) = ns
            op_tok = P.OP_TOKEN_BASE + b.meaning[r]
            assert all((e == op_tok) if h == nonce else (e == h) for h, e in zip(hidden, explicit, strict=True))
            bodies.setdefault(MEMBER_BODY[m], set()).add(tuple(hidden[1 : demo.arrow_pos - 1]))
            queries.append(tuple(hidden[demo.arrow_pos + 3 : query.arrow_pos + 1]))
            demo_shown[m] = demo.shown
        assert len(nonces) == 1, "same made-up command across the block"
        assert len(set(queries)) == 1, "identical query program across the block"
        assert all(len(v) == 1 for v in bodies.values()), "one body per body index"
        body_tokens = [next(iter(bodies[k])) for k in range(M)]
        assert len(set(body_tokens)) == M, "four different bodies"
        for i in range(M):
            for j in range(i + 1, M):
                differ = sum(x != y for x, y in zip(body_tokens[i], body_tokens[j], strict=True))
                assert differ <= b.bodies.shape[2], "bodies differ only in the asked variable's numbers"
        diag_shown = {demo_shown[int(d)] for d in DIAGONAL}
        assert diag_shown == {int(b.answer[bi])}, "diagonal members show the same answer"
        diag_required = {int(b.hidden.answer[rows[int(d)]]) for d in DIAGONAL}
        assert len(diag_required) == M, "diagonal members need four different query answers"
        n_checked += 1
    return {"blocks_checked": n_checked, "prompts_checked": N_MEMBERS * n_checked}


def control_scores(b: Blocks, fit: Blocks | None = None) -> dict[str, dict[str, float]]:
    """Readers that see only part of the demonstration; every reader also solves the query perfectly.

    answer_only: the meaning most often paired with the shown answer (fitted on ``fit``, default ``b`` itself).
    body_only: the meaning most often paired with the body on the diagonal, i.e. the Bayes guess of which meaning the
    body was built for, from (start, operand) alone (fitted on ``fit``). Ignores the shown answer.
    """
    fit = fit or b
    idx = np.repeat(np.arange(b.n), N_MEMBERS)
    target = b.query_answers[idx, b.meaning]

    def score(pred_meaning: np.ndarray) -> dict[str, float]:
        return block_metrics(b.query_answers[idx, pred_meaning] == target)

    by_answer = np.zeros((P.NUM_NUMBERS, M))
    np.add.at(by_answer, (fit.shown, fit.meaning), 1)
    by_body: dict[tuple, np.ndarray] = {}
    for k in range(M):
        for body_ in fit.bodies[:, k]:
            by_body.setdefault(tuple(body_), np.zeros(M))[k] += 1
    body = b.bodies[idx, MEMBER_BODY[np.tile(np.arange(N_MEMBERS), b.n)]]
    body_guess = np.array([by_body.get(tuple(x), np.zeros(M)).argmax() for x in body])
    return {
        "answer_only": score(by_answer[b.shown].argmax(1)),
        "body_only": score(body_guess),
        "always_keep": score(np.zeros(len(idx), np.int64)),
        "oracle": score(b.meaning),
    }
