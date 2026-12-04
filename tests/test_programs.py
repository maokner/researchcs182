import numpy as np
import pytest

from icl import programs as P
from icl.programs import ProgramConfig, render, sample_prompts, with_other_meaning

CFG = ProgramConfig()


def _prompts(seed=0, n=128, **kw):
    return sample_prompts(np.random.default_rng(seed), CFG, n, **kw)


def _run(tokens, meaning):
    """Independent interpreter: parse rendered tokens and execute them. Returns (answer, arrow_pos) per program."""
    out, env, i = [], {}, 1
    ops = [lambda v, n: v, lambda v, n: n, lambda v, n: v + n, lambda v, n: abs(v - n)]
    while i < len(tokens) and tokens[i] != P.PAD:
        head = tokens[i]
        if head == P.QUESTION:
            out.append((env[tokens[i + 1]], i + 2))
            assert tokens[i + 2] == P.ARROW and tokens[i + 4] == P.END
            env, i = {}, i + P.QUESTION_LEN
            continue
        assert tokens[i + 3] == P.SEMI
        if tokens[i + 1] == P.ASSIGN:
            assert P.VAR_BASE <= head < P.NONCE_BASE
            env[head] = tokens[i + 2]
        else:
            m = head - P.OP_TOKEN_BASE if head < P.VAR_BASE else meaning
            env[tokens[i + 1]] = ops[m](env[tokens[i + 1]], tokens[i + 2])
            assert 0 <= env[tokens[i + 1]] <= P.MAX_VALUE
        i += P.STMT_LEN
    return out


def test_vocab_layout():
    assert P.PAD == P.MAX_VALUE + 1
    assert P.VAR_BASE == P.OP_TOKEN_BASE + P.NUM_MEANINGS
    assert P.VOCAB_SIZE == P.NONCE_BASE + P.NUM_NONCE


@pytest.mark.parametrize("direct", [False, True])
def test_rendered_programs_execute_to_the_stated_answers(direct):
    prompts = _prompts(seed=1, direct=direct)
    batch = render(prompts, CFG)
    assert batch.tokens.shape == (128, CFG.seq_len)
    for b in range(128):
        tokens = batch.tokens[b].tolist()
        results = _run(tokens, prompts.meaning[b])
        assert len(results) == prompts.n_demos[b] + 1
        for value, arrow in results:
            assert tokens[arrow + 1] == value
        arrows = np.nonzero(batch.loss_mask[b])[0].tolist()
        assert arrows == [a for _, a in results]
        assert batch.query_pos[b] == arrows[-1]
        assert batch.answer[b] == results[-1][0]


def test_direct_prompts_contain_no_made_up_command():
    batch = render(_prompts(seed=2, direct=True), CFG)
    assert not ((batch.tokens >= P.NONCE_BASE) & (batch.tokens < P.VOCAB_SIZE)).any()


def test_nonce_prompts_use_one_made_up_command_per_prompt():
    batch = render(_prompts(seed=3, direct=False), CFG)
    for row in batch.tokens:
        nonce = set(row[(row >= P.NONCE_BASE)].tolist())
        assert len(nonce) == 1


def test_changing_the_meaning_changes_only_the_answers():
    """No leakage: everything the model sees except the answers is identical under every meaning."""
    rng = np.random.default_rng(4)
    prompts = sample_prompts(rng, CFG, 256, direct=False)
    a = render(prompts, CFG)
    b = render(with_other_meaning(rng, prompts), CFG)
    differs = a.tokens != b.tokens
    answer_pos = np.zeros_like(differs)
    rows, cols = np.nonzero(a.loss_mask)
    answer_pos[rows, cols + 1] = True
    assert not (differs & ~answer_pos).any()
    # Every program asks about a variable whose value depends on the meaning, so every answer differs.
    assert (differs == answer_pos).all()
    assert (a.answer != b.answer).all()


@pytest.mark.parametrize("v,s,d", [(1, 1, 0), (3, 4, 2), (6, 8, 4)])
def test_fixed_conditions_are_exact(v, s, d):
    prompts = _prompts(seed=5, n=64, n_vars=v, n_stmts=s, n_demos=d)
    batch = render(prompts, CFG)
    program_len = P.STMT_LEN * (v + s) + P.QUESTION_LEN
    assert ((batch.tokens != P.PAD).sum(1) == 1 + (d + 1) * program_len).all()
    for row in batch.tokens:
        assert (row == P.QUESTION).sum() == d + 1
        assert (row == P.ASSIGN).sum() >= v * (d + 1)


def test_every_program_uses_the_made_up_command():
    batch = render(_prompts(seed=6, n=256, direct=False), CFG)
    for row in batch.tokens:
        n_questions = (row == P.QUESTION).sum()
        n_cmds = (row >= P.NONCE_BASE).sum()
        assert n_cmds >= n_questions


def test_generation_is_deterministic():
    a = render(_prompts(seed=7), CFG)
    b = render(_prompts(seed=7), CFG)
    assert (a.tokens == b.tokens).all()


def test_loss_mask_is_exactly_the_arrow_tokens():
    """Pre-generated streams store only tokens and recover the loss mask this way."""
    batch = render(_prompts(seed=8, n=256), CFG)
    assert (batch.loss_mask == (batch.tokens == P.ARROW)).all()
