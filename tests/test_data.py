import numpy as np
import pytest

from icl import data
from icl.data import (
    ARROW,
    BOS,
    ITEM_LEN,
    MAX_VALUE,
    NONCE_BASE,
    NUM_MEANINGS,
    OP_TOKEN_BASE,
    PAD,
    PAIR_X,
    PAIR_Y,
    SEP,
    VOCAB_SIZE,
    TaskConfig,
    apply_meanings,
    paired_spec,
    render,
    sample_spec,
    used_length,
)

CFG = TaskConfig()


def _batch(seed=0, n=256, **kw):
    spec = sample_spec(np.random.default_rng(seed), CFG, n, **kw)
    return spec, render(spec)


def test_vocab_ranges_do_not_overlap():
    specials = [PAD, BOS, ARROW, SEP]
    assert min(specials) == MAX_VALUE + 1
    assert len(set(specials)) == 4
    assert max(specials) + 1 == OP_TOKEN_BASE
    assert NONCE_BASE == OP_TOKEN_BASE + NUM_MEANINGS
    assert VOCAB_SIZE == NONCE_BASE + data.NUM_NONCE


def test_pair_table_keeps_every_meaning_in_range_and_distinct():
    assert len(PAIR_X) > 200
    outs = apply_meanings(PAIR_X, PAIR_Y)
    assert outs.min() >= 0 and outs.max() <= MAX_VALUE
    for i in range(NUM_MEANINGS):
        for j in range(i + 1, NUM_MEANINGS):
            assert (outs[i] != outs[j]).all()


def test_render_layout_and_answers():
    spec, batch = _batch()
    assert batch.tokens.shape == (256, CFG.seq_len)
    assert (batch.tokens[:, 0] == BOS).all()
    rows, cols = np.nonzero(batch.loss_mask)
    assert (batch.tokens[rows, cols] == ARROW).all()
    # The target after each ARROW is the meaning of that item's command applied to x and y.
    z = batch.tokens[rows, cols + 1]
    x, y = batch.tokens[rows, cols - 3], batch.tokens[rows, cols - 1]
    item = (cols - 1) // ITEM_LEN
    cmd = spec.item_cmd[rows, item]
    meaning = spec.meanings[rows, cmd]
    assert (z == apply_meanings(x, y)[meaning, np.arange(len(z))]).all()
    assert (batch.tokens[rows, cols + 2] == SEP).all()


def test_each_demo_identifies_exactly_one_meaning():
    _, batch = _batch(seed=1)
    rows, cols = np.nonzero(batch.loss_mask)
    x, y, z = batch.tokens[rows, cols - 3], batch.tokens[rows, cols - 1], batch.tokens[rows, cols + 1]
    matches = (apply_meanings(x, y) == z[None]).sum(0)
    assert (matches == 1).all()


def test_command_tokens_are_consistent_within_a_prompt_and_fresh_across_prompts():
    spec, batch = _batch(seed=2, direct=False)
    for b in range(64):
        tok_of = {}
        for i in np.nonzero(spec.item_cmd[b] >= 0)[0]:
            tok = batch.tokens[b, 1 + i * ITEM_LEN + 1]
            assert NONCE_BASE <= tok < VOCAB_SIZE
            tok_of.setdefault(spec.item_cmd[b, i], set()).add(tok)
        assert all(len(t) == 1 for t in tok_of.values())
        assert len({next(iter(t)) for t in tok_of.values()}) == len(tok_of)


def test_direct_prompts_use_real_operation_tokens():
    spec, batch = _batch(seed=3, direct=True)
    valid = spec.item_cmd >= 0
    cmd_tok = batch.tokens[:, 2::ITEM_LEN][:, : spec.item_cmd.shape[1]]
    meaning = np.take_along_axis(spec.meanings, np.maximum(spec.item_cmd, 0), 1)
    assert (cmd_tok[valid] == OP_TOKEN_BASE + meaning[valid]).all()


def test_training_demo_counts_and_query_placement():
    spec, batch = _batch(seed=4, n=512)
    rows = np.arange(512)
    query_cmd = spec.item_cmd[rows, spec.query_item]
    for b in range(512):
        demos = spec.item_cmd[b, : spec.query_item[b]]
        assert (demos >= 0).all()
        n_q = (demos == query_cmd[b]).sum()
        assert CFG.min_demos <= n_q <= CFG.max_demos
        assert (spec.item_cmd[b, spec.query_item[b] + 1 :] == -1).all()
    tail = np.arange(CFG.seq_len)[None, :] > (batch.query_pos + 2)[:, None]
    assert (batch.tokens[tail] == PAD).all()
    assert (batch.tokens[rows, batch.query_pos + 1] == batch.answer).all()


@pytest.mark.parametrize("k,d", [(1, 0), (1, 1), (3, 2), (8, 4)])
def test_eval_conditions_are_exact(k, d):
    spec, batch = _batch(seed=5, n=64, n_cmds=k, n_demos=d)
    assert (spec.query_item == k * d).all()
    assert used_length(spec) == 1 + (k * d + 1) * ITEM_LEN
    for b in range(64):
        counts = np.bincount(spec.item_cmd[b, : k * d], minlength=CFG.max_cmds)
        assert (counts[:k] == d).all() and (counts[k:] == 0).all()


@pytest.mark.parametrize("direct", [False, True])
def test_pairs_differ_only_in_the_queried_command(direct):
    rng = np.random.default_rng(6)
    spec_a = sample_spec(rng, CFG, 256, n_cmds=4, n_demos=2, direct=direct)
    spec_b = paired_spec(rng, spec_a)
    a, b = render(spec_a), render(spec_b)
    assert (a.answer != b.answer).all()
    assert (a.query_pos == b.query_pos).all()
    rows = np.arange(256)
    query_cmd = spec_a.item_cmd[rows, spec_a.query_item]
    item_of_pos = np.maximum((np.arange(CFG.seq_len) - 1) // ITEM_LEN, 0)
    cmd_at = np.take_along_axis(spec_a.item_cmd, np.broadcast_to(item_of_pos, a.tokens.shape), 1)
    differs = a.tokens != b.tokens
    assert (cmd_at[differs] == np.broadcast_to(query_cmd[:, None], a.tokens.shape)[differs]).all()
    offset = ((np.arange(CFG.seq_len) - 1) % ITEM_LEN)[None, :].repeat(256, 0)
    allowed = {4, 1} if direct else {4}
    assert set(np.unique(offset[differs])) <= allowed


def test_inputs_carry_no_information_about_the_meaning():
    spec, batch = _batch(seed=7, n=4096)
    rows, cols = np.nonzero(batch.loss_mask)
    meaning = spec.meanings[rows, spec.item_cmd[rows, (cols - 1) // ITEM_LEN]]
    x = batch.tokens[rows, cols - 3]
    means = [x[meaning == m].mean() for m in range(NUM_MEANINGS)]
    assert max(means) - min(means) < 0.3


def test_generation_is_deterministic():
    _, a = _batch(seed=8)
    _, b = _batch(seed=8)
    assert (a.tokens == b.tokens).all()


def test_loss_mask_is_exactly_the_arrow_tokens():
    """Pre-generated streams store only tokens and recover the loss mask this way."""
    _, batch = _batch(seed=9)
    assert (batch.loss_mask == (batch.tokens == ARROW)).all()
