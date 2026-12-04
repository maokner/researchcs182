import dataclasses
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from icl import blocks as BL
from icl import diagnostic as D
from icl import interpreter as I
from icl import programs as P
from icl import quartets as Q
from icl.model import ICLModel, ModelConfig

CFG = P.ProgramConfig()


@pytest.fixture(scope="module")
def quartets():
    return Q.make_quartets(np.random.default_rng(0), CFG, 300)


def test_every_quartet_passes_the_independent_interpreter(quartets):
    assert Q.check_quartets(quartets, CFG) == {"quartets_checked": 300, "prompts_checked": 1200}


def test_value_pairs_follow_the_training_rules():
    x, y = Q.VALUE_PAIRS.T
    assert len(Q.VALUE_PAIRS) > 300
    assert (x != y).all() and (x >= 1).all() and (y >= 1).all() and (x + y <= P.MAX_VALUE).all()
    assert ((x != 2 * y) & (y != 2 * x)).all()


def test_counterbalancing_makes_answer_and_body_alone_uninformative(quartets):
    c = Q.control_scores(quartets)
    assert c["answer_only"]["same_answer_pair_acc"] == 0 and c["answer_only"]["quartet_acc"] == 0
    assert c["body_only"]["same_answer_pair_acc"] == 0.5 and c["body_only"]["quartet_acc"] == 0
    assert c["always_keep"]["same_answer_pair_acc"] == 0
    assert c["oracle"]["same_answer_pair_acc"] == 1 and c["oracle"]["quartet_acc"] == 1
    # Each shown answer is paired with KEEP and SET equally often.
    for v in np.unique(quartets.shown):
        sel = quartets.shown == v
        assert (quartets.meaning[sel] == Q.KEEP).mean() == 0.5


def test_quartet_layout(quartets):
    s = quartets.shown.reshape(-1, 4)
    assert (s[:, 0] == quartets.x).all() and (s[:, 3] == quartets.x).all()
    assert (s[:, 1] == quartets.y).all() and (s[:, 2] == quartets.y).all()
    a = quartets.hidden.answer.reshape(-1, 4)
    assert (a[:, 0] == quartets.query_keep).all() and (a[:, 1] == quartets.query_set).all()
    assert (a[:, 2] == quartets.query_keep).all() and (a[:, 3] == quartets.query_set).all()
    assert (quartets.query_keep != quartets.query_set).all()
    # Critical command lands at every body position.
    assert set(quartets.demo_cmd_slot) == set(range(CFG.max_stmts))


def test_eval_set_is_fixed():
    a, b = Q.eval_quartets(CFG, 50), Q.eval_quartets(CFG, 50)
    assert (a.hidden.tokens == b.hidden.tokens).all() and (a.explicit.tokens == b.explicit.tokens).all()


def test_check_catches_a_corrupted_prompt(quartets):
    tokens = quartets.hidden.tokens.copy()
    tokens[0, quartets.hidden.query_pos[0] + 1] = (tokens[0, quartets.hidden.query_pos[0] + 1] + 1) % 31
    bad = dataclasses.replace(quartets, hidden=dataclasses.replace(quartets.hidden, tokens=tokens))
    with pytest.raises(AssertionError):
        Q.check_quartets(bad, CFG)


def test_metrics():
    c = np.array([[1, 1, 1, 1], [1, 0, 0, 1], [1, 1, 0, 0]], bool).ravel()
    m = Q.quartet_metrics(c)
    assert m["quartet_acc"] == pytest.approx(1 / 3)
    assert m["same_answer_pair_acc"] == pytest.approx(3 / 6)  # (0,3) right in rows 0,1; (1,2) right in row 0
    assert m["same_body_pair_acc"] == pytest.approx(3 / 6)  # (0,1) right in rows 0,2; (2,3) right in row 0


def test_interpreter_agrees_with_the_training_renderer():
    prompts = P.sample_prompts(np.random.default_rng(3), CFG, 64)
    batch = P.render(prompts, CFG)
    for b in range(64):
        progs = I.parse(batch.tokens[b].tolist())
        assert len(progs) == prompts.n_demos[b] + 1
        meaning = I.MEANING_NAMES[prompts.meaning[b]]
        for prog in progs:
            assert I.execute(prog, meaning).answer == prog.shown
        if not prompts.direct[b]:
            for prog in progs:
                assert I.consistent_meanings(prog) == [meaning]


def test_matched_fourop_twins_share_programs():
    f = D.matched_fourop(CFG, 64, 6, 8)
    assert (f.hidden_a.answer == f.explicit_a.answer).all() and (f.hidden_b.answer == f.explicit_b.answer).all()
    assert (f.hidden_a.answer != f.hidden_b.answer).all()
    same = f.hidden_a.tokens == f.explicit_a.tokens
    assert (f.hidden_a.tokens[~same] >= P.NONCE_BASE).all()
    assert (f.explicit_a.tokens[~same] < P.VAR_BASE).all()


def test_zero_mixers_removes_only_that_layer():
    torch.manual_seed(0)
    model = ICLModel(ModelConfig(layers="AA", d_model=32, num_heads=2, head_dim=16, vocab_size=P.VOCAB_SIZE)).eval()
    tokens = torch.randint(0, P.VOCAB_SIZE, (2, 12))
    base = model(tokens)
    with D.zero_mixers(model, [1]):
        ablated = model(tokens)
        h = model.embed(tokens)
        h = model.blocks[0](h)
        h = h + model.blocks[1].mlp(model.blocks[1].norm2(h))
        manual = model.head(model.norm(h))
    assert not torch.allclose(base, ablated)
    assert torch.allclose(ablated, manual, atol=1e-6)
    assert torch.allclose(model(tokens), base)  # hooks removed


def _load_script(name):
    path = Path(__file__).parent.parent / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _fake_run(root, arch, seed, hidden, explicit):
    def block(h, e):
        def mode(v):
            return {k: v for k in ("same_answer_group_acc", "block_acc", "item_acc", "same_answer_pair_acc",
                                   "quartet_acc")}  # fmt: skip

        return {
            "quartets": {"hidden": mode(h), "explicit": mode(e)},
            "fourop_V6_S8_D1": {"hidden": {"paired_acc": h}, "explicit": {"paired_acc": e}},
            "blocks": {k: {"hidden": mode(h), "explicit": mode(e)} for k in BL.PATTERNS},
        }

    d = root / f"{arch}_s{seed}"
    d.mkdir(parents=True)
    zero = f"zero_L1_{arch[1]}"
    metrics = {"full": block(hidden, explicit), zero: block(hidden - 0.1, explicit - 0.01)}
    controls = {"quartets": {"answer_only": {"same_answer_pair_acc": 0}, "body_only": {"same_answer_pair_acc": 0.5}}}
    summary = {"controls": controls, "interpreter_check": {"quartets": {"prompts_checked": 4}}, "metrics": metrics}
    (d / "diagnostic.json").write_text(json.dumps(summary))


@pytest.mark.parametrize(("gain", "expected"), [(0.06, "YES"), (0.0, "NO"), (0.02, "INCONCLUSIVE")])
def test_decision_rule(tmp_path, gain, expected):
    mod = _load_script("analyze_exp4")
    rng = np.random.default_rng(0)
    seeds = list(range(10, 18))
    for s in seeds:
        noise = rng.normal(0, 0.005)
        _fake_run(tmp_path, "GGGG", s, 0.60, 0.98)
        _fake_run(tmp_path, "GAGG", s, 0.60 + gain + noise, 0.98)
    r = mod.analyze(tmp_path, seeds, "GGGG", "GAGG", 0.02, 1)
    assert r["primary"]["decision"] == expected
    assert r["primary"]["n"] == 8
    assert r["ablation"]["GAGG"]["primary"]["hidden_minus_explicit_cost"]["mean"] == pytest.approx(0.09)
    assert "Primary" in mod.markdown(r)


@pytest.mark.parametrize("key", list(BL.PATTERNS))
def test_blocks_pass_the_independent_interpreter_and_defeat_partial_readers(key):
    pattern = BL.PATTERNS[key]
    b = BL.make_blocks(np.random.default_rng(1), CFG, 60, pattern)
    assert BL.check_blocks(b, CFG) == {"blocks_checked": 60, "prompts_checked": 960}
    fit = BL.make_blocks(np.random.default_rng(2), CFG, 2000, pattern)
    c = BL.control_scores(b, fit)
    assert c["answer_only"]["same_answer_group_acc"] == 0
    assert c["body_only"]["same_answer_group_acc"] < 0.15
    assert c["oracle"]["block_acc"] == 1
    # Diagonal members show the block's answer under four different meanings.
    shown = b.shown.reshape(-1, 16)[:, BL.DIAGONAL]
    assert (shown == b.answer[:, None]).all()


def test_block_patterns_place_the_statements_in_order():
    b = BL.make_blocks(np.random.default_rng(3), CFG, 20, ("cmd", "add"))
    for r in range(0, 320, 16):
        demo = I.parse(b.hidden.tokens[r].tolist())[0]
        on_asked = [s for s in demo.statements[CFG.max_vars :] if not s.is_assign and s.target == demo.asked]
        assert [s.is_nonce for s in on_asked] == [True, False]
        assert on_asked[1].op_name == "add"


def test_block_metrics():
    c = np.ones((2, 4, 4), bool)
    c[1, 2, 2] = False  # one diagonal miss in block 1
    m = BL.block_metrics(c.ravel())
    assert m["same_answer_group_acc"] == 0.5 and m["block_acc"] == 0.5
    assert m["same_body_group_acc"] == pytest.approx(7 / 8)
