"""Model tests. The Gated DeltaNet cases need CUDA (Flash Linear Attention runs on Triton)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from icl.data import VOCAB_SIZE, TaskConfig, render, sample_spec  # noqa: E402
from icl.evaluate import evaluate_grid, summarize  # noqa: E402
from icl.model import ICLModel, ModelConfig, mixer_param_count  # noqa: E402
from icl.programs import ProgramConfig  # noqa: E402
from icl.tasks import ProgramsTask, RulesTask  # noqa: E402
from icl.train import answer_loss  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if HAS_CUDA else "cpu")
PATTERNS = ["AAAA"] + (["GGGG", "GGAG", "AGGG"] if HAS_CUDA else [])


def _model(layers):
    torch.manual_seed(0)
    return ICLModel(ModelConfig(layers=layers, vocab_size=VOCAB_SIZE)).to(DEVICE)


@pytest.mark.parametrize("layers", PATTERNS)
def test_model_is_causal(layers):
    model = _model(layers).eval()
    batch = render(sample_spec(np.random.default_rng(0), TaskConfig(), 4))
    t1 = torch.from_numpy(batch.tokens).to(DEVICE)
    t2 = t1.clone()
    cut = 100
    t2[:, cut:] = torch.randint(0, VOCAB_SIZE, t2[:, cut:].shape, device=DEVICE)
    with torch.no_grad():
        l1, l2 = model(t1), model(t2)
    torch.testing.assert_close(l1[:, :cut], l2[:, :cut], atol=2e-3, rtol=2e-3)
    assert not torch.allclose(l1[:, cut:], l2[:, cut:])


@pytest.mark.skipif(not HAS_CUDA, reason="Gated DeltaNet needs CUDA")
def test_mixer_parameter_counts_are_matched():
    counts = mixer_param_count(_model("GAGG"))
    gdn, attn = counts["0:G"], counts["1:A"]
    # GDN's extra short convolutions and gate projections add about 2.5%.
    assert abs(gdn - attn) / gdn < 0.03, counts


@pytest.mark.parametrize("layers", PATTERNS)
def test_a_few_steps_reduce_loss_on_a_fixed_batch(layers):
    model = _model(layers).train()
    batch = render(sample_spec(np.random.default_rng(1), TaskConfig(), 32))
    tokens = torch.from_numpy(batch.tokens).to(DEVICE)
    mask = torch.from_numpy(batch.loss_mask).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(30):
        loss = answer_loss(model, tokens, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.8 * losses[0], losses


@pytest.mark.parametrize(
    "task",
    [RulesTask(TaskConfig(max_cmds=2, max_demos=2)), ProgramsTask(ProgramConfig(max_vars=2, max_stmts=2, max_demos=2))],
    ids=["rules", "programs"],
)
def test_evaluation_runs_end_to_end(task):
    model = ICLModel(ModelConfig(layers="AAAA", vocab_size=task.vocab_size)).to(DEVICE)
    results = evaluate_grid(model, task, DEVICE, n_pairs=8)
    assert len(results) == len(task.eval_conditions())
    for _cond, a, b in results.values():
        s = summarize(a, b)
        assert 0.0 <= s["paired_acc"] <= s["acc"] <= 1.0
