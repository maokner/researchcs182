import json

import pytest
import torch

from icl import train


def _args(out, name, **extra):
    base = {
        "task": "programs", "layers": "AA", "d-model": 32, "num-heads": 2, "head-dim": 16, "steps": 40,
        "batch-size": 8, "eval-every": 20, "log-every": 10, "val-size": 32, "quick-eval-pairs": 8,
        "final-eval-pairs": 8, "num-workers": 0, "device": "cpu", "save-every": 10, "out-dir": str(out),
        "run-name": name, **extra,
    }  # fmt: skip
    return [x for k, v in base.items() for x in (f"--{k}", str(v))]


def test_resume_after_a_crash_matches_an_uninterrupted_run(tmp_path, monkeypatch):
    train.main(_args(tmp_path, "full"))

    real_lr_at = train.lr_at

    def crash_at_25(step, cfg):
        if step == 25:
            raise KeyboardInterrupt
        return real_lr_at(step, cfg)

    monkeypatch.setattr(train, "lr_at", crash_at_25)
    with pytest.raises(KeyboardInterrupt):
        train.main(_args(tmp_path, "crashed", resume=1))
    assert (tmp_path / "crashed" / "resume.pt").exists()
    monkeypatch.setattr(train, "lr_at", real_lr_at)
    train.main(_args(tmp_path, "crashed", resume=1))

    full, resumed = (torch.load(tmp_path / n / "model.pt") for n in ("full", "crashed"))
    assert all(torch.equal(full[k], resumed[k]) for k in full)
    steps = [json.loads(line)["step"] for line in (tmp_path / "crashed" / "log.jsonl").read_text().splitlines()]
    assert steps == [10, 20, 30, 40]
    assert not (tmp_path / "crashed" / "resume.pt").exists()
    assert sorted(p.name for p in (tmp_path / "full" / "checkpoints").iterdir()) == [
        "step_00010.pt", "step_00020.pt", "step_00030.pt", "step_00040.pt"
    ]  # fmt: skip
