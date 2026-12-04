"""Train one model on an in-context rule-learning task and evaluate it.

Examples:
    python -m icl.train --task programs --layers GGAG --seed 0 --out-dir runs/exp2
    python -m icl.train --task rules --layers GGGG --seed 0 --out-dir runs/exp1

Outputs in ``<out-dir>/<run-name>/``:
    config.json       full configuration and parameter counts
    log.jsonl         training and validation metrics over time
    model.pt          weights, refreshed at every evaluation and at the end
    checkpoints/      weights every ``--save-every`` steps (``step_XXXXX.pt``), for analysis over training
    resume.pt         model, optimizer and step at the last evaluation; ``--resume 1`` continues from it
    final_eval.json   paired accuracy for every evaluation condition (written last; marks the run as done)
    final_eval.npz    per-prompt correctness, for prompt-level comparisons between runs
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from icl.data import TaskConfig
from icl.evaluate import autocast, evaluate_grid, paired_correct, predict_answers, summarize
from icl.model import ICLModel, ModelConfig, mixer_param_count
from icl.programs import ProgramConfig
from icl.tasks import ProgramsTask, RulesTask


@dataclass
class TrainConfig:
    task: str = "programs"
    # model
    layers: str = "GGGG"
    d_model: int = 128
    num_heads: int = 4
    head_dim: int = 32
    # shared task settings
    min_demos: int = 1
    max_demos: int = 4
    direct_prob: float = 0.25
    # experiment 1 (rules)
    min_cmds: int = 1
    max_cmds: int = 8
    # experiment 2 (programs)
    min_vars: int = 1
    max_vars: int = 6
    min_stmts: int = 1
    max_stmts: int = 8
    # optimization
    seed: int = 0
    steps: int = 20000
    batch_size: int = 256
    lr: float = 1e-3
    min_lr_ratio: float = 0.1
    warmup_steps: int = 1000
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    # logging and evaluation
    log_every: int = 100
    eval_every: int = 1000
    val_size: int = 2048
    quick_eval_pairs: int = 512
    final_eval_pairs: int = 2000
    # runtime
    save_every: int = 0  # also keep the weights every this many steps (0 = only the latest model.pt)
    resume: int = 0  # 1 = continue from resume.pt if it exists (training is deterministic given the step)
    num_workers: int = 1
    cpu_threads: int = 1  # torch CPU threads; containers often report far more CPUs than their quota allows
    data_file: str = ""  # pre-generated training stream from ``python -m icl.pregen``; empty = generate on the fly
    device: str = "auto"
    out_dir: str = "runs/default"
    run_name: str = ""

    def make_task(self) -> RulesTask | ProgramsTask:
        if self.task == "rules":
            return RulesTask(TaskConfig(self.min_cmds, self.max_cmds, self.min_demos, self.max_demos, self.direct_prob))
        if self.task == "programs":
            return ProgramsTask(
                ProgramConfig(
                    min_vars=self.min_vars,
                    max_vars=self.max_vars,
                    min_stmts=self.min_stmts,
                    max_stmts=self.max_stmts,
                    min_demos=self.min_demos,
                    max_demos=self.max_demos,
                    direct_prob=self.direct_prob,
                )
            )
        raise ValueError(f"unknown task {self.task!r}")

    def model(self, vocab_size: int) -> ModelConfig:
        return ModelConfig(
            layers=self.layers,
            d_model=self.d_model,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            vocab_size=vocab_size,
        )


def parse_args(argv: list[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for field in dataclasses.fields(TrainConfig):
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=type(field.default), default=field.default)
    return TrainConfig(**vars(parser.parse_args(argv)))


def resolve_device(name: str) -> torch.device:
    # Never pick Apple MPS automatically; it must be requested explicitly.
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def train_rng(seed: int, step: int) -> np.random.Generator:
    return np.random.default_rng([0, seed, step])


def val_rng(chunk: int) -> np.random.Generator:
    """Validation data is the same for every run, regardless of the training seed."""
    return np.random.default_rng([1, chunk])


# Settings that determine the training stream; a pre-generated file must match them exactly.
STREAM_FIELDS = (
    "task", "min_demos", "max_demos", "direct_prob", "min_cmds", "max_cmds",
    "min_vars", "max_vars", "min_stmts", "max_stmts", "seed", "steps", "batch_size",
)  # fmt: skip


def stream_settings(cfg: TrainConfig) -> dict:
    return {f: getattr(cfg, f) for f in STREAM_FIELDS}


class StepBatches(Dataset):
    """Batch ``i`` is a pure function of (seed, i), so every architecture sees identical training data."""

    def __init__(self, task, cfg: TrainConfig, start: int = 0) -> None:
        self.task, self.batch_size, self.seed, self.steps = task, cfg.batch_size, cfg.seed, cfg.steps
        self.start = start
        self.data_file = cfg.data_file
        self._stream = None
        if self.data_file:
            meta = json.loads(Path(self.data_file).with_suffix(".json").read_text())
            if meta != stream_settings(cfg):
                raise ValueError(f"{self.data_file} was generated with different settings: {meta}")

    def __len__(self) -> int:
        return self.steps - self.start

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        step = self.start + index
        if self.data_file:
            if self._stream is None:
                self._stream = np.load(self.data_file, mmap_mode="r")
            tokens = torch.from_numpy(self._stream[step].astype(np.int64))
            return tokens, tokens == self.task.arrow_token
        batch = self.task.train_batch(train_rng(self.seed, step), self.batch_size)
        return torch.from_numpy(batch.tokens), torch.from_numpy(batch.loss_mask)


def answer_loss(model: torch.nn.Module, tokens: torch.Tensor, loss_mask: torch.Tensor) -> torch.Tensor:
    logits = model(tokens[:, :-1])
    mask = loss_mask[:, :-1]
    return F.cross_entropy(logits[mask].float(), tokens[:, 1:][mask])


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    cosine = 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cosine)


def make_optimizer(model: torch.nn.Module, cfg: TrainConfig, device: torch.device) -> torch.optim.Optimizer:
    decay, no_decay = [], []
    for p in model.parameters():
        if p.ndim >= 2 and not getattr(p, "_no_weight_decay", False):
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [
        {"params": decay, "weight_decay": cfg.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.95), fused=device.type == "cuda")


class Validator:
    def __init__(self, cfg: TrainConfig, task, device: torch.device) -> None:
        chunk = 512
        batches = [task.train_batch(val_rng(i), chunk) for i in range(math.ceil(cfg.val_size / chunk))]
        self.tokens = np.concatenate([b.tokens for b in batches])[: cfg.val_size]
        self.loss_mask = np.concatenate([b.loss_mask for b in batches])[: cfg.val_size]
        self.query_pos = np.concatenate([b.query_pos for b in batches])[: cfg.val_size]
        self.answer = np.concatenate([b.answer for b in batches])[: cfg.val_size]
        self.task, self.cfg, self.device = task, cfg, device

    @torch.no_grad()
    def __call__(self, model: torch.nn.Module) -> dict[str, float]:
        model.eval()
        losses = []
        for s in range(0, len(self.tokens), 512):
            t = torch.from_numpy(self.tokens[s : s + 512]).to(self.device)
            m = torch.from_numpy(self.loss_mask[s : s + 512]).to(self.device)
            with autocast(self.device):
                losses.append(answer_loss(model, t, m).item())
        model.train()
        pred = predict_answers(model, self.tokens, self.query_pos, self.device)
        out = {"val_loss": float(np.mean(losses)), "val_query_acc": float((pred == self.answer).mean())}
        for name, cond in self.task.quick_conditions().items():
            correct = paired_correct(model, self.task, self.device, cond, self.cfg.quick_eval_pairs)
            out[f"paired_{name}"] = summarize(*correct)["paired_acc"]
        return out


def _resume_key(cfg: TrainConfig) -> dict:
    """Settings that must match for a resumed run to continue the same training run."""
    skip = {"resume", "num_workers", "cpu_threads", "device", "out_dir", "run_name", "data_file", "save_every"}
    return {k: v for k, v in dataclasses.asdict(cfg).items() if k not in skip}


def _atomic_save(obj: dict, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _truncate_log(path: Path, step: int) -> None:
    """Drop log records after ``step`` (written after the last resume point)."""
    if not path.exists():
        return
    keep = [line for line in path.read_text().splitlines() if line and json.loads(line)["step"] <= step]
    path.write_text("".join(line + "\n" for line in keep))


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    device = resolve_device(cfg.device)
    torch.set_num_threads(cfg.cpu_threads)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    run_dir = Path(cfg.out_dir) / (cfg.run_name or f"{cfg.layers}_s{cfg.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    resume_path = run_dir / "resume.pt"
    resuming = bool(cfg.resume) and resume_path.exists()
    stale_files = ["final_eval.json", "final_eval.npz"] + ([] if resuming else ["log.jsonl"])
    for stale in stale_files:
        (run_dir / stale).unlink(missing_ok=True)

    task = cfg.make_task()
    model = ICLModel(cfg.model(task.vocab_size)).to(device)
    params = {"total": model.num_params(), "mixers": mixer_param_count(model)}
    print(f"[{run_dir.name}] task={task.name} device={device} params={params['total']:,}", flush=True)

    optimizer = make_optimizer(model, cfg, device)
    start_step = 0
    if resuming:
        state = torch.load(resume_path, map_location=device)
        if state["config"] != _resume_key(cfg):
            raise ValueError(f"{resume_path} was saved with a different configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
        _truncate_log(run_dir / "log.jsonl", start_step)
        print(f"[{run_dir.name}] resuming at step {start_step}", flush=True)
    else:
        (run_dir / "config.json").write_text(json.dumps({"train": dataclasses.asdict(cfg), "params": params}, indent=2))
    ckpt_dir = run_dir / "checkpoints"
    if cfg.save_every:
        ckpt_dir.mkdir(exist_ok=True)

    loader = DataLoader(
        StepBatches(task, cfg, start_step),
        batch_size=None,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=cfg.num_workers > 0,
        prefetch_factor=4 if cfg.num_workers > 0 else None,
    )
    validate = Validator(cfg, task, device)

    log_file = (run_dir / "log.jsonl").open("a")

    def log(record: dict) -> None:
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

    model.train()
    prior = 0.0
    if resuming and (run_dir / "log.jsonl").exists():
        lines = (run_dir / "log.jsonl").read_text().splitlines()
        prior = json.loads(lines[-1])["elapsed_s"] if lines else 0.0
    start = time.time() - prior
    window_loss, window_n = 0.0, 0
    for step, (tokens, loss_mask) in enumerate(loader, start=start_step):
        lr = lr_at(step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        tokens = tokens.to(device, non_blocking=True)
        loss_mask = loss_mask.to(device, non_blocking=True)

        with autocast(device):
            loss = answer_loss(model, tokens, loss_mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimizer.step()

        # Accumulate on the device; syncing every step would stall a GPU this fast on a model this small.
        window_loss = window_loss + loss.detach()
        window_n += 1
        done = step + 1
        if done % cfg.log_every == 0 or done == cfg.steps:
            train_loss = (window_loss / window_n).item()
            if not math.isfinite(train_loss):
                raise RuntimeError(f"non-finite training loss by step {done}")
            record = {
                "step": done,
                "train_loss": train_loss,
                "lr": lr,
                "grad_norm": float(grad_norm),
                "elapsed_s": time.time() - start,
            }
            window_loss, window_n = 0.0, 0
            if done % cfg.eval_every == 0 or done == cfg.steps:
                record.update(validate(model))
                torch.save(model.state_dict(), run_dir / "model.pt")
            if cfg.save_every and done % cfg.save_every == 0:
                torch.save(model.state_dict(), ckpt_dir / f"step_{done:05d}.pt")
            if done % cfg.eval_every == 0 and done < cfg.steps:
                _atomic_save(
                    {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": done,
                     "config": _resume_key(cfg)},
                    resume_path,
                )  # fmt: skip
            log(record)
            msg = " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items())
            print(f"[{run_dir.name}] {msg}", flush=True)

    log_file.close()
    torch.save(model.state_dict(), run_dir / "model.pt")
    resume_path.unlink(missing_ok=True)

    results = evaluate_grid(model, task, device, cfg.final_eval_pairs)
    arrays = {}
    for key, (_, correct_a, correct_b) in results.items():
        arrays[f"{key.replace('/', '.')}.a"] = correct_a
        arrays[f"{key.replace('/', '.')}.b"] = correct_b
    np.savez_compressed(run_dir / "final_eval.npz", **arrays)
    summary = {
        "task": task.name,
        "axes": list(task.axes),
        "reference": getattr(task, "reference", None),
        "layers": cfg.layers,
        "seed": cfg.seed,
        "params": params,
        "train_time_s": time.time() - start,
        "results": {key: {"cond": cond, **summarize(a, b)} for key, (cond, a, b) in results.items()},
    }
    (run_dir / "final_eval.json").write_text(json.dumps(summary, indent=2))
    print(f"[{run_dir.name}] done in {summary['train_time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
