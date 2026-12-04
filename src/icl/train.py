"""Train one model on the in-context rule-learning task and evaluate it.

Example:
    python -m icl.train --layers GGAG --seed 0 --out-dir runs/main

Outputs in ``<out-dir>/<run-name>/``:
    config.json       full configuration and parameter counts
    log.jsonl         training and validation metrics over time
    final_eval.json   paired accuracy for every evaluation condition (written last; marks the run as done)
    final_eval.npz    per-prompt correctness, for prompt-level comparisons between runs
    model.pt          final weights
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

from icl.data import VOCAB_SIZE, TaskConfig, render, sample_spec, train_rng, val_rng
from icl.evaluate import autocast, evaluate_grid, paired_correct, predict_answers, summarize
from icl.model import ICLModel, ModelConfig, mixer_param_count


@dataclass
class TrainConfig:
    # model
    layers: str = "GGGG"
    d_model: int = 128
    num_heads: int = 2
    head_dim: int = 64
    # task
    min_cmds: int = 1
    max_cmds: int = 8
    min_demos: int = 1
    max_demos: int = 4
    direct_prob: float = 0.25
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
    num_workers: int = 4
    device: str = "auto"
    out_dir: str = "runs/default"
    run_name: str = ""

    def task(self) -> TaskConfig:
        return TaskConfig(self.min_cmds, self.max_cmds, self.min_demos, self.max_demos, self.direct_prob)

    def model(self) -> ModelConfig:
        return ModelConfig(
            layers=self.layers,
            d_model=self.d_model,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            vocab_size=VOCAB_SIZE,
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


class StepBatches(Dataset):
    """Batch ``i`` is a pure function of (seed, i), so every architecture sees identical training data."""

    def __init__(self, task: TaskConfig, batch_size: int, seed: int, steps: int) -> None:
        self.task, self.batch_size, self.seed, self.steps = task, batch_size, seed, steps

    def __len__(self) -> int:
        return self.steps

    def __getitem__(self, step: int) -> tuple[torch.Tensor, torch.Tensor]:
        batch = render(sample_spec(train_rng(self.seed, step), self.task, self.batch_size))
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
    def __init__(self, cfg: TrainConfig, device: torch.device) -> None:
        task = cfg.task()
        chunk = 512
        batches = [render(sample_spec(val_rng(i), task, chunk)) for i in range(math.ceil(cfg.val_size / chunk))]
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
        quick = {
            "K1_D1": (1, 1, False),
            f"K{self.task.max_cmds}_D1": (self.task.max_cmds, 1, False),
            f"K{self.task.max_cmds}_D{self.task.max_demos}": (self.task.max_cmds, self.task.max_demos, False),
            f"direct_K{self.task.max_cmds}_D1": (self.task.max_cmds, 1, True),
        }
        for name, (k, d, direct) in quick.items():
            correct = paired_correct(
                model, self.task, self.device, n_cmds=k, n_demos=d, direct=direct, n_pairs=self.cfg.quick_eval_pairs
            )
            out[f"paired_{name}"] = summarize(correct)["paired_acc"]
        return out


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    run_dir = Path(cfg.out_dir) / (cfg.run_name or f"{cfg.layers}_s{cfg.seed}")
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("final_eval.json", "final_eval.npz", "log.jsonl"):
        (run_dir / stale).unlink(missing_ok=True)

    model = ICLModel(cfg.model()).to(device)
    params = {"total": model.num_params(), "mixers": mixer_param_count(model)}
    (run_dir / "config.json").write_text(json.dumps({"train": dataclasses.asdict(cfg), "params": params}, indent=2))
    print(f"[{run_dir.name}] device={device} params={params['total']:,}", flush=True)

    optimizer = make_optimizer(model, cfg, device)
    task = cfg.task()
    loader = DataLoader(
        StepBatches(task, cfg.batch_size, cfg.seed, cfg.steps),
        batch_size=None,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=cfg.num_workers > 0,
        prefetch_factor=4 if cfg.num_workers > 0 else None,
    )
    validate = Validator(cfg, device)

    log_file = (run_dir / "log.jsonl").open("a")

    def log(record: dict) -> None:
        log_file.write(json.dumps(record) + "\n")
        log_file.flush()

    model.train()
    start = time.time()
    window_loss, window_n = 0.0, 0
    for step, (tokens, loss_mask) in enumerate(loader):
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
            elapsed = time.time() - start
            record = {
                "step": done,
                "train_loss": train_loss,
                "lr": lr,
                "grad_norm": float(grad_norm),
                "elapsed_s": elapsed,
            }
            window_loss, window_n = 0.0, 0
            if done % cfg.eval_every == 0 or done == cfg.steps:
                record.update(validate(model))
            log(record)
            msg = " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items())
            print(f"[{run_dir.name}] {msg}", flush=True)

    log_file.close()
    torch.save(model.state_dict(), run_dir / "model.pt")

    results = evaluate_grid(model, task, device, cfg.final_eval_pairs)
    arrays = {}
    for key, (correct_a, correct_b) in results.items():
        arrays[f"{key.replace('/', '.')}.a"] = correct_a
        arrays[f"{key.replace('/', '.')}.b"] = correct_b
    np.savez_compressed(run_dir / "final_eval.npz", **arrays)
    summary = {
        "layers": cfg.layers,
        "seed": cfg.seed,
        "params": params,
        "train_time_s": time.time() - start,
        "results": {key: summarize(pair) for key, pair in results.items()},
    }
    (run_dir / "final_eval.json").write_text(json.dumps(summary, indent=2))
    print(f"[{run_dir.name}] done in {summary['train_time_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
