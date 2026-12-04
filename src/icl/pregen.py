"""Pre-generate the training stream for one (task settings, seed, batch size, steps).

All architectures trained with the same seed read the same file, so the data is generated once instead of once per
run, and training processes spend no CPU on data generation.

Example:
    python -m icl.pregen --task programs --seed 0 --data-file /workspace/data/programs_s0.npy --procs 8

The file holds uint8 tokens of shape (steps, batch_size, seq_len); the loss mask is recovered as ``tokens == ARROW``.
A ``.json`` file next to it records the settings, and training refuses a file whose settings differ from its own.
"""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from icl.train import TrainConfig, parse_args, stream_settings, train_rng


def _fill(args: tuple[str, list[str], int, int]) -> None:
    path, argv, lo, hi = args
    cfg = parse_args(argv)
    task = cfg.make_task()
    out = np.load(path, mmap_mode="r+")
    for step in range(lo, hi):
        out[step] = task.train_batch(train_rng(cfg.seed, step), cfg.batch_size).tokens
    out.flush()


def generate(cfg: TrainConfig, argv: list[str], procs: int) -> Path:
    if not cfg.data_file:
        raise SystemExit("--data-file is required")
    path = Path(cfg.data_file)
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists() and json.loads(meta_path.read_text()) == stream_settings(cfg):
        print(f"{path} already up to date")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    task = cfg.make_task()
    tmp = path.with_suffix(".tmp.npy")
    np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(cfg.steps, cfg.batch_size, task.seq_len))
    bounds = np.linspace(0, cfg.steps, procs * 4 + 1).astype(int)
    jobs = [(str(tmp), argv, int(lo), int(hi)) for lo, hi in zip(bounds[:-1], bounds[1:], strict=True) if hi > lo]
    with ProcessPoolExecutor(procs) as pool:
        for i, _ in enumerate(pool.map(_fill, jobs), 1):
            print(f"\r{path.name}: {i}/{len(jobs)} chunks", end="", flush=True)
    print()
    os.replace(tmp, path)
    meta_path.write_text(json.dumps(stream_settings(cfg), indent=2))
    return path


def main() -> None:
    argv = sys.argv[1:]
    procs = 8
    if "--procs" in argv:
        i = argv.index("--procs")
        procs = int(argv[i + 1])
        argv = argv[:i] + argv[i + 2 :]
    generate(parse_args(argv), argv, procs)


if __name__ == "__main__":
    main()
