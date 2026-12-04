"""Run a grid of (architecture, seed) training runs, several at a time on one GPU.

Small models leave most of the GPU idle, so running several processes at once is the main speedup.
Finished runs (those with final_eval.json) are skipped, so the script can be re-run after a crash.
Any argument not listed below is passed through to ``python -m icl.train``; ``{seed}`` in it is replaced by the run's
seed, so each seed can read its own pre-generated data file.

Example:
    python scripts/run_grid.py --out-dir runs/exp2 --parallel 6 -- --task programs \
        --data-file /workspace/data/programs_s{seed}.npy
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_ARCHS = ["GGGG", "AGGG", "GAGG", "GGAG", "GGGA", "AAAA"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archs", nargs="+", default=DEFAULT_ARCHS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--out-dir", default="runs/main")
    args, train_args = parser.parse_known_args()
    if train_args and train_args[0] == "--":
        train_args = train_args[1:]

    out = Path(args.out_dir)
    pending = []
    for seed in args.seeds:
        for arch in args.archs:
            run_dir = out / f"{arch}_s{seed}"
            if (run_dir / "final_eval.json").exists():
                print(f"skip {run_dir.name} (done)")
                continue
            pending.append((arch, seed, run_dir))

    running: list[tuple[str, subprocess.Popen]] = []
    failed: list[str] = []
    total = len(pending)
    while pending or running:
        while pending and len(running) < args.parallel:
            arch, seed, run_dir = pending.pop(0)
            run_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable, "-m", "icl.train",
                "--layers", arch, "--seed", str(seed), "--out-dir", str(out),
                *(a.replace("{seed}", str(seed)) for a in train_args),
            ]  # fmt: skip
            log = (run_dir / "stdout.log").open("w")
            # One CPU thread per run: idle OpenMP threads spinning across many runs starve the CPU quota.
            env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            running.append((run_dir.name, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)))
            print(f"start {run_dir.name}", flush=True)
        time.sleep(5)
        still = []
        for name, proc in running:
            code = proc.poll()
            if code is None:
                still.append((name, proc))
            elif code == 0:
                print(f"done  {name}", flush=True)
            else:
                print(f"FAIL  {name} (exit {code}); see {out / name / 'stdout.log'}", flush=True)
                failed.append(name)
        running = still

    print(f"{total - len(failed)}/{total} runs finished")
    if failed:
        sys.exit(f"failed runs: {', '.join(failed)}")


if __name__ == "__main__":
    main()
