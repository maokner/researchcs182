"""Measure aggregate training throughput with K runs sharing one GPU, to choose run_grid's --parallel.

Launches K copies of the real training command (writing to a scratch directory), lets them run for --seconds,
then reads each run's log and reports steps per second per run and in total.

Example:
    python scripts/bench_concurrency.py --k 4 6 8 --seconds 180 -- --task programs --num-workers 0 \
        --data-file /workspace/data/programs_s90.npy
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def rate(log: Path) -> tuple[int, float]:
    """(steps, seconds) between the first and last logged record, skipping start-up and compilation."""
    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    if len(rows) < 3:
        return 0, 0.0
    return rows[-1]["step"] - rows[1]["step"], rows[-1]["elapsed_s"] - rows[1]["elapsed_s"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--k", type=int, nargs="+", default=[4, 6, 8])
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--layers", default="GAGG")
    args, train_args = parser.parse_known_args()
    if train_args and train_args[0] == "--":
        train_args = train_args[1:]
    results = {}
    for k in args.k:
        out = Path(tempfile.mkdtemp(prefix=f"bench{k}_"))
        env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        procs = [
            subprocess.Popen(
                [sys.executable, "-m", "icl.train", "--layers", args.layers, "--out-dir", str(out),
                 "--run-name", f"r{i}", "--eval-every", "100000", "--log-every", "50", *train_args],
                stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, env=env,
            )
            for i in range(k)
        ]  # fmt: skip
        time.sleep(args.seconds)
        for p in procs:
            p.kill()
        for p in procs:
            p.wait()
        per_run = [s / t for s, t in (rate(out / f"r{i}" / "log.jsonl") for i in range(k)) if t > 0]
        results[k] = {"per_run_steps_s": sum(per_run) / max(1, len(per_run)), "total_steps_s": sum(per_run)}
        print(f"k={k}: {results[k]['per_run_steps_s']:.2f} steps/s per run, {results[k]['total_steps_s']:.2f} total")
        shutil.rmtree(out, ignore_errors=True)
    print(json.dumps(results))


if __name__ == "__main__":
    main()
