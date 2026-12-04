#!/usr/bin/env bash
# Experiment 4 on one rented GPU. Run from the repository root on the pod, one stage at a time:
#   setup | pregen-pilot | bench | pilot | diagnose-pilot | pregen-confirm | confirm | diagnose-confirm | manifest
# Data goes to $DATA (default /workspace/data); runs go to runs/exp4_pilot and runs/exp4.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
DATA="${DATA:-/workspace/data}"
PILOT_SEEDS="${PILOT_SEEDS:-90 91}"
CONFIRM_SEEDS="${CONFIRM_SEEDS:-10 11 12 13 14 15 16 17}"
PARALLEL="${PARALLEL:-8}"
PROCS="${PROCS:-8}"
TRAIN_ARGS=(--task programs --num-workers 0 --save-every 1000 --resume 1 --data-file "$DATA/programs_s{seed}.npy")

pregen() {
  for s in "$@"; do
    uv run python -m icl.pregen --task programs --seed "$s" --data-file "$DATA/programs_s$s.npy" --procs "$PROCS"
  done
  (cd "$DATA" && sha256sum programs_s*.npy > SHA256SUMS)
}

case "${1:-}" in
  setup)
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    uv sync
    nvidia-smi
    # CUDA MPS lets several small processes share the GPU without time-slicing whole contexts.
    nvidia-cuda-mps-control -d && echo "MPS started" || echo "MPS unavailable; continuing without it"
    uv run pytest -q
    ;;
  pregen-pilot) pregen $PILOT_SEEDS ;;
  pregen-confirm) pregen $CONFIRM_SEEDS ;;
  bench)
    set -- $PILOT_SEEDS
    uv run python scripts/bench_concurrency.py --k 4 6 8 --seconds 240 -- "${TRAIN_ARGS[@]/\{seed\}/$1}" --seed "$1"
    ;;
  pilot)
    uv run python scripts/run_grid.py --out-dir runs/exp4_pilot --archs GGGG GAGG --seeds $PILOT_SEEDS \
      --parallel "$PARALLEL" -- "${TRAIN_ARGS[@]}"
    ;;
  diagnose-pilot)
    uv run python scripts/diagnose.py runs/exp4_pilot/*_s* --ablate-layers 1 --curves
    ;;
  confirm)
    uv run python scripts/run_grid.py --out-dir runs/exp4 --archs GGGG GAGG --seeds $CONFIRM_SEEDS \
      --parallel "$PARALLEL" -- "${TRAIN_ARGS[@]}"
    ;;
  diagnose-confirm)
    uv run python scripts/diagnose.py runs/exp4/*_s* --ablate-layers 1 --curves
    ;;
  manifest)
    find runs/exp4_pilot runs/exp4 -type f -print0 | sort -z | xargs -0 sha256sum > runs/MANIFEST.sha256
    ;;
  *) echo "usage: $0 setup|pregen-pilot|bench|pilot|diagnose-pilot|pregen-confirm|confirm|diagnose-confirm|manifest"; exit 2 ;;
esac
