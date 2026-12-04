"""Experiment 4 analysis: is the hybrid's advantage on hidden-command inference at least +2 points beyond its
advantage on executing the same programs with the command written explicitly?

Reads ``diagnostic.json`` from ``<runs>/<HYBRID>_s<seed>`` and ``<runs>/<BASE>_s<seed>`` for every seed that has
both, and writes ``results.json`` and ``results.md`` to ``--out``.

Primary statistic, per seed s (same training data for both models):
    delta_s = (hybrid_hidden - base_hidden) - (hybrid_explicit - base_explicit)
on same-answer, opposite-meaning pair accuracy, with a 95% t-interval over seeds.
Decision (pre-registered in results/exp4_quartets/PROTOCOL.md):
    YES           if the interval's lower end is above +threshold
    NO            if the interval's upper end is below +threshold
    INCONCLUSIVE  otherwise

Example:
    python scripts/analyze_exp4.py runs/exp4 --out results/exp4_quartets --seeds 10 11 12 13 14 15 16 17
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from icl.stats import mean_ci

PRIMARY = "same_answer_pair_acc"
SECONDARY = ("quartet_acc", "same_body_pair_acc", "item_acc")


def load(runs: Path, arch: str, seed: int) -> dict | None:
    path = runs / f"{arch}_s{seed}" / "diagnostic.json"
    return json.loads(path.read_text()) if path.exists() else None


def quartet(d: dict, metric: str, mode: str, ablation: str = "full") -> float:
    return d["metrics"][ablation]["quartets"][mode][metric]


def fourop(d: dict, mode: str, ablation: str = "full") -> float:
    return d["metrics"][ablation]["fourop_V6_S8_D1"][mode]["paired_acc"]


def interval(values: list[float], threshold: float | None = None) -> dict:
    mean, half = mean_ci(values)
    out = {"mean": mean, "lo": mean - half, "hi": mean + half, "n": len(values), "per_seed": values}
    if threshold is not None:
        out["decision"] = decide(out["lo"], out["hi"], threshold)
    return out


def decide(lo: float, hi: float, threshold: float) -> str:
    if lo > threshold:
        return "YES"
    if hi < threshold:
        return "NO"
    return "INCONCLUSIVE"


def did(base: dict, hyb: dict, get) -> float:
    """(hybrid - base) on hidden minus (hybrid - base) on explicit."""
    return (get(hyb, "hidden") - get(base, "hidden")) - (get(hyb, "explicit") - get(base, "explicit"))


def side(pairs: list[tuple[int, dict, dict]], pos: int) -> list[dict]:
    """The base (pos 0) or hybrid (pos 1) run of every seed pair."""
    return [p[1 + pos] for p in pairs]


def ablation_name(d: dict, layer: int) -> str | None:
    names = [k for k in d["metrics"] if k.startswith(f"zero_L{layer}_")]
    return names[0] if names else None


def analyze(runs: Path, seeds: list[int], base: str, hybrid: str, threshold: float, layer: int) -> dict:
    pairs = [(s, load(runs, base, s), load(runs, hybrid, s)) for s in seeds]
    missing = [s for s, b, h in pairs if b is None or h is None]
    pairs = [(s, b, h) for s, b, h in pairs if b is not None and h is not None]
    if len(pairs) < 2:
        raise SystemExit(f"need at least 2 complete seed pairs, have {len(pairs)} (missing seeds {missing})")
    used = [s for s, _, _ in pairs]

    per_seed = []
    for s, b, h in pairs:
        row = {"seed": s}
        for arch, d in ((base, b), (hybrid, h)):
            for mode in ("hidden", "explicit"):
                row[f"{arch}_{mode}"] = quartet(d, PRIMARY, mode)
        row["delta"] = did(b, h, lambda d, m: quartet(d, PRIMARY, m))
        per_seed.append(row)

    out = {
        "base": base,
        "hybrid": hybrid,
        "threshold": threshold,
        "seeds": used,
        "missing_seeds": missing,
        "per_seed": per_seed,
        "primary": interval([r["delta"] for r in per_seed], threshold),
        "levels": {
            f"{arch}_{mode}": interval([quartet(d, PRIMARY, mode) for d in side(pairs, i)])
            for i, arch in enumerate((base, hybrid))
            for mode in ("hidden", "explicit")
        },
        "hybrid_minus_base": {
            mode: interval([quartet(h, PRIMARY, mode) - quartet(b, PRIMARY, mode) for _, b, h in pairs])
            for mode in ("hidden", "explicit")
        },
        "secondary": {
            m: interval([did(b, h, lambda d, mode, m=m: quartet(d, m, mode)) for _, b, h in pairs], threshold)
            for m in SECONDARY
        },
        "fourop_matched": {
            "did": interval([did(b, h, fourop) for _, b, h in pairs]),
            **{
                f"{arch}_{mode}": interval([fourop(d, mode) for d in side(pairs, i)])
                for i, arch in enumerate((base, hybrid))
                for mode in ("hidden", "explicit")
            },
        },
    }

    # Ablation: zero one layer's mixer output at inference. Cost = full - ablated.
    abl = {}
    for pos, arch in enumerate((base, hybrid)):
        runs_ = side(pairs, pos)
        name = ablation_name(runs_[0], layer)
        if name is None:
            continue
        costs = {
            mode: [quartet(d, PRIMARY, mode) - quartet(d, PRIMARY, mode, name) for d in runs_]
            for mode in ("hidden", "explicit")
        }
        abl[arch] = {
            "ablation": name,
            "hidden_cost": interval(costs["hidden"]),
            "explicit_cost": interval(costs["explicit"]),
            "hidden_minus_explicit_cost": interval(
                [hc - ec for hc, ec in zip(costs["hidden"], costs["explicit"], strict=True)]
            ),
        }
    out["ablation"] = abl
    out["controls"] = pairs[0][1]["controls"]
    out["interpreter_check"] = pairs[0][1]["interpreter_check"]
    return out


def pct(x: float) -> str:
    return f"{100 * x:+.2f}"


def fmt(iv: dict, signed: bool = True) -> str:
    if signed:
        return f"{pct(iv['mean'])} pp [{pct(iv['lo'])}, {pct(iv['hi'])}]"
    return f"{100 * iv['mean']:.2f}% [{100 * iv['lo']:.2f}, {100 * iv['hi']:.2f}]"


def markdown(r: dict) -> str:
    b, h, p = r["base"], r["hybrid"], r["primary"]
    lines = [
        "# Experiment 4 results",
        "",
        f"Seeds: {', '.join(map(str, r['seeds']))} ({p['n']} matched pairs)."
        + (f" Missing: {r['missing_seeds']}." if r["missing_seeds"] else ""),
        "",
        "## Primary",
        "",
        f"(hybrid - pure GDN) on hidden minus (hybrid - pure GDN) on explicit, same-answer pair accuracy: "
        f"**{fmt(p)}**, threshold +{100 * r['threshold']:.0f} pp: **{p['decision']}**.",
        "",
        f"| seed | {b} hidden | {b} explicit | {h} hidden | {h} explicit | delta (pp) |",
        "|---|---|---|---|---|---|",
    ]
    for row in r["per_seed"]:
        lines.append(
            f"| {row['seed']} | {row[f'{b}_hidden']:.4f} | {row[f'{b}_explicit']:.4f} | "
            f"{row[f'{h}_hidden']:.4f} | {row[f'{h}_explicit']:.4f} | {pct(row['delta'])} |"
        )
    lines += ["", "## Levels (95% t-intervals over seeds)", "", "| model | condition | same-answer pair acc |"]
    lines.append("|---|---|---|")
    for key, iv in r["levels"].items():
        arch, mode = key.rsplit("_", 1)
        lines.append(f"| {arch} | {mode} | {fmt(iv, signed=False)} |")
    lines += ["", "## Secondary", "", "| statistic | estimate |", "|---|---|"]
    for mode, iv in r["hybrid_minus_base"].items():
        lines.append(f"| hybrid - GDN, {mode} only | {fmt(iv)} |")
    for m, iv in r["secondary"].items():
        lines.append(f"| difference of differences, {m} | {fmt(iv)} ({iv['decision']} vs threshold) |")
    lines.append(
        f"| difference of differences, matched four-operation pairs (V6 S8 D1) | {fmt(r['fourop_matched']['did'])} |"
    )
    for arch, a in r["ablation"].items():
        lines.append(f"| {arch}: cost of {a['ablation']} on hidden | {fmt(a['hidden_cost'])} |")
        lines.append(f"| {arch}: cost of {a['ablation']} on explicit | {fmt(a['explicit_cost'])} |")
        lines.append(f"| {arch}: hidden cost minus explicit cost | {fmt(a['hidden_minus_explicit_cost'])} |")
    c = r["controls"]
    lines += [
        "",
        "## Controls (same prompts)",
        "",
        f"Interpreter check: {r['interpreter_check']['prompts_checked']} prompts verified.",
        "",
        "| reader | same-answer pair acc | quartet acc |",
        "|---|---|---|",
    ]
    for name, m in c.items():
        lines.append(f"| {name} | {m['same_answer_pair_acc']:.3f} | {m['quartet_acc']:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--base", default="GGGG")
    parser.add_argument("--hybrid", default="GAGG")
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument("--ablate-layer", type=int, default=1)
    args = parser.parse_args()
    r = analyze(args.runs, args.seeds, args.base, args.hybrid, args.threshold, args.ablate_layer)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(r, indent=2))
    (args.out / "results.md").write_text(markdown(r))
    print(markdown(r))


if __name__ == "__main__":
    main()
