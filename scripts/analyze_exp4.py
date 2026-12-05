"""Experiment 4 analysis: is the hybrid's advantage on hidden-command inference at least +2 points beyond its
advantage on executing the same programs with the command written explicitly?

Reads ``diagnostic.json`` (from ``scripts/diagnose.py``) in ``<runs>/<HYBRID>_s<seed>`` and ``<runs>/<BASE>_s<seed>``
for every seed that has both, and writes ``results.json`` and ``results.md`` to ``--out``, plus two figures:
``primary_by_seed.png`` (the primary statistic per seed against the threshold) and ``primary_curves.png`` (the
primary metric at every saved checkpoint, from ``diagnostic_curve.json``, with and without the ablated mixer).

For every metric and seed s (same training data for both models):
    delta_s = (hybrid_hidden - base_hidden) - (hybrid_explicit - base_explicit)
with a 95% t-interval over seeds.
Primary metric (see the protocol): same-answer group accuracy of the answer-matched blocks, averaged over the hard
patterns. Decision on the primary only:
    YES           if the interval's lower end is above +threshold
    NO            if the interval's upper end is below +threshold
    INCONCLUSIVE  otherwise

Example:
    python scripts/analyze_exp4.py runs/exp4 --out results/exp4_quartets --seeds 10 11 12 13 14 15 16 17
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from icl.blocks import HARD_PATTERNS, PATTERNS
from icl.plotting import MUTED, TEXT, plt, setup_axes, style
from icl.stats import mean_ci

MODES = ("hidden", "explicit")
Getter = Callable[[dict, str, str], float]


def _blocks(key: str, metric: str = "same_answer_group_acc") -> Getter:
    return lambda d, mode, abl: d["metrics"][abl]["blocks"][key][mode][metric]


def _composite(metric: str = "same_answer_group_acc") -> Getter:
    return lambda d, mode, abl: sum(_blocks(k, metric)(d, mode, abl) for k in HARD_PATTERNS) / len(HARD_PATTERNS)


METRICS: dict[str, tuple[Getter, str]] = {
    "primary": (
        _composite(),
        "blocks, hard patterns, same-answer group accuracy (mean of " + ", ".join(HARD_PATTERNS) + ")",
    ),
    "hard_block_acc": (_composite("block_acc"), "blocks, hard patterns, all 16 members correct"),
    "hard_item_acc": (_composite("item_acc"), "blocks, hard patterns, item accuracy"),
    **{f"blocks_{k}": (_blocks(k), f"blocks, pattern {k}, same-answer group accuracy") for k in PATTERNS},
    "quartets": (
        lambda d, mode, abl: d["metrics"][abl]["quartets"][mode]["same_answer_pair_acc"],
        "KEEP/SET quartets, same-answer pair accuracy",
    ),
    "quartets_complete": (
        lambda d, mode, abl: d["metrics"][abl]["quartets"][mode]["quartet_acc"],
        "KEEP/SET quartets, all four correct",
    ),
    "fourop": (
        lambda d, mode, abl: d["metrics"][abl]["fourop_V6_S8_D1"][mode]["paired_acc"],
        "matched four-operation pairs (6 vars, 8 statements, 1 demo)",
    ),
}


def load(runs: Path, arch: str, seed: int) -> dict | None:
    path = runs / f"{arch}_s{seed}" / "diagnostic.json"
    return json.loads(path.read_text()) if path.exists() else None


def decide(lo: float, hi: float, threshold: float) -> str:
    if lo > threshold:
        return "YES"
    if hi < threshold:
        return "NO"
    return "INCONCLUSIVE"


def interval(values: list[float], threshold: float | None = None) -> dict:
    mean, half = mean_ci(values)
    out = {"mean": mean, "lo": mean - half, "hi": mean + half, "n": len(values), "per_seed": values}
    if threshold is not None:
        out["decision"] = decide(out["lo"], out["hi"], threshold)
    return out


def ablation_name(d: dict, layer: int) -> str | None:
    names = [k for k in d["metrics"] if k.startswith(f"zero_L{layer}_")]
    return names[0] if names else None


def analyze(runs: Path, seeds: list[int], base: str, hybrid: str, threshold: float, layer: int) -> dict:
    loaded = [(s, load(runs, base, s), load(runs, hybrid, s)) for s in seeds]
    missing = [s for s, b, h in loaded if b is None or h is None]
    pairs = [(s, b, h) for s, b, h in loaded if b is not None and h is not None]
    if len(pairs) < 2:
        raise SystemExit(f"need at least 2 complete seed pairs, have {len(pairs)} (missing seeds {missing})")

    def did(get: Getter, b: dict, h: dict) -> float:
        return (get(h, "hidden", "full") - get(b, "hidden", "full")) - (
            get(h, "explicit", "full") - get(b, "explicit", "full")
        )

    metrics = {}
    for name, (get, desc) in METRICS.items():
        metrics[name] = {
            "description": desc,
            "did": interval([did(get, b, h) for _, b, h in pairs], threshold if name == "primary" else None),
            "levels": {
                f"{arch}_{mode}": interval([get(p[1 + i], mode, "full") for p in pairs])
                for i, arch in enumerate((base, hybrid))
                for mode in MODES
            },
            "hybrid_minus_base": {
                mode: interval([get(h, mode, "full") - get(b, mode, "full") for _, b, h in pairs]) for mode in MODES
            },
        }

    get = METRICS["primary"][0]
    per_seed = []
    for s, b, h in pairs:
        row = {"seed": s, "delta": did(get, b, h)}
        for arch, d in ((base, b), (hybrid, h)):
            for mode in MODES:
                row[f"{arch}_{mode}"] = get(d, mode, "full")
        per_seed.append(row)

    # Ablation: zero one layer's mixer at inference. Cost = full - ablated, on the primary metric and the quartets.
    ablation = {}
    for i, arch in enumerate((base, hybrid)):
        runs_ = [p[1 + i] for p in pairs]
        abl = ablation_name(runs_[0], layer)
        if abl is None:
            continue
        ablation[arch] = {"ablation": abl}
        for name in ("primary", "quartets"):
            g = METRICS[name][0]
            costs = {mode: [g(d, mode, "full") - g(d, mode, abl) for d in runs_] for mode in MODES}
            ablation[arch][name] = {
                "hidden_cost": interval(costs["hidden"]),
                "explicit_cost": interval(costs["explicit"]),
                "hidden_minus_explicit_cost": interval(
                    [a - c for a, c in zip(costs["hidden"], costs["explicit"], strict=True)]
                ),
            }

    first = pairs[0][1]
    return {
        "base": base,
        "hybrid": hybrid,
        "threshold": threshold,
        "seeds": [s for s, _, _ in pairs],
        "missing_seeds": missing,
        "per_seed": per_seed,
        "primary": metrics["primary"]["did"],
        "metrics": metrics,
        "ablation": ablation,
        "controls": first["controls"],
        "interpreter_check": first["interpreter_check"],
    }


def pct(x: float) -> str:
    return f"{100 * x:+.2f}"


def fmt(iv: dict, signed: bool = True) -> str:
    if signed:
        return f"{pct(iv['mean'])} pp [{pct(iv['lo'])}, {pct(iv['hi'])}]"
    return f"{100 * iv['mean']:.1f}% [{100 * iv['lo']:.1f}, {100 * iv['hi']:.1f}]"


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
        f"{r['metrics']['primary']['description']}.",
        "",
        f"(hybrid - pure GDN) on hidden minus (hybrid - pure GDN) on explicit: **{fmt(p)}**; "
        f"threshold +{100 * r['threshold']:.0f} pp: **{p['decision']}**.",
        "",
        f"| seed | {b} hidden | {b} explicit | {h} hidden | {h} explicit | delta (pp) |",
        "|---|---|---|---|---|---|",
    ]
    for row in r["per_seed"]:
        lines.append(
            f"| {row['seed']} | {row[f'{b}_hidden']:.4f} | {row[f'{b}_explicit']:.4f} | "
            f"{row[f'{h}_hidden']:.4f} | {row[f'{h}_explicit']:.4f} | {pct(row['delta'])} |"
        )
    lines += [
        "",
        "## All metrics (95% t-intervals over seeds)",
        "",
        f"| metric | {b} hidden | {b} explicit | {h} hidden | {h} explicit | difference of differences |",
        "|---|---|---|---|---|---|",
    ]
    for m in r["metrics"].values():
        lv = m["levels"]
        lines.append(
            f"| {m['description']} | {fmt(lv[f'{b}_hidden'], False)} | {fmt(lv[f'{b}_explicit'], False)} | "
            f"{fmt(lv[f'{h}_hidden'], False)} | {fmt(lv[f'{h}_explicit'], False)} | {fmt(m['did'])} |"
        )
    lines += ["", "## Ablation (zero one mixer at inference; cost = full - ablated)", ""]
    lines += [
        "| model | ablation | metric | hidden cost | explicit cost | hidden - explicit |",
        "|---|---|---|---|---|---|",
    ]
    for arch, a in r["ablation"].items():
        for name in ("primary", "quartets"):
            c = a[name]
            lines.append(
                f"| {arch} | {a['ablation']} | {name} | {fmt(c['hidden_cost'])} | {fmt(c['explicit_cost'])} | "
                f"{fmt(c['hidden_minus_explicit_cost'])} |"
            )
    checked = sum(v["prompts_checked"] for v in r["interpreter_check"].values())
    lines += [
        "",
        "## Controls (readers that see only part of the demonstration, on the same prompts)",
        "",
        f"Independent interpreter: {checked} prompts verified.",
        "",
        "| prompt set | answer only | body only |",
        "|---|---|---|",
    ]
    for name, c in r["controls"].items():
        key = "same_answer_pair_acc" if name == "quartets" else "same_answer_group_acc"
        lines.append(f"| {name} | {c['answer_only'][key]:.3f} | {c['body_only'][key]:.3f} |")
    return "\n".join(lines) + "\n"


def plot_by_seed(r: dict, out: Path) -> None:
    """Each seed's difference of differences on the primary metric, with the mean, its interval and the threshold."""
    rows = sorted(r["per_seed"], key=lambda row: row["delta"])
    p = r["primary"]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(rows) + 1.8))
    setup_axes(ax)
    ax.grid(False, axis="y")
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.axvline(100 * r["threshold"], color=TEXT, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(
        100 * r["threshold"],
        len(rows) + 0.6,
        f" threshold +{100 * r['threshold']:.0f} pp",
        color=TEXT,
        fontsize=8,
        va="bottom",
    )
    color = style(r["hybrid"])[0]
    ax.scatter(
        [100 * row["delta"] for row in rows],
        range(len(rows)),
        s=36,
        color=color,
        zorder=3,
        edgecolors="white",
        linewidths=1.5,
    )
    y = -1.4
    ax.errorbar(
        100 * p["mean"],
        y,
        xerr=[[100 * (p["mean"] - p["lo"])], [100 * (p["hi"] - p["mean"])]],
        fmt="D",
        color=TEXT,
        markersize=7,
        capsize=4,
        linewidth=2,
    )
    ax.annotate(
        f"mean {100 * p['mean']:+.1f} pp [{100 * p['lo']:+.1f}, {100 * p['hi']:+.1f}]: {p['decision']}",
        (100 * p["mean"], y),
        xytext=(0, -12),
        textcoords="offset points",
        ha="center",
        va="top",
        color=TEXT,
        fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )
    ax.set_yticks([*range(len(rows)), y], [f"seed {row['seed']}" for row in rows] + ["mean, 95% CI"], fontsize=8)
    ax.set_ylim(y - 1.6, len(rows) + 1.2)
    ax.set_xlabel(f"({r['hybrid']} − {r['base']}) hidden − ({r['hybrid']} − {r['base']}) explicit  [pp]", color=TEXT)
    ax.set_title(
        "Hybrid advantage on hidden-command inference beyond explicit execution\n"
        "(answer-matched blocks, hard patterns, same-answer group accuracy)",
        color=TEXT,
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def curve_metric(row: dict, ablation: str) -> dict[str, float]:
    blocks = row[ablation]
    return {mode: float(np.mean([blocks[k][mode]["same_answer_group_acc"] for k in HARD_PATTERNS])) for mode in MODES}


def plot_curves(runs: Path, seeds: list[int], base: str, hybrid: str, layer: int, out: Path) -> bool:
    """Primary metric at every checkpoint (mean over seeds, 95% band): full models, and with layer ``layer`` zeroed."""
    curves: dict[str, list[list[dict]]] = {base: [], hybrid: []}
    for arch in curves:
        for s in seeds:
            path = runs / f"{arch}_s{s}" / "diagnostic_curve.json"
            if path.exists():
                curves[arch].append(json.loads(path.read_text()))
    if not all(curves.values()):
        return False
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    titles = (
        "full model",
        f"layer-{layer} mixer zeroed at inference\n({hybrid}: attention; {base}: GDN at the same depth)",
    )
    for ax, title, ablated in zip(axes, titles, (False, True), strict=True):
        setup_axes(ax)
        for arch in (base, hybrid):
            color, _, name = style(arch)
            runs_ = curves[arch]
            abl = next(k for k in runs_[0][0] if k.startswith(f"zero_L{layer}_")) if ablated else "full"
            steps = [row["step"] for row in runs_[0]]
            for mode, dash in (("hidden", "-"), ("explicit", (0, (4, 2)))):
                vals = np.array([[curve_metric(row, abl)[mode] for row in run] for run in runs_])
                ci = [mean_ci(list(vals[:, j])) for j in range(len(steps))]
                mean = np.array([m for m, _ in ci])
                half = np.array([h for _, h in ci])
                ax.plot(steps, mean, color=color, linewidth=2, linestyle=dash, label=f"{name}, {mode}")
                ax.fill_between(
                    steps, np.clip(mean - half, 0, 1), np.clip(mean + half, 0, 1), color=color, alpha=0.15, linewidth=0
                )
        ax.set_title(title, color=TEXT, fontsize=10)
        ax.set_xlabel("training step", color=TEXT)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("same-answer group accuracy\n(mean of hard patterns)", color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    n = min(len(v) for v in curves.values())
    fig.suptitle(
        f"Hard-pattern blocks during training ({n} seeds per architecture; 250 blocks per pattern per checkpoint)",
        color=TEXT,
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return True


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
    plot_by_seed(r, args.out / "primary_by_seed.png")
    plot_curves(args.runs, r["seeds"], args.base, args.hybrid, args.ablate_layer, args.out / "primary_curves.png")
    print(markdown(r))


if __name__ == "__main__":
    main()
