"""Aggregate runs into figures and a results table.

Example:
    python scripts/analyze.py runs/exp2 --out results/exp2

Training curves come from every run's log.jsonl, including runs stopped early.
Final-evaluation figures use runs that finished (final_eval.json).
Error bars and bands are 95% t-intervals over training seeds.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Fixed categorical order (validated palette); color follows the architecture, never its rank.
ARCH_STYLE = {
    "GGGG": ("#257de0", "o", "pure GDN"),
    "AGGG": ("#f47230", "s", "attn @ layer 0"),
    "GAGG": ("#00b894", "^", "attn @ layer 1"),
    "GGAG": ("#f2a600", "D", "attn @ layer 2"),
    "GGGA": ("#ee7fac", "v", "attn @ layer 3"),
    "AAAA": ("#008a17", "P", "pure attention (reference)"),
}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
AXIS_LABEL = {
    "D": "demonstrations",
    "K": "made-up commands per prompt",
    "V": "variables per program",
    "S": "body statements per program",
}

# 97.5% quantile of Student's t for small df; beyond 10 the normal value is close enough.
T975 = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def style(arch: str) -> tuple[str, str, str]:
    return ARCH_STYLE.get(arch, ("#6b6b6b", "x", arch))


def mean_ci(values) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), 0.0
    return float(v.mean()), float(T975.get(len(v) - 1, 1.96) * v.std(ddof=1) / np.sqrt(len(v)))


def ordered(archs) -> list[str]:
    return [a for a in ARCH_STYLE if a in archs] + sorted(a for a in archs if a not in ARCH_STYLE)


def parse_key(key: str) -> dict:
    mode, *parts = key.split("/")
    cond = {"direct": mode == "direct"}
    for part in parts:
        m = re.fullmatch(r"([A-Z])(\d+)", part)
        cond[m.group(1)] = int(m.group(2))
    return cond


def load(runs_dir: Path) -> tuple[dict, dict]:
    finals: dict[str, list[dict]] = defaultdict(list)
    logs: dict[str, list[list[dict]]] = defaultdict(list)
    for log_path in sorted(runs_dir.glob("*/log.jsonl")):
        records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
        config = json.loads((log_path.parent / "config.json").read_text())
        arch = config["train"]["layers"]
        if records:
            logs[arch].append(records)
        final = log_path.parent / "final_eval.json"
        if final.exists():
            summary = json.loads(final.read_text())
            for key, res in summary["results"].items():
                res.setdefault("cond", parse_key(key))
            finals[arch].append(summary)
    if not logs:
        raise SystemExit(f"no runs under {runs_dir}")
    return finals, logs


def setup_axes(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)


def figure_legend(fig, ax, rows_rect_bottom: float, ncol: int = 6) -> None:
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(ncol, len(labels)), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, rows_rect_bottom, 1, 0.93))


def sweep_groups(finals: dict, axis: str, direct: bool) -> list[tuple[dict, list[int]]]:
    """Groups of conditions that vary only ``axis``: (fixed values of the other axes, sorted axis values)."""
    any_run = next(iter(finals.values()))[0]
    groups: dict[tuple, set] = defaultdict(set)
    for res in any_run["results"].values():
        cond = res["cond"]
        if cond["direct"] != direct:
            continue
        fixed = tuple(sorted((k, v) for k, v in cond.items() if k not in (axis, "direct")))
        groups[fixed].add(cond[axis])
    return [(dict(fixed), sorted(vals)) for fixed, vals in groups.items() if len(vals) >= 2]


def lookup(run: dict, cond: dict) -> float:
    for res in run["results"].values():
        if res["cond"] == cond:
            return res["paired_acc"]
    raise KeyError(cond)


def plot_sweep(finals: dict, axis: str, direct: bool, out: Path) -> bool:
    groups = sweep_groups(finals, axis, direct)
    if not groups:
        return False
    groups = groups[:4]
    width = max(7.5, 3.8 * len(groups) + 0.6)
    fig, axes = plt.subplots(1, len(groups), figsize=(width, 4.4), sharey=True, squeeze=False)
    for ax, (fixed, values) in zip(axes[0], groups, strict=True):
        setup_axes(ax)
        for arch in ordered(finals):
            color, marker, label = style(arch)
            stats = [mean_ci([lookup(r, {"direct": direct, **fixed, axis: x}) for r in finals[arch]]) for x in values]
            mean = np.array([s[0] for s in stats])
            half = np.array([s[1] for s in stats])
            ax.plot(values, mean, color=color, marker=marker, markersize=7, linewidth=2, label=label)
            ax.fill_between(values, mean - half, mean + half, color=color, alpha=0.15, linewidth=0)
        ax.set_title(", ".join(f"{k}={v}" for k, v in fixed.items()), color=TEXT, fontsize=10)
        ax.set_xlabel(AXIS_LABEL.get(axis, axis), color=TEXT)
        ax.set_xticks(values)
        ax.set_ylim(-0.02, 1.02)
    axes[0][0].set_ylabel("paired accuracy", color=TEXT)
    kind = "control: command stated directly" if direct else "command learned from examples"
    fig.suptitle(f"Paired accuracy vs {AXIS_LABEL.get(axis, axis)}\n{kind}", color=TEXT, fontsize=12)
    ncol = 3 if width < 10 else 6
    figure_legend(fig, axes[0][0], 0.16 if ncol == 3 else 0.1, ncol=ncol)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)
    return True


def plot_training(logs: dict, out: Path) -> None:
    quick = sorted({k for runs in logs.values() for run in runs for r in run for k in r if k.startswith("paired_")})
    panels = [("train_loss", "training loss"), ("val_loss", "validation loss")]
    panels += [(k, k.replace("paired_", "paired acc ").replace("_", " ")) for k in quick]
    cols = 3
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.3 * rows), squeeze=False)
    for ax in axes.flat[len(panels) :]:
        ax.axis("off")
    for ax, (field, label) in zip(axes.flat, panels, strict=False):
        setup_axes(ax)
        for arch in ordered(logs):
            color, _, name = style(arch)
            curves = [[(r["step"], r[field]) for r in run if field in r] for run in logs[arch]]
            n = min(len(c) for c in curves)
            if n == 0:
                continue
            steps = [p[0] for p in curves[0][:n]]
            values = np.array([[p[1] for p in c[:n]] for c in curves]).mean(0)
            ax.plot(steps, values, color=color, linewidth=2, label=name)
        ax.set_title(label, color=TEXT, fontsize=10)
        ax.set_xlabel("step", color=TEXT)
        if "loss" in field:
            ax.set_yscale("log")
        else:
            ax.set_ylim(-0.02, 1.02)
    seeds = {arch: len(runs) for arch, runs in logs.items()}
    fig.suptitle(f"Training curves (mean over seeds; runs per arch: {max(seeds.values())})", color=TEXT, fontsize=12)
    figure_legend(fig, axes.flat[0], 0.06)
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def score(run: dict, direct: bool) -> float:
    """Mean paired accuracy over every evaluated condition with at least one demonstration."""
    vals = [r["paired_acc"] for r in run["results"].values() if r["cond"]["direct"] == direct and r["cond"]["D"] >= 1]
    return float(np.mean(vals))


def by_seed(finals: dict, arch: str) -> dict[int, dict]:
    return {run["seed"]: run for run in finals[arch]}


def gaps(finals: dict, base: str = "GGGG") -> dict[str, dict[str, list[float]]]:
    """Per-seed differences (hybrid minus pure GDN, same seed = same training data), learned vs stated command."""
    base_runs = by_seed(finals, base)
    out = {}
    for arch in ordered(finals):
        if arch in (base, "AAAA"):
            continue
        runs = by_seed(finals, arch)
        seeds = sorted(set(runs) & set(base_runs))
        out[arch] = {
            mode: [score(runs[s], direct) - score(base_runs[s], direct) for s in seeds]
            for mode, direct in (("learned", False), ("stated", True))
        }
    return out


MODE_STYLE = {"learned": (TEXT, "o", "full"), "stated": (MUTED, "s", "none")}


def plot_placement(finals: dict, out: Path) -> None:
    archs = [a for a in ("GGGG", "AGGG", "GAGG", "GGAG", "GGGA") if a in finals]
    labels = {"GGGG": "none\n(pure GDN)", "AGGG": "layer 0", "GAGG": "layer 1", "GGAG": "layer 2", "GGGA": "layer 3"}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    setup_axes(ax)
    for offset, (mode, direct) in zip((-0.08, 0.08), (("learned", False), ("stated", True)), strict=True):
        color, marker, fill = MODE_STYLE[mode]
        stats = [mean_ci([score(r, direct) for r in finals[a]]) for a in archs]
        ax.errorbar(
            np.arange(len(archs)) + offset, [s[0] for s in stats], yerr=[s[1] for s in stats], fmt=marker,
            color=color, markerfacecolor=color if fill == "full" else "white", markersize=8, capsize=3, linewidth=2,
            label="command learned from examples" if mode == "learned" else "command stated directly (control)",
        )  # fmt: skip
    ax.set_xticks(range(len(archs)), [labels[a] for a in archs])
    ax.set_xlabel("position of the single attention layer", color=TEXT)
    ax.set_ylabel("paired accuracy\n(mean over conditions, D ≥ 1)", color=TEXT)
    ax.set_title("Does attention placement matter?", color=TEXT, fontsize=12)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def plot_gaps(finals: dict, out: Path) -> None:
    g = gaps(finals)
    if not g:
        return
    archs = list(g)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    setup_axes(ax)
    ax.axhline(0, color=MUTED, linewidth=1)
    for offset, mode in zip((-0.08, 0.08), ("learned", "stated"), strict=True):
        color, marker, fill = MODE_STYLE[mode]
        stats = [mean_ci(g[a][mode]) for a in archs]
        ax.errorbar(
            np.arange(len(archs)) + offset, [s[0] for s in stats], yerr=[s[1] for s in stats], fmt=marker,
            color=color, markerfacecolor=color if fill == "full" else "white", markersize=8, capsize=3, linewidth=2,
            label="command learned from examples" if mode == "learned" else "command stated directly (control)",
        )  # fmt: skip
    ax.set_xticks(range(len(archs)), [style(a)[2] for a in archs])
    ax.set_ylabel("hybrid − pure GDN\n(paired accuracy, same seed)", color=TEXT)
    ax.set_title("Does one attention layer help?", color=TEXT, fontsize=12)
    ax.legend(loc="best", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def key_questions_text(finals: dict) -> str:
    lines = ["", "## Key questions", ""]
    lines.append("Scores are mean paired accuracy over all evaluated conditions with at least one demonstration.")
    lines.append("Differences are per seed (same seed = same training data), mean ± 95% CI over seeds.")
    lines.append("")
    lines.append("| model | learned | stated (control) | learned − pure GDN | stated − pure GDN |")
    lines.append("|---|---|---|---|---|")
    g = gaps(finals)
    for arch in ordered(finals):
        learned = mean_ci([score(r, False) for r in finals[arch]])
        stated = mean_ci([score(r, True) for r in finals[arch]])
        if arch in g:
            dl, ds = mean_ci(g[arch]["learned"]), mean_ci(g[arch]["stated"])
            diff = f"{dl[0]:+.3f} ± {dl[1]:.3f} | {ds[0]:+.3f} ± {ds[1]:.3f}"
        else:
            diff = "- | -"
        lines.append(
            f"| {style(arch)[2]} | {learned[0]:.3f} ± {learned[1]:.3f} | {stated[0]:.3f} ± {stated[1]:.3f} | {diff} |"
        )
    return "\n".join(lines) + "\n"


def write_table(finals: dict, logs: dict, out: Path) -> None:
    lines = ["# Results", ""]
    if finals:
        archs = ordered(finals)
        any_run = next(iter(finals.values()))[0]
        lines += ["Paired accuracy, mean ± 95% CI over seeds, per evaluation condition.", ""]
        lines.append("| condition | " + " | ".join(style(a)[2] for a in archs) + " |")
        lines.append("|---|" + "---|" * len(archs))
        for key, res in any_run["results"].items():
            cells = []
            for arch in archs:
                m, h = mean_ci([lookup(r, res["cond"]) for r in finals[arch]])
                cells.append(f"{m:.3f} ± {h:.3f}")
            lines.append(f"| {key} | " + " | ".join(cells) + " |")
        lines.append("")
    lines += ["## Runs", "", "| arch | runs | last step | finished |", "|---|---|---|---|"]
    for arch in ordered(logs):
        last = ", ".join(str(run[-1]["step"]) for run in logs[arch])
        lines.append(f"| {style(arch)[2]} | {len(logs[arch])} | {last} | {len(finals.get(arch, []))} |")
    out.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="default: <runs_dir>/analysis")
    parser.add_argument(
        "--copy-logs", action="store_true", help="also copy each run's config, log and evaluation files into --out"
    )
    args = parser.parse_args()
    finals, logs = load(args.runs_dir)
    out = args.out or args.runs_dir / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    plot_training(logs, out / "training_curves.png")
    if finals:
        axes = next(iter(finals.values()))[0].get("axes") or [
            k for k in next(iter(next(iter(finals.values()))[0]["results"].values()))["cond"] if k != "direct"
        ]
        for axis in axes:
            for direct in (False, True):
                plot_sweep(finals, axis, direct, out / f"{'control' if direct else 'paired'}_vs_{axis}.png")
        if "GGGG" in finals:
            plot_placement(finals, out / "placement.png")
            plot_gaps(finals, out / "hybrid_minus_gdn.png")
    write_table(finals, logs, out / "results.md")
    if finals and "GGGG" in finals:
        with (out / "results.md").open("a") as f:
            f.write(key_questions_text(finals))
    if args.copy_logs:
        for run_dir in sorted(p.parent for p in args.runs_dir.glob("*/log.jsonl")):
            dest = out / "runs" / run_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for name in ("config.json", "log.jsonl", "final_eval.json", "final_eval.npz"):
                if (run_dir / name).exists():
                    shutil.copy2(run_dir / name, dest / name)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
