"""Aggregate finished runs into figures and a results table.

Example:
    python scripts/analyze.py runs/main

Writes ``<runs>/analysis/``: results.md plus PNG figures.
Error bars are 95% t-intervals over training seeds.
"""

from __future__ import annotations

import argparse
import json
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
FALLBACK = [("#6b6b6b", "x")]
TEXT = "#1f1f1f"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"

# 97.5% quantile of Student's t for small df; beyond 30 the normal value is close enough.
T975 = {1: 12.71, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def style(arch: str) -> tuple[str, str, str]:
    if arch in ARCH_STYLE:
        return ARCH_STYLE[arch]
    color, marker = FALLBACK[0]
    return color, marker, arch


def mean_ci(values: list[float]) -> tuple[float, float]:
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), 0.0
    half = T975.get(len(v) - 1, 1.96) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean()), float(half)


def load(runs_dir: Path) -> tuple[dict, dict]:
    finals: dict[str, list[dict]] = defaultdict(list)
    logs: dict[str, list[list[dict]]] = defaultdict(list)
    for path in sorted(runs_dir.glob("*/final_eval.json")):
        summary = json.loads(path.read_text())
        finals[summary["layers"]].append(summary)
        lines = (path.parent / "log.jsonl").read_text().splitlines()
        logs[summary["layers"]].append([json.loads(line) for line in lines if line.strip()])
    if not finals:
        raise SystemExit(f"no finished runs under {runs_dir}")
    return finals, logs


def ordered(archs) -> list[str]:
    known = [a for a in ARCH_STYLE if a in archs]
    return known + sorted(a for a in archs if a not in ARCH_STYLE)


def conditions(finals: dict) -> tuple[list[int], list[int]]:
    keys = next(iter(finals.values()))[0]["results"].keys()
    ks = sorted({int(k.split("/")[1][1:]) for k in keys})
    ds = sorted({int(k.split("/")[2][1:]) for k in keys})
    return ks, ds


def metric(finals: dict, arch: str, key: str, field: str = "paired_acc") -> list[float]:
    return [run["results"][key][field] for run in finals[arch]]


def setup_axes(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=TEXT)


def plot_vs_demos(finals: dict, mode: str, out: Path) -> None:
    ks, ds = conditions(finals)
    fig, axes = plt.subplots(1, len(ks), figsize=(3.6 * len(ks), 3.6), sharey=True, squeeze=False)
    for ax, k in zip(axes[0], ks, strict=True):
        setup_axes(ax)
        for arch in ordered(finals):
            color, marker, label = style(arch)
            stats = [mean_ci(metric(finals, arch, f"{mode}/K{k}/D{d}")) for d in ds]
            mean = np.array([s[0] for s in stats])
            half = np.array([s[1] for s in stats])
            ax.plot(ds, mean, color=color, marker=marker, markersize=7, linewidth=2, label=label)
            ax.fill_between(ds, mean - half, mean + half, color=color, alpha=0.15, linewidth=0)
        ax.set_title(f"{k} command{'s' if k > 1 else ''} per prompt", color=TEXT, fontsize=11)
        ax.set_xlabel("demonstrations per command", color=TEXT)
        ax.set_xticks(ds)
        ax.set_ylim(-0.02, 1.02)
    axes[0][0].set_ylabel("paired accuracy", color=TEXT)
    title = "Learning the command from examples" if mode == "nonce" else "Control: command stated directly"
    fig.suptitle(title, color=TEXT, fontsize=13)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(6, len(labels)), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def plot_placement(finals: dict, out: Path) -> None:
    """Paired accuracy averaged over D >= 1 for each K, one point per architecture."""
    ks, ds = conditions(finals)
    ds = [d for d in ds if d >= 1]
    archs = ordered(finals)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    setup_axes(ax)
    width = 0.8 / len(archs)
    for i, arch in enumerate(archs):
        color, marker, label = style(arch)
        xs, means, halves = [], [], []
        for j, k in enumerate(ks):
            per_seed = np.mean([metric(finals, arch, f"nonce/K{k}/D{d}") for d in ds], axis=0)
            m, h = mean_ci(list(per_seed))
            xs.append(j + (i - (len(archs) - 1) / 2) * width)
            means.append(m)
            halves.append(h)
        ax.errorbar(xs, means, yerr=halves, fmt=marker, color=color, markersize=8, capsize=3, linewidth=2,
                    label=label)  # fmt: skip
    ax.set_xticks(range(len(ks)), [f"{k}" for k in ks])
    ax.set_xlabel("commands per prompt", color=TEXT)
    ax.set_ylabel(f"paired accuracy (mean over D={ds[0]}..{ds[-1]})", color=TEXT)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Where should the attention layer go?", color=TEXT, fontsize=13)
    ax.legend(loc="lower left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def plot_training(logs: dict, out: Path) -> None:
    panels = [("train_loss", "training loss"), ("val_loss", "validation loss")]
    quick = sorted({k for runs in logs.values() for r in runs[0] for k in r if k.startswith("paired_K")})
    panels += [(k, k.replace("paired_", "paired acc, ").replace("_", " ")) for k in quick]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.8 * len(panels), 3.5), squeeze=False)
    for ax, (field, label) in zip(axes[0], panels, strict=True):
        setup_axes(ax)
        for arch in ordered(logs):
            color, _, name = style(arch)
            curves = []
            for run in logs[arch]:
                pts = [(r["step"], r[field]) for r in run if field in r]
                curves.append(pts)
            n = min(len(c) for c in curves)
            if n == 0:
                continue
            steps = [p[0] for p in curves[0][:n]]
            values = np.array([[p[1] for p in c[:n]] for c in curves])
            ax.plot(steps, values.mean(0), color=color, linewidth=2, label=name)
        ax.set_title(label, color=TEXT, fontsize=11)
        ax.set_xlabel("step", color=TEXT)
        if "loss" in field:
            ax.set_yscale("log")
        else:
            ax.set_ylim(-0.02, 1.02)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(6, len(labels)), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(out, dpi=160, facecolor="white")
    plt.close(fig)


def write_table(finals: dict, out: Path) -> None:
    ks, ds = conditions(finals)
    archs = ordered(finals)
    lines = ["# Results", ""]
    lines.append("Paired accuracy, mean ± 95% CI over seeds (per-seed values in brackets).")
    lines.append("")
    for mode in ("nonce", "direct"):
        lines.append(f"## {'Learned from examples' if mode == 'nonce' else 'Control: stated directly'}")
        lines.append("")
        for k in ks:
            lines.append(f"### {k} command{'s' if k > 1 else ''} per prompt")
            lines.append("")
            lines.append("| arch | " + " | ".join(f"D={d}" for d in ds) + " |")
            lines.append("|---|" + "---|" * len(ds))
            for arch in archs:
                cells = []
                for d in ds:
                    vals = metric(finals, arch, f"{mode}/K{k}/D{d}")
                    m, h = mean_ci(vals)
                    cells.append(f"{m:.3f} ± {h:.3f} [{', '.join(f'{v:.2f}' for v in vals)}]")
                lines.append(f"| {style(arch)[2]} | " + " | ".join(cells) + " |")
            lines.append("")
    lines.append("## Runs")
    lines.append("")
    lines.append("| arch | seeds | params | train time (min) |")
    lines.append("|---|---|---|---|")
    for arch in archs:
        runs = finals[arch]
        seeds = ", ".join(str(r["seed"]) for r in runs)
        mins = np.mean([r["train_time_s"] for r in runs]) / 60
        lines.append(f"| {style(arch)[2]} | {seeds} | {runs[0]['params']['total']:,} | {mins:.1f} |")
    out.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs_dir", type=Path)
    args = parser.parse_args()
    finals, logs = load(args.runs_dir)
    out = args.runs_dir / "analysis"
    out.mkdir(exist_ok=True)
    plot_vs_demos(finals, "nonce", out / "paired_vs_demos.png")
    plot_vs_demos(finals, "direct", out / "control_vs_demos.png")
    plot_placement(finals, out / "placement.png")
    plot_training(logs, out / "training_curves.png")
    write_table(finals, out / "results.md")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
