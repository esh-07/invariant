"""Figure for the README: what the invariant ops cost per call, by batch size.

Reads results/bench.json only.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


def panel(ax, rows, title, xlabel):
    xs = [int(r["shape"].split()[0]) for r in rows]
    for key, color, label in [("default_us", BLUE, "default"), ("invariant_us", ORANGE, "invariant")]:
        ys = [r[key] for r in rows]
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5, label=label)
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def main() -> None:
    d = json.loads((ROOT / "results" / "bench.json").read_text())
    micro = d["micro"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    panel(axes[0], [r for r in micro if r["op"].startswith("linear qkv")], "linear qkv [128->384]", "rows in the call")
    panel(axes[1], [r for r in micro if r["op"].startswith("linear fc_out")], "linear fc_out [512->128]", "rows in the call")
    panel(axes[2], [r for r in micro if r["op"] == "attention, decode"], "decode attention, context <= 192", "decode queries in the call")
    axes[0].set_ylabel("microseconds per call (median)", color=MUTED, fontsize=9)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out = ROOT / "figures" / "cost.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
