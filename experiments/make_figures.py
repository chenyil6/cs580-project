"""Draw the figures of the report from the JSON results.

Usage (from the repository root; needs matplotlib):

    python experiments/make_figures.py [RESULTS_DIR] [OUT_DIR]

Defaults: RESULTS_DIR = results/, OUT_DIR = report/figures/. Every figure is
written as a vector PDF (used by the report) and a 200-dpi PNG (for previews).
The text font is Libertinus Sans, the sans-serif companion of the report's
body font, found through the TeX installation (``kpsewhich``); without it the
figures fall back to DejaVu Sans.

Figures:
    fig_line_main      P4/P5/P6 times: Yannakakis, binary joins, MySQL
    fig_intermediates  intermediate result sizes on the P5 dataset (incl. MySQL EXPLAIN ANALYZE)
    fig_phases         per-phase times of Yannakakis and of the decomposition-based algorithms
    fig_scaling        the three scaling families
    fig_gj             tail re-exploration family and GenericJoin work under 23 variable orders
    fig_gj_levels      GenericJoin bindings per level, forward vs. reverse order
    fig_costmodel      binary-join time vs. materialized intermediate tuples
"""

from __future__ import annotations

import json
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "report" / "figures"
ANA = RES / "analysis"

# --------------------------------------------------------------------------
# Style
# --------------------------------------------------------------------------


def _register_libertinus() -> str:
    """Register Libertinus Sans with matplotlib if TeX has it; return the font to use."""
    folders = []
    try:
        found = subprocess.run(
            ["kpsewhich", "LibertinusSans-Regular.otf"], capture_output=True, text=True, timeout=10
        ).stdout.strip()
        if found:
            folders.append(Path(found).parent)
    except (OSError, subprocess.SubprocessError):
        pass
    folders.append(Path("/usr/share/texlive/texmf-dist/fonts/opentype/public/libertinus-fonts"))
    for folder in folders:
        for path in folder.glob("LibertinusSans-*.otf"):
            font_manager.fontManager.addfont(str(path))
    available = {f.name for f in font_manager.fontManager.ttflist}
    return "Libertinus Sans" if "Libertinus Sans" in available else "DejaVu Sans"


# Categorical palette in fixed order (a series keeps its color in every figure).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e3e3e3", "#b9b9b9"
MARKERS = ["o", "s", "^", "D"]
LINES = ["-", "--", "-.", ":"]
COL, FULL = 3.33, 7.0  # ACM sigconf column and page widths in inches

plt.rcParams.update(
    {
        "font.family": _register_libertinus(),
        "font.size": 7.5,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.8,
        "text.color": TEXT,
        "axes.labelcolor": TEXT,
        "axes.edgecolor": TEXT2,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "lines.linewidth": 1.4,
        "lines.markersize": 4,
        "pdf.fonttype": 3,  # Type 3 embeds the OTF glyphs reliably
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def load(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def ms(seconds: float) -> float:
    return seconds * 1e3


def fmt_ms(v: float) -> str:
    """Format a time in ms with three significant digits."""
    if v >= 100:
        return f"{v:,.0f} ms"
    if v >= 10:
        return f"{v:.1f} ms"
    return f"{v:.2f} ms"


def loglog_slope(xs: list[float], ys: list[float], last: int = 4) -> float:
    """Least-squares slope of log10(y) against log10(x) over the last ``last`` points."""
    lx = [math.log10(x) for x in xs[-last:]]
    ly = [math.log10(y) for y in ys[-last:]]
    mx, my = sum(lx) / len(lx), sum(ly) / len(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def save(fig, name: str) -> None:
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", OUT / name)


def bar_legend(ax) -> None:
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=0.8)


def line(ax, xs, stats, idx: int, label: str, show_slope: bool = True, last: int = 4) -> list[float]:
    """Plot medians with min-max error bars; optionally add the log-log slope to the label."""
    meds = [ms(s["median"]) for s in stats]
    lo = [m - ms(min(s["all"])) for m, s in zip(meds, stats)]
    hi = [ms(max(s["all"])) - m for m, s in zip(meds, stats)]
    if show_slope:
        label = f"{label} (slope {loglog_slope(xs, meds, last):.1f})"
    ax.errorbar(
        xs,
        meds,
        yerr=[lo, hi],
        color=SERIES[idx],
        marker=MARKERS[idx % 4],
        linestyle=LINES[idx % 4],
        markersize=3.6,
        markeredgecolor="white",
        markeredgewidth=0.5,
        elinewidth=0.6,
        capsize=1.2,
        label=label,
        zorder=3,
    )
    return meds


def headroom(ax, factor: float) -> None:
    """Raise the top of a log-scale y axis to leave room for the legend."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi * factor)


def log_ticks(ax, ticks: list[float]) -> None:
    """Plain-number ticks on a log-scale x axis."""
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

LINE_SERIES = ["Yannakakis (P2)", "Binary joins (P3)", "MySQL, no index", "MySQL, with index"]


def fig_line_main() -> None:
    """Grouped bars: P4 (Yannakakis vs. binary joins) and P5/P6 (plus MySQL)."""
    s, p6 = load(RES / "summary.json"), load(RES / "p6_summary.json")
    p4 = s["problem4"]
    # Each bar is (series index, median seconds, all run times or None).
    # On the selective instance the Python times come from the MySQL run
    # (p6_summary.json), which stores medians only, so those bars have no error bar.
    groups = [
        (
            "random 4-line (P4)",
            [
                (0, statistics.median(p4["p2_yannakakis_seconds_all"]), p4["p2_yannakakis_seconds_all"]),
                (1, statistics.median(p4["p3_binary_join_seconds_all"]), p4["p3_binary_join_seconds_all"]),
            ],
        ),
        (
            "selective 4-line (P5/P6)",
            [
                (0, p6["python_p2_yannakakis_seconds_median"], None),
                (1, p6["python_p3_binary_join_seconds_median"], None),
                (2, statistics.median(p6["no_index"]["seconds_all"]), p6["no_index"]["seconds_all"]),
                (3, statistics.median(p6["with_index"]["seconds_all"]), p6["with_index"]["seconds_all"]),
            ],
        ),
    ]
    fig, ax = plt.subplots(figsize=(COL, 1.95))
    width = 0.19
    for gi, (_, bars) in enumerate(groups):
        n = len(bars)
        for bi, (idx, median, runs) in enumerate(bars):
            x = gi + (bi - (n - 1) / 2) * (width + 0.03)
            m = ms(median)
            ax.bar(
                x,
                m,
                width,
                color=SERIES[idx],
                edgecolor="white",
                linewidth=0.6,
                label=LINE_SERIES[idx] if gi == 1 else None,  # the second group has all four series
                zorder=2,
            )
            top = m
            if runs is not None:
                lo, hi = ms(min(runs)), ms(max(runs))
                ax.errorbar(
                    x, m, yerr=[[max(m - lo, 0)], [max(hi - m, 0)]], fmt="none",
                    ecolor=TEXT2, elinewidth=0.6, capsize=1.5, zorder=3,
                )  # fmt: skip
                top = hi
            ax.text(x, top * 1.18, fmt_ms(m).replace(" ms", ""), ha="center", va="bottom", fontsize=6.2, color=TEXT)
    ax.set_yscale("log")
    ax.set_ylim(0.1, 3000)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylabel("Time (ms, log scale)")
    ax.grid(axis="x", visible=False)
    bar_legend(ax)
    save(fig, "fig_line_main")


def parse_explain_analyze(path: Path) -> dict[str, list[float]]:
    """Actual row counts of the join operators in p6_explain.txt, innermost join first."""
    text = Path(path).read_text()
    out = {}
    for config in ["no_index", "with_index"]:
        block = re.search(rf"===== {config}: EXPLAIN ANALYZE =====\n(.*?)(?:\n=====|\Z)", text, re.S)
        rows = []
        for op in block.group(1).splitlines():
            if "join" in op and "actual" in op:
                rows.append(float(re.search(r"actual time=[^ ]+ rows=([0-9.e+]+) loops", op).group(1)))
        out[config] = list(reversed(rows))  # EXPLAIN prints the outermost join first
    return out


def fig_intermediates() -> None:
    """Tuples produced after each of the three joins on the P5 dataset."""
    s = load(RES / "summary.json")["problem5"]
    ex = parse_explain_analyze(RES / "p6_explain.txt")
    series = [
        s["p2_join_phase_intermediate_sizes"],
        s["p3_intermediate_sizes"],
        ex["no_index"],
        ex["with_index"],
    ]
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    width = 0.19
    for si, vals in enumerate(series):
        xs = [i + (si - 1.5) * (width + 0.02) for i in range(3)]
        ax.bar(xs, vals, width, color=SERIES[si], edgecolor="white", linewidth=0.6, label=LINE_SERIES[si], zorder=2)
    out = s["output_size"]
    ax.axhline(out, color=TEXT2, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
    ax.text(2.55, out * 1.12, f"OUT = {out}", fontsize=6.3, color=TEXT2, ha="right", va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(100, 5e6)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["after 1st join", "after 2nd join", "after 3rd join"])
    ax.set_ylabel("Tuples produced (log scale)")
    ax.grid(axis="x", visible=False)
    bar_legend(ax)
    save(fig, "fig_intermediates")


def fig_phases() -> None:
    """Stacked horizontal bars: (top) Yannakakis phases on P5/P4, (bottom) P7 GHD/FHD phases."""
    p = load(ANA / "phases.json")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(COL, 2.45), gridspec_kw={"height_ratios": [1, 1], "hspace": 1.25})

    rows = [("selective (P5)", p["p5"]), ("random (P4)", p["p4"])]
    parts = [
        ("forward semijoins", "forward_semijoins"),
        ("backward semijoins", "backward_semijoins"),
        ("join phase", "join_phase"),
    ]
    for ri, (_, d) in enumerate(rows):
        left = 0.0
        for pi, (pname, key) in enumerate(parts):
            v = ms(d[key]["median"])
            a1.barh(
                ri, v, left=left, height=0.55, color=SERIES[pi], edgecolor="white", linewidth=0.8,
                label=pname if ri == 0 else None,
            )  # fmt: skip
            left += v
        a1.text(left + 0.04, ri, fmt_ms(left), va="center", fontsize=6.3)
    a1.set_yticks(range(len(rows)))
    a1.set_yticklabels([r[0] for r in rows])
    a1.set_xlabel("Yannakakis time by phase (ms)")
    a1.grid(axis="y", visible=False)
    a1.set_xlim(0, max(sum(ms(d[k]["median"]) for _, k in parts) for _, d in rows) * 1.35)
    a1.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=0.8)

    q = p["p7"]
    yan = ms(q["yannakakis_on_bags"]["median"])
    rows2 = [("FHD", q["fhd_bag"]), ("GHD", q["ghd_bag"])]
    for ri, (_, bag) in enumerate(rows2):
        b = ms(bag["median"])
        a2.barh(
            ri, b, height=0.55, color=SERIES[0], edgecolor="white", linewidth=0.8,
            label="root bag {A1,A2,A3}" if ri == 0 else None,
        )  # fmt: skip
        a2.barh(
            ri, yan, left=b, height=0.55, color=SERIES[1], edgecolor="white", linewidth=0.8,
            label="Yannakakis on bag tree" if ri == 0 else None,
        )  # fmt: skip
        a2.text(b + yan + 0.08, ri, fmt_ms(b + yan), va="center", fontsize=6.3)
    a2.set_yticks(range(len(rows2)))
    a2.set_yticklabels([r[0] + " (P7)" for r in rows2])
    a2.set_xlabel("Decomposition-based evaluation time by phase (ms)")
    a2.grid(axis="y", visible=False)
    a2.set_xlim(0, (ms(q["ghd_bag"]["median"]) + yan) * 1.3)
    a2.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.0, columnspacing=0.8)
    save(fig, "fig_phases")


def fig_scaling() -> None:
    """Three panels: selective 4-line family, k-line family, triangle-skew family."""
    sel = load(ANA / "scale_selective.json")
    kk = load(ANA / "scale_k.json")
    tri = load(ANA / "scale_triangle.json")
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.35), gridspec_kw={"wspace": 0.32})

    ax = axes[0]
    xs = [r["N"] for r in sel["rows"]]
    line(ax, xs, [r["p2"] for r in sel["rows"]], 0, "Yannakakis")
    line(ax, xs, [r["p3"] for r in sel["rows"]], 1, "Binary joins")
    if sel.get("mysql"):
        line(ax, xs, [r["mysql"]["no_index"] for r in sel["rows"]], 2, "MySQL, no index")
        line(ax, xs, [r["mysql"]["with_index"] for r in sel["rows"]], 3, "MySQL, index")
    ax.set_xscale("log")
    ax.set_yscale("log")
    headroom(ax, 60)
    log_ticks(ax, [750, 1500, 3000, 6000])
    ax.set_xlabel("Tuples per relation N (log)")
    ax.set_ylabel("Time (ms, log scale)")
    ax.set_title("(a) Selective 4-line family", loc="left")
    ax.legend(loc="upper left", handlelength=1.6)

    ax = axes[1]
    xs = [r["k"] for r in kk["rows"]]
    line(ax, xs, [r["p2"] for r in kk["rows"]], 0, "Yannakakis", show_slope=False)
    line(ax, xs, [r["p3"] for r in kk["rows"]], 1, "Binary joins", show_slope=False)
    ax.set_yscale("log")
    headroom(ax, 25)
    ax.set_xticks(xs)
    ax.set_xlabel("Number of atoms k")
    ax.set_title("(b) k-line family, dangling block b = 4", loc="left")
    last = kk["rows"][-1]
    ax.annotate(
        f"{max(last['p3_intermediates']) / 1e6:.2f}M\ndangling tuples",
        xy=(last["k"], ms(last["p3"]["median"])),
        xytext=(9.6, ms(last["p3"]["median"]) * 6),
        fontsize=6.2,
        color=TEXT,
        ha="right",
        va="center",
        arrowprops={"arrowstyle": "-", "color": TEXT2, "linewidth": 0.6},
    )
    ax.legend(loc="upper left", handlelength=1.6)

    ax = axes[2]
    xs = [r["N"] for r in tri["rows"]]
    line(ax, xs, [r["generic_join"] for r in tri["rows"]], 0, "GenericJoin", last=len(xs))
    line(ax, xs, [r["ghd"] for r in tri["rows"]], 1, "GHD, width 2", last=len(xs))
    line(ax, xs, [r["fhd"] for r in tri["rows"]], 2, "FHD, width 3/2", last=len(xs))
    ax.set_xscale("log")
    ax.set_yscale("log")
    headroom(ax, 25)
    log_ticks(ax, [250, 500, 1000, 2000, 4000])
    ax.set_xlabel("Tuples per relation N (log)")
    ax.set_title("(c) Triangle-skew family (query q)", loc="left")
    ax.legend(loc="upper left", handlelength=1.6)
    save(fig, "fig_scaling")


GJ_NAMED_ORDERS = {
    "forward (A1..A10)": "forward A1→A10",
    "reverse (A10..A1)": "reverse A10→A1",
    "tail-in (A10..A4, A3, A1, A2)": "tail-in",
}


def fig_gj() -> None:
    """(a) Tail re-exploration family; (b) GenericJoin bindings under every variable order."""
    tail = load(ANA / "tail.json")
    gj = load(ANA / "gj_orders.json")
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.05), gridspec_kw={"wspace": 0.25, "width_ratios": [1, 1.35]})

    ax = axes[0]
    xs = [r["t"] for r in tail["rows"]]
    line(ax, xs, [r["generic_join"] for r in tail["rows"]], 0, "GenericJoin", last=len(xs))
    line(ax, xs, [r["ghd"] for r in tail["rows"]], 1, "GHD", last=len(xs))
    line(ax, xs, [r["fhd"] for r in tail["rows"]], 2, "FHD", last=len(xs))
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    headroom(ax, 20)
    ax.set_xlabel("Triangles sharing one A3 value, t (log)")
    ax.set_ylabel("Time (ms, log scale)")
    ax.set_title("(a) Tail re-exploration family", loc="left")
    ax.legend(loc="upper left", handlelength=1.6)

    ax = axes[1]
    rows = sorted(gj["orders"], key=lambda r: r["total_bindings"])
    colors = [SERIES[0] if r["name"] in GJ_NAMED_ORDERS else NEUTRAL for r in rows]
    ax.bar(
        range(len(rows)), [r["total_bindings"] for r in rows], width=0.75,
        color=colors, edgecolor="white", linewidth=0.5, zorder=2,
    )  # fmt: skip
    for i, r in enumerate(rows):
        if r["name"] in GJ_NAMED_ORDERS:
            ax.text(
                i, r["total_bindings"] * 1.4, GJ_NAMED_ORDERS[r["name"]], rotation=90,
                ha="center", va="bottom", fontsize=6.2, color=TEXT,
            )  # fmt: skip
    out = gj["output_size"]
    ax.axhline(out, color=TEXT2, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.set_xlim(-0.7, len(rows) + 1.6)
    ax.text(len(rows) + 1.5, out * 1.2, f"OUT = {out}", ha="right", va="bottom", fontsize=6.3, color=TEXT2)
    ax.set_yscale("log")
    ax.set_ylim(10, 3e9)
    ax.set_xticks([])
    ax.set_xlabel(f"{len(rows)} variable orders on the P7 instance, sorted (grey: random connected orders)")
    ax.set_ylabel("Partial bindings (log scale)")
    ax.set_title("(b) GenericJoin work vs. variable order", loc="left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig_gj")


def fig_gj_levels() -> None:
    """GenericJoin bindings at each level of the forward and the reverse order."""
    gj = load(ANA / "gj_orders.json")
    by_name = {r["name"]: r for r in gj["orders"]}
    fig, ax = plt.subplots(figsize=(COL, 1.7))
    for idx, name in enumerate(["forward (A1..A10)", "reverse (A10..A1)"]):
        r = by_name[name]
        ys = [max(r["bindings"][v], 0.8) for v in r["order"]]  # keep zero counts visible on a log axis
        ax.plot(
            range(1, 11), ys, color=SERIES[idx], marker=MARKERS[idx], linestyle=LINES[idx], markersize=3.6,
            markeredgecolor="white", markeredgewidth=0.5, label=GJ_NAMED_ORDERS[name],
        )  # fmt: skip
    out = gj["output_size"]
    ax.axhline(out, color=TEXT2, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.text(9.5, out * 0.8, f"OUT = {out}", fontsize=6.3, color=TEXT2, va="top", ha="center")
    ax.set_yscale("log")
    ax.set_ylim(10, None)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Position of the variable in the order")
    ax.set_ylabel("Bindings (log)")
    ax.legend(loc="upper left", handlelength=1.6)
    save(fig, "fig_gj_levels")


def fig_costmodel() -> float:
    """Binary-join time against materialized intermediate tuples, with a fitted cost per tuple.

    Returns:
        The fitted cost in seconds per intermediate tuple.
    """
    sel = load(ANA / "scale_selective.json")
    kk = load(ANA / "scale_k.json")
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    groups = [
        (
            "Binary joins, selective family",
            [(sum(r["p3_intermediates"]), ms(r["p3"]["median"])) for r in sel["rows"]],
            1,
            "s",
        ),
        (
            "Binary joins, k-line family",
            [(r["p3_total_intermediate"], ms(r["p3"]["median"])) for r in kk["rows"]],
            1,
            "D",
        ),
    ]
    if sel.get("mysql"):
        groups.append(
            (
                "MySQL no index, selective family",
                [(sum(r["p3_intermediates"]), ms(r["mysql"]["no_index"]["median"])) for r in sel["rows"]],
                2,
                "^",
            )
        )
    for label, xy, idx, marker in groups:
        ax.plot(
            [x for x, _ in xy], [y for _, y in xy], linestyle="none", marker=marker, color=SERIES[idx],
            markersize=3.8, markeredgecolor="white", markeredgewidth=0.5, label=label,
        )  # fmt: skip
    # Least-squares fit through the origin, time = c * tuples, on the binary-join
    # points with at least 1e5 tuples (smaller points are dominated by fixed costs).
    fit = [p for _, xy, idx, _ in groups if idx == 1 for p in xy if p[0] >= 1e5]
    c = sum(x * y for x, y in fit) / sum(x * x for x, _ in fit)  # ms per tuple
    xs = [1e3, 2e7]
    ax.plot(
        xs, [c * x for x in xs], color=TEXT2, linewidth=0.8, linestyle=(0, (3, 2)),
        label=f"{c * 1e6:.0f} ns per intermediate tuple",
    )  # fmt: skip
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e3, 2e7)
    ax.set_xlabel("Intermediate tuples materialized, Σ|R(1..i)| (log)")
    ax.set_ylabel("Time (ms, log)")
    ax.legend(loc="lower right", handlelength=1.4)
    save(fig, "fig_costmodel")
    return c * 1e-3


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig_line_main()
    fig_intermediates()
    fig_phases()
    fig_scaling()
    fig_gj()
    fig_gj_levels()
    print(f"cost model: {fig_costmodel() * 1e9:.0f} ns per intermediate tuple")


if __name__ == "__main__":
    main()
