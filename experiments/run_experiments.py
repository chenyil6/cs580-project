"""Answer Problems 1, 4, 5 and 7 on the supplied datasets.

Usage (from the repository root):

    python experiments/run_experiments.py                  # all four problems
    python experiments/run_experiments.py --problems 1 7   # a subset
    python experiments/run_experiments.py --repeats 7

Every algorithm is run --repeats times on relations that are already loaded;
the reported time is the median. Before saving, the script checks that all
algorithms for the same problem return the same set of tuples.

Writes to --out (default results/):
    summary.json, summary.txt    timings, output sizes and intermediate sizes
    p1_output.txt, p4_output.txt, p5_output.txt, p7_output.txt
                                 the sorted output tuples, one per line
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets the script run from a fresh clone without installing

from cs580joins import (  # noqa: E402
    binary_line_join,
    fhd_join,
    generic_join,
    ghd_join,
    hash_join,
    load_dataset,
    load_q7_dataset,
    machine_info,
    nested_loop_join,
    time_it,
    triangle_wcoj,
    write_tuples,
    yannakakis_line,
)

LINE4 = ["R1", "R2", "R3", "R4"]


def problem1(data: Path, out: Path, repeats: int) -> dict:
    """P1: hash join of R1(A, B) and R2(B, C), checked against a nested-loop join."""
    R = load_dataset(data / "problem1_hash_join", ["R1", "R2"], verify=True)
    result, median, times = time_it(hash_join, R["R1"], R["R2"], repeats=repeats)
    assert sorted(result) == sorted(nested_loop_join(R["R1"], R["R2"])), "hash join differs from nested-loop join"
    assert len(set(result)) == len(result), "duplicate output tuples"
    write_tuples(out / "p1_output.txt", result)
    return {
        "output_size": len(result),
        "matches_nested_loop_reference": True,
        "hash_join_seconds_median": median,
        "hash_join_seconds_all": times,
    }


def line_problem(data: Path, folder: str, out: Path, tag: str, repeats: int) -> dict:
    """P4/P5: Yannakakis (P2) vs. binary joins (P3) on a 4-line dataset."""
    R = load_dataset(data / folder, LINE4, verify=True)
    rels = [R[n] for n in LINE4]

    yan, yan_median, yan_times = time_it(yannakakis_line, rels, repeats=repeats)
    binr, bin_median, bin_times = time_it(binary_line_join, rels, repeats=repeats)

    # One extra, untimed run of each to record the intermediate result sizes.
    yan_sizes, bin_sizes = [], []
    yannakakis_line(rels, yan_sizes)
    binary_line_join(rels, bin_sizes)

    same = set(yan) == set(binr) and len(yan) == len(binr)
    assert same, "Problem 2 and Problem 3 results differ"
    write_tuples(out / f"{tag}_output.txt", yan)
    return {
        "dataset": folder,
        "output_size": len(yan),
        "same_results_p2_p3": same,
        "p2_yannakakis_seconds_median": yan_median,
        "p2_yannakakis_seconds_all": yan_times,
        "p2_join_phase_intermediate_sizes": yan_sizes,
        "p3_binary_join_seconds_median": bin_median,
        "p3_binary_join_seconds_all": bin_times,
        "p3_intermediate_sizes": bin_sizes,
        "speedup_p3_over_p2": bin_median / yan_median if yan_median > 0 else None,
    }


def problem7(data: Path, out: Path, repeats: int) -> dict:
    """P7: GenericJoin vs. GHD-based vs. FHD-based evaluation of the triangle + tail query."""
    R = load_q7_dataset(data / "problem7_triangle_tail", verify=True)
    res, outputs = {}, {}
    for name, fn in [("generic_join", generic_join), ("ghd", ghd_join), ("fhd", fhd_join)]:
        result, median, times = time_it(fn, R, repeats=repeats)
        outputs[name] = result
        res[f"{name}_seconds_median"] = median
        res[f"{name}_seconds_all"] = times
    base = set(outputs["generic_join"])
    same = all(set(v) == base and len(v) == len(base) for v in outputs.values())
    assert same, "Problem 7 algorithms disagree"
    write_tuples(out / "p7_output.txt", outputs["generic_join"])
    res.update(
        {
            "output_size": len(base),
            "same_results_all_three": same,
            "ghd_root_bag_R1_join_R2_size": len(hash_join(R[1], R[2])),
            "triangle_count": len(triangle_wcoj(R[1], R[2], R[3])),
        }
    )
    return res


def format_summary(summary: dict) -> str:
    """Human-readable summary: medians in ms, the lists of all run times omitted."""
    lines = [f"Environment: {summary['environment']}"]
    for key in ["problem1", "problem4", "problem5", "problem7"]:
        if key not in summary:
            continue
        lines.append(f"\n[{key}]")
        for k, v in summary[key].items():
            if k.endswith("_all"):
                continue
            if isinstance(v, float):
                v = f"{v * 1000:.3f} ms" if k.endswith("seconds_median") else f"{v:.2f}"
            lines.append(f"  {k}: {v}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="dataset root (default: data/)")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="output folder (default: results/)")
    parser.add_argument("--repeats", type=int, default=5, help="timed runs per algorithm (default: 5)")
    parser.add_argument("--problems", type=int, nargs="+", default=[1, 4, 5, 7], choices=[1, 4, 5, 7])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    summary: dict = {"environment": {**machine_info(), "repeats": args.repeats}}
    if 1 in args.problems:
        summary["problem1"] = problem1(args.data, args.out, args.repeats)
    if 4 in args.problems:
        summary["problem4"] = line_problem(args.data, "problem4_random_4line", args.out, "p4", args.repeats)
    if 5 in args.problems:
        summary["problem5"] = line_problem(args.data, "problem5_selective_4line", args.out, "p5", args.repeats)
    if 7 in args.problems:
        summary["problem7"] = problem7(args.data, args.out, args.repeats)

    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    text = format_summary(summary)
    (args.out / "summary.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
