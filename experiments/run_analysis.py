"""Phase breakdowns and scaling experiments for line joins.

Usage: python experiments/run_analysis.py [--no-mysql] [--only phases scale_selective scale_k]

Writes environment.json, phases.json, scale_selective.json and scale_k.json
under --out (default: results/analysis/). Phase breakdowns also measure P7's
root bag and therefore require the cyclic-query implementation.
Data loading and generation are excluded from timing. Scaling points use an
untimed warm-up and the median of five runs; phases use 21 timed runs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cs580joins import (  # noqa: E402
    backward_semijoins,
    binary_line_join,
    forward_semijoins,
    hash_join,
    load_dataset,
    machine_info,
    timed,
    yannakakis_line,
)
from cs580joins.generators import dangling_chain, selective_line  # noqa: E402

LINE4 = ["R1", "R2", "R3", "R4"]
SELECTIVE_D = [25, 50, 100, 200, 300, 450, 600, 750]


class Saver:
    """Writes one JSON file per experiment into the output folder."""

    def __init__(self, out: Path) -> None:
        self.out = out

    def __call__(self, name: str, obj: dict) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / f"{name}.json"
        path.write_text(json.dumps(obj, indent=2))
        print(f"  -> {path}")


def phases(data: Path, repeats: int, save: Saver) -> None:
    """Split Yannakakis (P4, P5) and the decomposition-based algorithms (P7) into phases."""
    res = {}
    for tag, folder in [("p4", "problem4_random_4line"), ("p5", "problem5_selective_4line")]:
        R = load_dataset(data / folder, LINE4)
        rels = [R[n] for n in LINE4]
        fwd, t_fwd = timed(forward_semijoins, rels, repeats=repeats)
        reduced, t_bwd = timed(backward_semijoins, fwd, repeats=repeats)
        _, t_join = timed(binary_line_join, reduced, repeats=repeats)
        res[tag] = {
            "forward_semijoins": t_fwd,
            "backward_semijoins": t_bwd,
            "join_phase": t_join,
            "sizes_after_forward": [len(r) for r in fwd],
            "sizes_after_reduction": [len(r) for r in reduced],
        }

    from cs580joins import Q7_TAIL, ghd_root_bag, load_q7_dataset, triangle_wcoj

    R = load_q7_dataset(data / "problem7_triangle_tail")
    tail = [R[i] for i in Q7_TAIL]
    bag_ghd, t_bag_ghd = timed(ghd_root_bag, R, repeats=repeats)
    bag_fhd, t_bag_fhd = timed(triangle_wcoj, R[1], R[2], R[3], repeats=repeats)
    assert set(bag_ghd) == set(bag_fhd), "GHD and FHD root bags differ"
    _, t_yan = timed(yannakakis_line, [bag_fhd] + tail, repeats=repeats)
    res["p7"] = {
        "ghd_bag": t_bag_ghd,
        "fhd_bag": t_bag_fhd,
        "yannakakis_on_bags": t_yan,
        "bag_size": len(bag_fhd),
        "r1_join_r2": len(hash_join(R[1], R[2])),
        "tail_sizes_after_reduction": [len(r) for r in backward_semijoins(forward_semijoins([bag_fhd] + tail))],
    }
    save("phases", res)


def mysql_line4(cur, rels, repeats: int, expected: set) -> dict:
    """Time the 4-line join on MySQL without and then with indexes; keep the plans."""
    from cs580joins.mysql_utils import LINE4_QUERY, add_line4_indexes, explain_tree, load_line4_tables, time_query

    load_line4_tables(cur, rels)
    res = {}
    for config in ["no_index", "with_index"]:
        if config == "with_index":
            add_line4_indexes(cur)
        plan = explain_tree(cur, LINE4_QUERY)
        rows, median, times = time_query(cur, LINE4_QUERY, repeats, warmup=True)
        assert set(rows) == expected, f"MySQL ({config}) returns a different result"
        res[config] = {"median": median, "all": times, "plan": plan}
    return res


def scale_selective(repeats: int, args: argparse.Namespace, save: Saver) -> None:
    cur = conn = None
    if args.mysql:
        from cs580joins.mysql_utils import connect

        conn, cur = connect(args)
    rows = []
    for d in SELECTIVE_D:
        rels, info = selective_line(d)
        yan, t2 = timed(yannakakis_line, rels, repeats=repeats)
        sizes: list[int] = []
        binary_line_join(rels, sizes)
        binr, t3 = timed(binary_line_join, rels, repeats=repeats)
        assert set(yan) == set(binr) and len(yan) == info["out"]
        row = {**info, "p2": t2, "p3": t3, "p3_intermediates": sizes}
        line = f"    d={d:4d} N={info['N']:6d} P2={t2['median'] * 1e3:8.2f} ms  P3={t3['median'] * 1e3:9.1f} ms"
        if cur is not None:
            row["mysql"] = mysql_line4(cur, rels, repeats, set(yan))
            m = row["mysql"]
            line += f"  MySQL={m['no_index']['median'] * 1e3:8.1f}/{m['with_index']['median'] * 1e3:6.1f} ms"
        rows.append(row)
        print(line)
    if conn is not None:
        conn.close()
    save("scale_selective", {"rows": rows, "mysql": cur is not None})


def scale_k(repeats: int, b: int, save: Saver) -> None:
    rows = []
    for k in range(2, 11):
        rels, info = dangling_chain(k, b=b)
        yan, t2 = timed(yannakakis_line, rels, repeats=repeats)
        sizes: list[int] = []
        binary_line_join(rels, sizes)
        binr, t3 = timed(binary_line_join, rels, repeats=repeats)
        assert set(yan) == set(binr) and len(yan) == info["out"]
        rows.append(
            {
                **info,
                "N": len(rels[0]),
                "p2": t2,
                "p3": t3,
                "p3_intermediates": sizes,
                "p3_total_intermediate": sum(sizes),
            }
        )
        print(
            f"    k={k:2d} P2={t2['median'] * 1e3:7.2f} ms  P3={t3['median'] * 1e3:9.1f} ms  "
            f"max intermediate={max(sizes):,}"
        )
    save("scale_k", {"rows": rows})


EXPERIMENTS = ["phases", "scale_selective", "scale_k"]


def main() -> None:
    from cs580joins.mysql_utils import add_connection_args

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="dataset root (default: data/)")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "analysis")
    parser.add_argument("--scale-repeats", type=int, default=5, help="timed runs per point (default: 5)")
    parser.add_argument("--phase-repeats", type=int, default=21, help="timed runs per phase (default: 21)")
    parser.add_argument("--no-mysql", dest="mysql", action="store_false", help="skip the MySQL runs")
    parser.add_argument("--only", nargs="+", choices=EXPERIMENTS, default=None, help="run only these experiments")
    add_connection_args(parser)
    args = parser.parse_args()

    def want(name: str) -> bool:
        return args.only is None or name in args.only

    save = Saver(args.out)
    start = time.perf_counter()
    save("environment", machine_info())
    if want("phases"):
        print("[phases]")
        phases(args.data, args.phase_repeats, save)
    if want("scale_selective"):
        print("[scale_selective]")
        scale_selective(args.scale_repeats, args, save)
    if want("scale_k"):
        print("[scale_k]")
        scale_k(args.scale_repeats, b=4, save=save)
    print(f"Done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
