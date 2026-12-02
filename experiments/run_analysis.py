"""Analysis experiments that go beyond the questions of the project.

Usage (from the repository root):

    python experiments/run_analysis.py                      # everything, including MySQL
    python experiments/run_analysis.py --no-mysql           # skip the MySQL part
    python experiments/run_analysis.py --only phases gj_orders

Experiments (each writes <name>.json to --out, default results/analysis/):

    phases           time of each phase of Yannakakis (P4, P5) and of the
                     decomposition-based algorithms (P7)
    gj_orders        GenericJoin on the P7 dataset under 23 variable orders:
                     bindings per variable and time
    scale_selective  selective 4-line family, heavy-hitter degree d grows:
                     Yannakakis vs. binary joins (+ MySQL with and without indexes)
    scale_k          k-line family whose dangling part grows exponentially,
                     k = 2..10: Yannakakis vs. binary joins
    scale_triangle   triangle-skew family, N grows: GenericJoin vs. GHD vs. FHD
    tail             t triangles share one A3 value and a fan-out tail that
                     dies: GenericJoin vs. GHD vs. FHD

Data generation and loading are never timed. Every point is the median of the
timed runs after one untimed warm-up run, and all run times are saved so that
the figures can show min-max error bars. environment.json records the machine.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets the script run from a fresh clone without installing

from cs580joins import (  # noqa: E402
    Q7_TAIL,
    Q7_VARS,
    BudgetExceeded,
    backward_semijoins,
    binary_line_join,
    fhd_join,
    forward_semijoins,
    generic_join,
    generic_join_order,
    ghd_join,
    ghd_root_bag,
    hash_join,
    load_dataset,
    load_q7_dataset,
    machine_info,
    q7_atoms,
    reorder,
    timed,
    triangle_wcoj,
    yannakakis_line,
)
from cs580joins.generators import dangling_chain, selective_line, tail_reexploration, triangle_skew  # noqa: E402

LINE4 = ["R1", "R2", "R3", "R4"]

# Parameters of the sweeps reported in the paper.
SELECTIVE_D = [25, 50, 100, 200, 300, 450, 600, 750]
TRIANGLE_N = [250, 500, 1000, 2000, 3000, 4000]
TAIL_T = [1, 2, 4, 8, 16, 32, 64, 128, 256]
GJ_RANDOM_ORDERS = 20
GJ_BUDGET = 20_000_000  # stop an order once it has created this many bindings
SEED = 580


class Saver:
    """Writes one JSON file per experiment into the output folder."""

    def __init__(self, out: Path) -> None:
        self.out = out

    def __call__(self, name: str, obj: dict) -> None:
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / f"{name}.json"
        path.write_text(json.dumps(obj, indent=2))
        print(f"  -> {path}")


# --------------------------------------------------------------------------
# phases
# --------------------------------------------------------------------------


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


# --------------------------------------------------------------------------
# gj_orders
# --------------------------------------------------------------------------


def connected_random_order(rng: random.Random, neighbours: dict[str, set[str]]) -> list[str]:
    """A random variable order in which every variable after the first is adjacent
    to an earlier one (orders that bind a disconnected variable build Cartesian
    products and are never sensible)."""
    start = rng.choice(Q7_VARS)
    order, bound = [start], {start}
    while len(order) < len(Q7_VARS):
        frontier = sorted({w for v in bound for w in neighbours[v]} - bound)
        nxt = rng.choice(frontier)
        order.append(nxt)
        bound.add(nxt)
    return order


def gj_orders(data: Path, repeats: int, n_random: int, budget: int, save: Saver) -> None:
    """GenericJoin on the P7 dataset under three named and n_random random orders."""
    R = load_q7_dataset(data / "problem7_triangle_tail")
    atoms = q7_atoms(R)
    reference = set(ghd_join(R))
    neighbours: dict[str, set[str]] = {v: set() for v in Q7_VARS}
    for u, v, _ in atoms:
        neighbours[u].add(v)
        neighbours[v].add(u)

    orders = {
        "forward (A1..A10)": Q7_VARS,
        "reverse (A10..A1)": list(reversed(Q7_VARS)),
        "tail-in (A10..A4, A3, A1, A2)": [f"A{i}" for i in range(10, 2, -1)] + ["A1", "A2"],
    }
    rng = random.Random(SEED)
    seen = {tuple(o) for o in orders.values()}
    while len(orders) < 3 + n_random:
        order = connected_random_order(rng, neighbours)
        if tuple(order) not in seen:
            seen.add(tuple(order))
            orders[f"random {len(orders) - 2}"] = order

    rows = []
    for name, order in orders.items():
        counts: dict[str, int] = {}
        try:
            # The first run also counts bindings and checks the result.
            start = time.perf_counter()
            out = generic_join_order(atoms, order, counts=counts, budget=budget)
            times = [time.perf_counter() - start]
            assert set(reorder(out, order)) == reference, f"order {name} returns a wrong result"
            for _ in range(repeats - 1):
                start = time.perf_counter()
                generic_join_order(atoms, order, budget=budget)
                times.append(time.perf_counter() - start)
            seconds = {"median": statistics.median(times), "all": times}
            capped = False
        except BudgetExceeded:
            seconds, capped = None, True
        rows.append(
            {
                "name": name,
                "order": order,
                "bindings": counts,
                "total_bindings": sum(counts.values()),
                "capped": capped,
                "seconds": seconds,
            }
        )
        print(f"    {name:32s} bindings={rows[-1]['total_bindings']:>10,} capped={capped}")
    save("gj_orders", {"budget": budget, "output_size": len(reference), "orders": rows})


# --------------------------------------------------------------------------
# scale_selective (optionally with MySQL)
# --------------------------------------------------------------------------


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


# --------------------------------------------------------------------------
# scale_k
# --------------------------------------------------------------------------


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


# --------------------------------------------------------------------------
# scale_triangle and tail
# --------------------------------------------------------------------------


def run_q7_algorithms(R, repeats: int, expected_out: int) -> dict:
    """Time the three P7 algorithms on one instance and check that they agree."""
    res, outs = {}, {}
    for name, fn in [("generic_join", generic_join), ("ghd", ghd_join), ("fhd", fhd_join)]:
        out, t = timed(fn, R, repeats=repeats)
        outs[name] = set(out)
        res[name] = t
    assert outs["generic_join"] == outs["ghd"] == outs["fhd"] and len(outs["fhd"]) == expected_out
    return res


def scale_triangle(repeats: int, save: Saver) -> None:
    rows = []
    for n in TRIANGLE_N:
        R, info = triangle_skew(n)
        res = run_q7_algorithms(R, repeats, info["out"])
        rows.append({**info, **res})
        print(
            f"    N={n:5d} GenericJoin={res['generic_join']['median'] * 1e3:8.2f}  "
            f"GHD={res['ghd']['median'] * 1e3:9.2f}  FHD={res['fhd']['median'] * 1e3:8.2f} ms"
        )
    save("scale_triangle", {"rows": rows})


def tail(repeats: int, save: Saver) -> None:
    rows = []
    for t in TAIL_T:
        R, info = tail_reexploration(t)
        res = run_q7_algorithms(R, repeats, info["out"])
        counts: dict[str, int] = {}
        generic_join_order(q7_atoms(R), Q7_VARS, counts=counts)
        rows.append({**info, **res, "gj_bindings": sum(counts.values())})
        print(
            f"    t={t:4d} GenericJoin={res['generic_join']['median'] * 1e3:8.2f}  "
            f"GHD={res['ghd']['median'] * 1e3:7.2f}  FHD={res['fhd']['median'] * 1e3:7.2f} ms  "
            f"GenericJoin bindings={sum(counts.values()):,}"
        )
    save("tail", {"rows": rows})


# --------------------------------------------------------------------------


EXPERIMENTS = ["phases", "gj_orders", "scale_selective", "scale_k", "scale_triangle", "tail"]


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
    if want("gj_orders"):
        print("[gj_orders]")
        gj_orders(args.data, args.scale_repeats, GJ_RANDOM_ORDERS, GJ_BUDGET, save)
    if want("scale_selective"):
        print("[scale_selective]")
        scale_selective(args.scale_repeats, args, save)
    if want("scale_k"):
        print("[scale_k]")
        scale_k(args.scale_repeats, b=4, save=save)
    if want("scale_triangle"):
        print("[scale_triangle]")
        scale_triangle(args.scale_repeats, save)
    if want("tail"):
        print("[tail]")
        tail(args.scale_repeats, save)
    print(f"Done in {time.perf_counter() - start:.0f} s")


if __name__ == "__main__":
    main()
