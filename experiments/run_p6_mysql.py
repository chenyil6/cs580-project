"""Problem 6: run the selective 4-line join of Problem 5 on MySQL.

Prerequisites (macOS):

    brew install mysql && brew services start mysql
    pip install pymysql

Usage (from the repository root):

    python experiments/run_p6_mysql.py                    # root, no password, 127.0.0.1:3306
    python experiments/run_p6_mysql.py --password '...' --repeats 5

The script loads R1..R4 of problem5_selective_4line into the database
`cs580_project` and times the 4-line join in two configurations: (a) no
indexes and (b) a secondary index on every join column. In the same run it
times the Python implementations of Problems 2 and 3, so that all numbers
come from the same machine and session. It checks that MySQL returns the same
tuples as Python.

Writes to --out (default results/):
    p6_summary.json   timings and output sizes
    p6_explain.txt    EXPLAIN FORMAT=TREE and EXPLAIN ANALYZE of both configurations
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets the script run from a fresh clone without installing

from cs580joins import binary_line_join, load_dataset, time_it, yannakakis_line  # noqa: E402
from cs580joins.mysql_utils import (  # noqa: E402
    LINE4_QUERY,
    LINE4_SCHEMAS,
    add_connection_args,
    add_line4_indexes,
    connect,
    explain_analyze,
    explain_tree,
    load_line4_tables,
    server_version,
    time_query,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=5, help="timed runs per configuration (default: 5)")
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="dataset root (default: data/)")
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="output folder (default: results/)")
    add_connection_args(parser)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    R = load_dataset(args.data / "problem5_selective_4line", list(LINE4_SCHEMAS), verify=True)
    rels = [R[n] for n in LINE4_SCHEMAS]

    # Python reference timings from the same run.
    py_p2, p2_median, _ = time_it(yannakakis_line, rels, repeats=args.repeats)
    _, p3_median, _ = time_it(binary_line_join, rels, repeats=args.repeats)
    expected = set(py_p2)

    conn, cur = connect(args)
    load_line4_tables(cur, rels)
    summary = {
        "mysql_version": server_version(cur),
        "repeats": args.repeats,
        "python_p2_yannakakis_seconds_median": p2_median,
        "python_p3_binary_join_seconds_median": p3_median,
        "output_size_expected": len(expected),
    }

    explain_text = []
    for config in ["no_index", "with_index"]:
        if config == "with_index":
            add_line4_indexes(cur)
        rows, median, times = time_query(cur, LINE4_QUERY, args.repeats)
        same = set(rows) == expected and len(rows) == len(expected)
        summary[config] = {
            "seconds_median": median,
            "seconds_all": times,
            "output_size": len(rows),
            "same_results_as_python": same,
        }
        explain_text += [
            f"===== {config}: EXPLAIN FORMAT=TREE =====",
            explain_tree(cur, LINE4_QUERY),
            f"\n===== {config}: EXPLAIN ANALYZE =====",
            explain_analyze(cur, LINE4_QUERY),
            "",
        ]
    conn.close()

    (args.out / "p6_summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "p6_explain.txt").write_text("\n".join(explain_text))
    print(json.dumps(summary, indent=2))
    print(f"\nPlans saved to {args.out / 'p6_explain.txt'}")


if __name__ == "__main__":
    main()
