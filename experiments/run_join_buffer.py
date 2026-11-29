"""Check whether MySQL's hash joins spill to disk on the selective 4-line family.

Without indexes, MySQL's time on the selective family jumps between N = 750 and
N = 1,000 although the plan does not change. This script tests whether the jump
comes from the hash join's build side outgrowing the join buffer and spilling
to temporary files on disk.

For each heavy-hitter degree d it loads the selective instance (no indexes)
and times the 4-line join twice: with the server's default join_buffer_size
and with a 256 MiB buffer. The buffer is changed with SET SESSION only, so the
server's global configuration is untouched. It also records how many temporary
files the server created during the timed runs (global status
Created_tmp_files). If the jump and the temporary files disappear with the
large buffer, the spill explanation holds.

Usage (from the repository root, MySQL running):

    python experiments/run_join_buffer.py [--password '...']

Writes results/analysis/join_buffer.json (or --out/join_buffer.json).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # lets the script run from a fresh clone without installing

from cs580joins.generators import selective_line  # noqa: E402
from cs580joins.mysql_utils import (  # noqa: E402
    LINE4_QUERY,
    add_connection_args,
    connect,
    load_line4_tables,
    time_query,
)

LARGE_BUFFER = 256 * 1024 * 1024  # bytes
D_VALUES = [25, 30, 35, 40, 50, 75, 100, 200, 450]


def created_tmp_files(cur) -> int | None:
    """Server-wide number of temporary files created so far."""
    cur.execute("SHOW GLOBAL STATUS LIKE 'Created_tmp_files'")
    row = cur.fetchone()
    return int(row[1]) if row else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=5, help="timed runs per point (default: 5)")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "analysis")
    add_connection_args(parser)
    args = parser.parse_args()

    conn, cur = connect(args)
    cur.execute("SELECT VERSION(), @@join_buffer_size")
    version, default_buffer = cur.fetchone()
    default_buffer = int(default_buffer)
    print(f"MySQL {version}, default join_buffer_size = {default_buffer:,} bytes; large = {LARGE_BUFFER:,} bytes")

    rows = []
    for d in D_VALUES:
        rels, info = selective_line(d)
        load_line4_tables(cur, rels)
        row = {**info}
        for label, size in [("default", default_buffer), ("large", LARGE_BUFFER)]:
            cur.execute(f"SET SESSION join_buffer_size = {size}")
            cur.execute(LINE4_QUERY)  # untimed warm-up run
            cur.fetchall()
            before = created_tmp_files(cur)
            out, median, times = time_query(cur, LINE4_QUERY, args.repeats)
            after = created_tmp_files(cur)
            assert len(out) == info["out"], f"unexpected result size {len(out)}"
            row[label] = {
                "buffer_bytes": size,
                "median": median,
                "all": times,
                "tmp_files_created": None if before is None else after - before,
            }
        rows.append(row)
        print(
            f"  d={d:4d} N={info['N']:5d} |R1 join R2|={info['r12']:>9,}  "
            f"default={row['default']['median'] * 1e3:8.1f} ms (tmp files {row['default']['tmp_files_created']})  "
            f"large={row['large']['median'] * 1e3:8.1f} ms (tmp files {row['large']['tmp_files_created']})"
        )
    cur.execute(f"SET SESSION join_buffer_size = {default_buffer}")
    conn.close()

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "join_buffer.json"
    path.write_text(
        json.dumps(
            {
                "mysql_version": version,
                "default_join_buffer_size": default_buffer,
                "large_join_buffer_size": LARGE_BUFFER,
                "repeats": args.repeats,
                "rows": rows,
            },
            indent=2,
        )
    )
    print(f"  -> {path}")


if __name__ == "__main__":
    main()
