"""Helpers for running the 4-line join on MySQL (Problem 6 and the MySQL experiments).

The query is the 4-line join of Problems 4 and 5, written in the order of the
line so that MySQL's default left-deep plan matches the binary-join plan of
Problem 3:

    SELECT R1.A1, R1.A2, R2.A3, R3.A4, R4.A5
    FROM R1 JOIN R2 ON R1.A2 = R2.A2 JOIN R3 ON R2.A3 = R3.A3 JOIN R4 ON R3.A4 = R4.A4

Requires PyMySQL (``pip install pymysql``) and a running MySQL server, 8.0.18
or later so that equi-joins can use hash joins.
"""

from __future__ import annotations

import argparse
import statistics
import time
from typing import Any, Sequence

from .types import Relation

DATABASE = "cs580_project"

LINE4_QUERY = (
    "SELECT R1.A1, R1.A2, R2.A3, R3.A4, R4.A5 "
    "FROM R1 JOIN R2 ON R1.A2 = R2.A2 "
    "JOIN R3 ON R2.A3 = R3.A3 "
    "JOIN R4 ON R3.A4 = R4.A4"
)

#: Table name -> its two column names.
LINE4_SCHEMAS = {"R1": ("A1", "A2"), "R2": ("A2", "A3"), "R3": ("A3", "A4"), "R4": ("A4", "A5")}

#: Table name -> the column that gets a secondary index in the "with index" configuration.
LINE4_INDEXES = {"R1": "A2", "R2": "A2", "R3": "A3", "R4": "A4"}


def add_connection_args(parser: argparse.ArgumentParser) -> None:
    """Add ``--host``, ``--port``, ``--user`` and ``--password`` to a parser."""
    group = parser.add_argument_group("MySQL connection")
    group.add_argument("--host", default="127.0.0.1")
    group.add_argument("--port", type=int, default=3306)
    group.add_argument("--user", default="root")
    group.add_argument("--password", default="", help="empty for a fresh Homebrew install")


def connect(args: argparse.Namespace) -> tuple[Any, Any]:
    """Connect with autocommit, create and select the project database.

    Returns:
        ``(connection, cursor)``.
    """
    try:
        import pymysql
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit("PyMySQL is missing: run `pip install pymysql` first.") from exc
    conn = pymysql.connect(host=args.host, port=args.port, user=args.user, password=args.password, autocommit=True)
    cur = conn.cursor()
    cur.execute(f"CREATE DATABASE IF NOT EXISTS {DATABASE}")
    cur.execute(f"USE {DATABASE}")
    return conn, cur


def server_version(cur: Any) -> str:
    cur.execute("SELECT VERSION()")
    return cur.fetchone()[0]


def _analyze(cur: Any, table: str) -> None:
    cur.execute(f"ANALYZE TABLE {table}")
    cur.fetchall()


def load_line4_tables(cur: Any, rels: Sequence[Relation]) -> None:
    """(Re)create tables R1..R4 without indexes, insert ``rels`` and collect statistics."""
    for (name, (a, b)), rel in zip(LINE4_SCHEMAS.items(), rels):
        cur.execute(f"DROP TABLE IF EXISTS {name}")
        cur.execute(f"CREATE TABLE {name} ({a} INT NOT NULL, {b} INT NOT NULL) ENGINE=InnoDB")
        cur.executemany(f"INSERT INTO {name} VALUES (%s, %s)", rel)
        _analyze(cur, name)


def add_line4_indexes(cur: Any) -> None:
    """Create a secondary index on every join column and refresh the statistics."""
    for table, col in LINE4_INDEXES.items():
        cur.execute(f"CREATE INDEX idx_{table}_{col} ON {table} ({col})")
    for table in LINE4_SCHEMAS:
        _analyze(cur, table)


def time_query(cur: Any, query: str, repeats: int, warmup: bool = False) -> tuple[list[tuple], float, list[float]]:
    """Time ``execute`` plus ``fetchall`` of ``query``.

    The times include sending the result to the client, which is negligible for
    the small outputs measured here.

    Returns:
        ``(rows of the last run, median seconds, all run times)``.
    """
    if warmup:
        cur.execute(query)
        cur.fetchall()
    times, rows = [], []
    for _ in range(repeats):
        start = time.perf_counter()
        cur.execute(query)
        rows = list(cur.fetchall())
        times.append(time.perf_counter() - start)
    return rows, statistics.median(times), times


def explain_tree(cur: Any, query: str) -> str:
    """The optimizer's plan (``EXPLAIN FORMAT=TREE``) without running the query."""
    cur.execute("EXPLAIN FORMAT=TREE " + query)
    return "\n".join(r[0] for r in cur.fetchall())


def explain_analyze(cur: Any, query: str) -> str:
    """The plan with actual row counts and times (``EXPLAIN ANALYZE``); runs the query."""
    cur.execute("EXPLAIN ANALYZE " + query)
    return "\n".join(r[0] for r in cur.fetchall())
