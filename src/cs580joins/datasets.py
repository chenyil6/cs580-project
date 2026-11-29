"""Reading and writing relations in the project's plain-text format.

Each relation is stored in its own file ``R<i>.txt`` with two space-separated
signed integers per line and no header. Every dataset folder also contains a
``schema.json`` that lists the files, their attributes, their row counts and
their SHA-256 checksums.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, Sequence

from .types import Q7Instance, Relation, Row


def load_relation(path: str | Path) -> Relation:
    """Load one relation file: two integers per non-empty line, no header."""
    rows: Relation = []
    with open(path) as f:
        for line in f:
            if line.strip():
                a, b = line.split()
                rows.append((int(a), int(b)))
    return rows


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_dataset(
    folder: str | Path,
    names: Sequence[str] | None = None,
    verify: bool = False,
) -> dict[str, Relation]:
    """Load the relations of a dataset folder, keyed by name (``"R1"``, ...).

    Args:
        folder: Dataset folder, e.g. ``data/problem5_selective_4line``.
        names: Relation names to load. Defaults to every file listed in the
            folder's ``schema.json``, in the order listed there.
        verify: If true, check each file's row count and SHA-256 checksum
            against ``schema.json`` and raise ``ValueError`` on a mismatch.
    """
    folder = Path(folder)
    schema_path = folder / "schema.json"
    schema = json.loads(schema_path.read_text()) if schema_path.exists() else {"relations": []}
    by_name = {Path(r["file"]).stem: r for r in schema["relations"]}
    if names is None:
        names = list(by_name)

    relations = {}
    for name in names:
        path = folder / f"{name}.txt"
        relation = load_relation(path)
        if verify:
            meta = by_name.get(name)
            if meta is None:
                raise ValueError(f"{path} is not listed in {schema_path}")
            if len(relation) != meta["rows"]:
                raise ValueError(f"{path}: expected {meta['rows']} rows, found {len(relation)}")
            if _sha256(path) != meta["sha256"]:
                raise ValueError(f"{path}: SHA-256 checksum does not match {schema_path}")
        relations[name] = relation
    return relations


def load_q7_dataset(folder: str | Path, verify: bool = False) -> Q7Instance:
    """Load the ten relations of the Problem 7 query, keyed by atom number 1..10."""
    named = load_dataset(folder, [f"R{i}" for i in range(1, 11)], verify=verify)
    return {i: named[f"R{i}"] for i in range(1, 11)}


def write_tuples(path: str | Path, rows: Iterable[Row]) -> None:
    """Write rows in sorted order, one space-separated row per line."""
    with open(path, "w") as f:
        for row in sorted(rows):
            f.write(" ".join(map(str, row)) + "\n")
