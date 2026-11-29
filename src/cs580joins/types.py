"""Type aliases shared by the package.

A *row* is a tuple of integers. A *relation* is a list of rows with set
semantics: the supplied datasets and all generators contain no duplicates, and
none of the algorithms introduce any.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

Row = Tuple[int, ...]
Relation = List[Row]

#: Relations of the Problem 7 query, keyed by atom number 1..10.
Q7Instance = Dict[int, Relation]
