"""Size and output checks for synthetic line-join families."""

from __future__ import annotations

import pytest

from cs580joins import binary_line_join
from cs580joins.generators import dangling_chain, selective_line


def _no_duplicates(rels):
    return all(len(set(r)) == len(r) for r in rels)


@pytest.mark.parametrize("d", [1, 5, 30])
def test_selective_line(d):
    rels, info = selective_line(d)
    sizes: list[int] = []
    out = binary_line_join(rels, sizes)
    assert _no_duplicates(rels)
    assert all(len(r) == info["N"] for r in rels)
    assert len(out) == info["out"]
    assert sizes[0] == info["r12"]


@pytest.mark.parametrize("k", [2, 3, 6])
def test_dangling_chain(k):
    rels, info = dangling_chain(k, b=3, light=50)
    sizes: list[int] = []
    out = binary_line_join(rels, sizes)
    assert _no_duplicates(rels)
    assert len(out) == info["out"]
    # The block part of R_{1..i} has b^(i+1) tuples (i = 2..k-1); the last join drops all of them.
    assert sizes[:-1] == [info["light"] + 3 ** (i + 1) for i in range(2, k)]
