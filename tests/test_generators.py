"""The synthetic families must have the sizes their descriptions promise."""

from __future__ import annotations

import pytest

from cs580joins import binary_line_join, fhd_join, generic_join_order, hash_join, q7_atoms, triangle_wcoj
from cs580joins.generators import dangling_chain, selective_line, tail_reexploration, triangle_skew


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


@pytest.mark.parametrize("n", [10, 64, 101])
def test_triangle_skew(n):
    R, info = triangle_skew(n)
    assert _no_duplicates(R.values())
    assert all(len(r) == n for r in R.values())
    assert len(hash_join(R[1], R[2])) == info["r12"]
    assert len(triangle_wcoj(R[1], R[2], R[3])) == info["triangles"]
    assert len(fhd_join(R)) == info["out"]


@pytest.mark.parametrize("t", [1, 3, 8])
def test_tail_reexploration(t):
    R, info = tail_reexploration(t, m=4, f=3)
    assert _no_duplicates(R.values())
    assert len(fhd_join(R)) == info["out"]
    counts: dict[str, int] = {}
    generic_join_order(q7_atoms(R), [f"A{i}" for i in range(1, 11)], counts=counts)
    # GenericJoin binds every tail partial path (at A7) again for each of the t triangles.
    assert counts["A7"] == t * info["tail_partial_paths"]
