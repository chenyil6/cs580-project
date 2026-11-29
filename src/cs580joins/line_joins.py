"""Join algorithms for line (path) queries: Problems 1, 2 and 3.

A k-line join is

    q(A1, ..., A_{k+1}) :- R1(A1, A2), R2(A2, A3), ..., Rk(Ak, A_{k+1}).

Every function takes relations as lists of integer tuples. The first relation
may have any arity, because the running result of a left-deep plan is passed
back in as the left input; its *last* attribute is the one that joins the next
relation. All other relations are binary.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

from .types import Relation

# --------------------------------------------------------------------------
# Problem 1: hash join
# --------------------------------------------------------------------------


def hash_join(left: Relation, right: Relation) -> Relation:
    """Equi-join ``left`` with the binary relation ``right`` on ``left[-1] == right[0]``.

    Build phase: hash every tuple ``t`` of ``right`` under its key ``t[0]``, so
    that ``h[b] = {t in right | t[0] = b}``. Probe phase: for every tuple ``t'``
    of ``left``, look up ``h[t'[-1]]`` and emit ``t'`` extended with the second
    attribute of each match. The cost is ``O(|left| + |right| + |output|)``.

    For Problem 1, ``left`` is R1(A, B) and ``right`` is R2(B, C), and the
    result is q(A, B, C). The binary-join plan of Problem 3 calls it with the
    running result ``R_{1..i}`` as ``left``.
    """
    h = defaultdict(list)
    for t in right:  # build: O(|right|)
        h[t[0]].append(t)
    out = []
    for t_prime in left:  # probe: O(|left| + |output|)
        matches = h.get(t_prime[-1])
        if matches:
            for t in matches:
                out.append(t_prime + (t[1],))
    return out


def nested_loop_join(left: Relation, right: Relation) -> Relation:
    """Same result as :func:`hash_join` in ``O(|left| * |right|)``; used only as a reference."""
    return [lt + (rt[1],) for lt in left for rt in right if lt[-1] == rt[0]]


# --------------------------------------------------------------------------
# Problem 3: left-deep plan of binary joins
# --------------------------------------------------------------------------


def binary_line_join(rels: Sequence[Relation], intermediate_sizes: list[int] | None = None) -> Relation:
    """Evaluate a line join with the left-deep plan ``((R1 ⋈ R2) ⋈ R3) ⋈ ...``.

    Every step is a :func:`hash_join`. The intermediate results are not bounded
    by the output size: dangling tuples are joined and only discarded later.

    Args:
        rels: ``[R1, R2, ..., Rk]``.
        intermediate_sizes: If a list is given, the size of every intermediate
            result ``R_{1..i}`` (i = 2..k) is appended to it.
    """
    result = list(rels[0])
    for rel in rels[1:]:
        result = hash_join(result, rel)
        if intermediate_sizes is not None:
            intermediate_sizes.append(len(result))
    return result


# --------------------------------------------------------------------------
# Problem 2: Yannakakis for line joins
# --------------------------------------------------------------------------


def forward_semijoins(rels: Sequence[Relation]) -> list[Relation]:
    """Left-to-right semijoin pass: ``R_{i+1} := R_{i+1} ⋉ R_i`` for i = 1..k-1.

    Each semijoin builds a hash set of join values and filters, in ``O(N)``.
    The input lists are not modified.
    """
    rs = [list(r) for r in rels]
    for i in range(1, len(rs)):
        keys = {t[-1] for t in rs[i - 1]}
        rs[i] = [t for t in rs[i] if t[0] in keys]
    return rs


def backward_semijoins(rels: Sequence[Relation]) -> list[Relation]:
    """Right-to-left semijoin pass: ``R_i := R_i ⋉ R_{i+1}`` for i = k-1..1."""
    rs = [list(r) for r in rels]
    for i in range(len(rs) - 2, -1, -1):
        keys = {t[0] for t in rs[i + 1]}
        rs[i] = [t for t in rs[i] if t[-1] in keys]
    return rs


def full_reducer_line(rels: Sequence[Relation]) -> list[Relation]:
    """Yannakakis' full reducer for a line join: a forward then a backward pass.

    The join tree of a line join is the path R1 - R2 - ... - Rk. After both
    passes the instance is globally consistent: every remaining tuple takes
    part in at least one output tuple, so no dangling tuples are left.
    """
    return backward_semijoins(forward_semijoins(rels))


def yannakakis_line(rels: Sequence[Relation], intermediate_sizes: list[int] | None = None) -> Relation:
    """Evaluate a line join with the Yannakakis algorithm in ``O(N + OUT)``.

    1. Remove all dangling tuples with :func:`full_reducer_line` (``O(N)``).
    2. Join left to right with :func:`binary_line_join`. On the reduced,
       globally consistent instance every partial result ``R_{1..i}`` is a
       projection of the output, so ``|R_{1..i}| <= OUT`` and this phase costs
       ``O(N + OUT)``.

    The bound treats the number of atoms k (at most 10 here) as a constant.

    Args:
        rels: ``[R1, R2, ..., Rk]``.
        intermediate_sizes: As in :func:`binary_line_join`, for the join phase.
    """
    reduced = full_reducer_line(rels)
    return binary_line_join(reduced, intermediate_sizes)
