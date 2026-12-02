"""Problem 7: three ways to evaluate the cyclic "triangle + tail" query

    q(A1, ..., A10) :- R1(A1, A2), R2(A2, A3), R3(A1, A3),
                       R4(A3, A4), R5(A4, A5), ..., R10(A9, A10).

R1, R2 and R3 form a triangle on (A1, A2, A3), and R4..R10 form a path from A3
to A10. Its width parameters are rho* = 5 (AGM bound N^5), ghw = 2 and
fhw = 3/2. Both decompositions use the same tree, a path of bags:

    {A1, A2, A3} - {A3, A4} - {A4, A5} - ... - {A9, A10}

They differ only in how the root bag {A1, A2, A3} is computed.

Every function takes the ten relations as a dict keyed by atom number 1..10
(see :func:`cs580joins.datasets.load_q7_dataset`) and returns a list of
10-tuples ``(a1, ..., a10)``.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Collection, Iterable, Mapping

from .line_joins import hash_join, yannakakis_line
from .types import Q7Instance, Relation

#: Atom numbers of the tail path A3 - A4 - ... - A10.
Q7_TAIL = range(4, 11)


def adjacency(rel: Iterable[tuple[int, int]]) -> dict[int, set[int]]:
    """Index a binary relation as ``first attribute -> set of second attributes``."""
    idx: dict[int, set[int]] = defaultdict(set)
    for a, b in rel:
        idx[a].add(b)
    return idx


def intersect(*sets: Collection[int]) -> list[int]:
    """Intersect sets by scanning the smallest one and probing the others.

    This costs ``O(min |S_i|)`` hash probes, which is the property the
    worst-case optimality proof of GenericJoin relies on. The other arguments
    must support fast membership tests (sets or dict key views).
    """
    smallest = min(sets, key=len)
    others = [s for s in sets if s is not smallest]
    return [x for x in smallest if all(x in s for s in others)]


def _tail(R: Mapping[int, Relation]) -> list[Relation]:
    return [R[i] for i in Q7_TAIL]


# --------------------------------------------------------------------------
# GenericJoin
# --------------------------------------------------------------------------


def generic_join(R: Mapping[int, Relation]) -> Relation:
    """GenericJoin specialised to q with the variable order A1, A2, ..., A10.

    Each level binds the next variable to the values allowed by *every* atom
    that contains it, given the values already bound:

    * ``A1  ∈ π_A1 R1 ∩ π_A1 R3``
    * ``A2  ∈ R1[a1] ∩ π_A2 R2``
    * ``A3  ∈ R2[a2] ∩ R3[a1] ∩ π_A3 R4``
    * ``A_i ∈ R_i[a_{i-1}] ∩ π_{A_i} R_{i+1}`` for i = 4..9
    * ``A10 ∈ R10[a9]``

    Worst-case time ``Õ(N^ρ*) = Õ(N^5)``. Unlike a decomposition, GenericJoin
    does not cache the tail: it explores the tail again below every triangle
    that reaches the same A3 value. :func:`cs580joins.variable_orders.generic_join_order`
    implements the same algorithm for any variable order.
    """
    r1, r2, r3 = adjacency(R[1]), adjacency(R[2]), adjacency(R[3])
    tail = [adjacency(rel) for rel in _tail(R)]  # tail[0] is R4: A3 -> A4
    out = []

    def extend(prefix: tuple[int, ...], level: int, value: int) -> None:
        # Level j binds A_{j+4} through atom R_{j+4} (= tail[j]), given A_{j+3} = value.
        if level == len(tail):
            out.append(prefix)
            return
        candidates = tail[level].get(value)
        if not candidates:
            return
        if level + 1 < len(tail):
            nxt = intersect(candidates, tail[level + 1].keys())
        else:
            nxt = candidates
        for v in nxt:
            extend(prefix + (v,), level + 1, v)

    tail0_keys = tail[0].keys()
    for a1 in intersect(r1.keys(), r3.keys()):
        for a2 in intersect(r1[a1], r2.keys()):
            for a3 in intersect(r2[a2], r3[a1], tail0_keys):
                extend((a1, a2, a3), 0, a3)
    return out


# --------------------------------------------------------------------------
# Root bag {A1, A2, A3}
# --------------------------------------------------------------------------


def ghd_root_bag(R: Mapping[int, Relation]) -> Relation:
    """Root bag of the GHD of width 2: ``(R1 ⋈ R2)`` filtered by R3.

    The bag is covered by the two atoms R1 and R2, so it is computed by joining
    them, which can produce up to ``N^2`` tuples, and then keeping the tuples
    whose ``(a1, a3)`` is in R3. Cost ``O(N^2)``.
    """
    r3 = set(R[3])
    r12 = hash_join(R[1], R[2])  # (a1, a2, a3); up to N^2 tuples
    return [t for t in r12 if (t[0], t[2]) in r3]


def triangle_wcoj(R1: Relation, R2: Relation, R3: Relation) -> Relation:
    """All triangles ``(a1, a2, a3)``, with GenericJoin on the order A1, A2, A3.

    This is a worst-case optimal join, so it runs in ``O(N^{3/2})``: the
    fractional edge cover ``1/2 R1 + 1/2 R2 + 1/2 R3`` has weight 3/2.
    """
    r1, r2, r3 = adjacency(R1), adjacency(R2), adjacency(R3)
    out = []
    for a1 in intersect(r1.keys(), r3.keys()):
        for a2 in intersect(r1[a1], r2.keys()):
            for a3 in intersect(r2[a2], r3[a1]):
                out.append((a1, a2, a3))
    return out


# --------------------------------------------------------------------------
# Decomposition-based evaluation
# --------------------------------------------------------------------------


def ghd_join(R: Q7Instance) -> Relation:
    """Evaluate q with a generalized hypertree decomposition of width 2.

    1. Materialize the root bag with :func:`ghd_root_bag` in ``O(N^2)``.
    2. The bags now form an acyclic (path) query over the root bag and
       R4..R10, so run Yannakakis on it in ``O(N^2 + OUT)``.
    """
    return yannakakis_line([ghd_root_bag(R)] + _tail(R))


def fhd_join(R: Q7Instance) -> Relation:
    """Evaluate q with a fractional hypertree decomposition of width 3/2.

    Same tree as :func:`ghd_join`, but the root bag is computed with the
    worst-case optimal :func:`triangle_wcoj` in ``O(N^{3/2})``, so the total is
    ``O(N^{3/2} + OUT)``.
    """
    return yannakakis_line([triangle_wcoj(R[1], R[2], R[3])] + _tail(R))
