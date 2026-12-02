"""Synthetic instance families used by the scaling experiments.

Each family isolates one effect and grows one parameter while keeping the
output small, so that the measured time reflects the work an algorithm does
beyond producing the output:

=====================  ==========================================  =========================
Family                 Effect                                      Query
=====================  ==========================================  =========================
``selective_line``     heavy hitters blow up ``R1 ⋈ R2``           4-line join
``dangling_chain``     dangling part grows exponentially in k      k-line join, k = 2..10
``triangle_skew``      ``|R1 ⋈ R2| = N^2/4`` but few triangles     triangle + tail (P7)
``tail_reexploration`` many triangles share one tail that dies     triangle + tail (P7)
=====================  ==========================================  =========================

Every generator returns the relations (lists of integer pairs, no duplicates)
together with a dict that describes the instance: its parameters, the size N of
each relation, and the exact output size ``out``. Values that must not join are
kept apart by adding multiples of the large offset :data:`M`.
"""

from __future__ import annotations

from .types import Q7Instance, Relation

#: Offset between value "namespaces"; values from different blocks never collide.
M = 10_000_000


def selective_line(d: int, heavy: int = 10, light: int = 500) -> tuple[list[Relation], dict]:
    """4-line instance with ``heavy`` heavy hitters of degree ``d``; generalizes Problem 5.

    * ``light`` one-to-one chains survive the whole join, so ``OUT = light``.
    * Each of the ``heavy`` values of A2 appears in ``d`` tuples of R1 and ``d``
      tuples of R2, so ``|R1 ⋈ R2| = light + heavy * d^2``.
    * R3 continues every A3 value, but R4 only continues the light chains (it is
      padded with tuples that never join), so every heavy tuple is dangling.

    Every relation has ``N = light + heavy * d`` tuples. With the defaults,
    ``d = 450`` reproduces the sizes of the supplied Problem 5 dataset.
    """
    R1, R2, R3, R4 = [], [], [], []
    for i in range(light):
        R1.append((1 * M + i, i))
        R2.append((i, 3 * M + i))
        R3.append((3 * M + i, 5 * M + i))
        R4.append((5 * M + i, 7 * M + i))
    for j in range(heavy):
        h = -1 - j  # the j-th heavy value of A2
        for t in range(d):
            x = j * d + t
            R1.append((2 * M + x, h))
            R2.append((h, 4 * M + x))
            R3.append((4 * M + x, 6 * M + x))
            R4.append((8 * M + x, 9 * M + x))  # padding that never joins
    info = {
        "d": d,
        "heavy": heavy,
        "light": light,
        "N": light + heavy * d,
        "out": light,
        "r12": light + heavy * d * d,
    }
    return [R1, R2, R3, R4], info


def dangling_chain(k: int, b: int = 4, light: int = 1000) -> tuple[list[Relation], dict]:
    """k-line instance whose dangling part grows exponentially with k.

    Every relation holds ``light`` one-to-one chains (``OUT = light``). Every
    relation except the last also holds a complete bipartite block
    ``B_i × B_{i+1}`` with ``|B_i| = b``, so the binary-join plan builds
    ``b^(i+1)`` block tuples in ``R_{1..i}``. The last relation has no block
    (it is padded with non-joining tuples instead), so all of them are dangling.
    """
    rels = []
    for i in range(1, k + 1):
        rel = [(i * M + x, (i + 1) * M + x) for x in range(light)]
        if i < k:  # the block B_i x B_{i+1}
            rel += [(-(i * 100 + y), -((i + 1) * 100 + z)) for y in range(b) for z in range(b)]
        else:  # padding of the same size that never joins
            rel += [(-(90 * M + y * b + z), -(91 * M + y * b + z)) for y in range(b) for z in range(b)]
        rels.append(rel)
    return rels, {"k": k, "b": b, "light": light, "out": light}


def triangle_skew(n: int) -> tuple[Q7Instance, dict]:
    """Triangle + tail instance with ``|R1 ⋈ R2| = n^2/4`` but only ``n/2`` triangles.

    R1 has ``n/2`` tuples ``(i, 0)`` and R2 has ``n/2`` tuples ``(0, j)``, so
    the value ``A2 = 0`` is heavy on both sides of ``R1 ⋈ R2``. ``R3 = {(i, i)}``
    closes the ``n/2`` triangles ``(i, 0, i)``, and the tail R4..R10 is an
    identity chain on their A3 values, so ``OUT = n/2``. Every relation is padded
    to ``n`` tuples with values that never join.
    """
    half = n // 2
    R = {}
    R[1] = [(i, 0) for i in range(half)] + [(M + i, M + i) for i in range(n - half)]
    R[2] = [(0, j) for j in range(half)] + [(2 * M + j, 2 * M + j) for j in range(n - half)]
    R[3] = [(i, i) for i in range(half)] + [(3 * M + i, 3 * M + i) for i in range(n - half)]
    for r in range(4, 11):
        R[r] = [(i, i) for i in range(half)] + [(r * M + i, r * M + i) for i in range(n - half)]
    return R, {"N": n, "triangles": half, "r12": half * half, "out": half}


def tail_reexploration(t: int, m: int = 20, f: int = 10) -> tuple[Q7Instance, dict]:
    """``t`` triangles that share one A3 value, followed by a fan-out tail that dies.

    The triangles are ``(s, M + s, 0)`` for ``s < t``, so they all meet the
    tail at ``A3 = 0``. From there the tail has ``m`` values of A4; R5 and R7
    each fan out by a factor ``f``, which gives ``m * f * f`` partial paths that
    reach A7 (and, one-to-one, A8). R9 continues only one of them, so ``OUT = t``.

    A decomposition reduces the tail once. GenericJoin explores all ``m * f * f``
    partial paths again below every triangle, so its work grows linearly in t.
    """
    R = {1: [], 2: [], 3: []}
    for s in range(t):
        R[1].append((s, M + s))  # (A1, A2)
        R[2].append((M + s, 0))  # (A2, A3), A3 = 0 is the shared value
        R[3].append((s, 0))  # (A1, A3)
    R[4] = [(0, 4 * M + x) for x in range(m)]  # A3 -> A4
    R[5] = [(4 * M + x, 5 * M + x * f + y) for x in range(m) for y in range(f)]  # fan-out by f
    R[6] = [(5 * M + v, 6 * M + v) for v in range(m * f)]  # one-to-one
    R[7] = [(6 * M + v, 7 * M + v * f + y) for v in range(m * f) for y in range(f)]  # fan-out by f
    R[8] = [(7 * M + w, 8 * M + w) for w in range(m * f * f)]  # one-to-one
    R[9] = [(8 * M + 0, 9 * M)]  # only one partial path survives
    R[10] = [(9 * M, 10 * M)]
    return R, {"t": t, "m": m, "f": f, "tail_partial_paths": m * f * f, "out": t}
