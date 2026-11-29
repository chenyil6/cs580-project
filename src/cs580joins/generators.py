"""Synthetic line-join instance families for scaling experiments.

``selective_line`` isolates heavy hitters and dangling tuples in a 4-line join.
``dangling_chain`` grows a dangling block exponentially with the path length.
Relations use set semantics. Values in different blocks are separated by M.
"""

from __future__ import annotations

from .types import Relation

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
