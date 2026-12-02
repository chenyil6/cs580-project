"""GenericJoin over binary atoms with an arbitrary variable order.

The analysis experiments use it to measure how much the variable order changes
the work GenericJoin does on the Problem 7 query. The worst-case bound
``Õ(N^ρ*)`` holds for every order, but the actual number of partial bindings
can differ by orders of magnitude between orders.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Mapping, Sequence

from .types import Relation, Row

#: An atom ``(u, v, rel)``: two variable names and a binary relation over them.
Atom = tuple[str, str, Relation]

#: The variables of the Problem 7 query in their natural order.
Q7_VARS = [f"A{i}" for i in range(1, 11)]


class BudgetExceeded(Exception):
    """Raised by :func:`generic_join_order` when the binding budget is used up."""


def generic_join_order(
    atoms: Sequence[Atom],
    order: Sequence[str],
    counts: dict[str, int] | None = None,
    budget: int | None = None,
) -> list[Row]:
    """Evaluate the natural join of binary atoms with GenericJoin.

    Variables are bound one at a time in ``order``. The candidates for a
    variable are the intersection, over every atom that contains it, of the
    values that atom allows: if the atom's other variable is already bound, its
    neighbours of that value, otherwise its projection on this variable. The
    intersection scans the smallest candidate set.

    Args:
        atoms: The atoms ``(u, v, rel)`` of the query.
        order: All variable names, in the order they are bound.
        counts: If a dict is given, it is filled with the number of bindings
            created for each variable (the work done at each level).
        budget: If given, stop with :class:`BudgetExceeded` once more than this
            many bindings have been created in total.

    Returns:
        The output tuples, with columns in the order of ``order``. Use
        :func:`reorder` to permute them into another column order.
    """
    # Index every atom in both directions, plus its two projections.
    fwd, bwd, proj_u, proj_v = [], [], [], []
    for _u, _v, rel in atoms:
        f, b = defaultdict(set), defaultdict(set)
        for x, y in rel:
            f[x].add(y)
            b[y].add(x)
        fwd.append(f)
        bwd.append(b)
        proj_u.append(set(f))
        proj_v.append(set(b))

    pos = {var: i for i, var in enumerate(order)}
    # plan[level] lists, for the variable bound at that level, the atoms that
    # contain it as (atom index, role of the variable, the atom's other variable).
    plan = []
    for var in order:
        constraints = []
        for a, (u, v, _) in enumerate(atoms):
            if var == u:
                constraints.append((a, "u", v))
            elif var == v:
                constraints.append((a, "v", u))
        plan.append(constraints)

    if counts is not None:
        for var in order:
            counts.setdefault(var, 0)
    total = 0
    out: list[Row] = []
    binding: list[int | None] = [None] * len(order)

    def candidates(level: int) -> list[int]:
        sets = []
        for a, role, other in plan[level]:
            if pos[other] < level:  # the other variable is already bound
                value = binding[pos[other]]
                s = (fwd[a] if role == "v" else bwd[a]).get(value)
                if not s:
                    return []
                sets.append(s)
            else:  # not bound yet: use the projection on this variable
                sets.append(proj_v[a] if role == "v" else proj_u[a])
        smallest = min(sets, key=len)
        others = [s for s in sets if s is not smallest]
        return [x for x in smallest if all(x in s for s in others)]

    def recurse(level: int) -> None:
        nonlocal total
        if level == len(order):
            out.append(tuple(binding))
            return
        var = order[level]
        for x in candidates(level):
            binding[level] = x
            total += 1
            if counts is not None:
                counts[var] += 1
            if budget is not None and total > budget:
                raise BudgetExceeded
            recurse(level + 1)

    recurse(0)
    return out


def q7_atoms(R: Mapping[int, Relation]) -> list[Atom]:
    """The ten atoms of the Problem 7 query as ``(u, v, relation)``."""
    names = [("A1", "A2"), ("A2", "A3"), ("A1", "A3")] + [(f"A{i}", f"A{i + 1}") for i in range(3, 10)]
    return [(u, v, R[i + 1]) for i, (u, v) in enumerate(names)]


def reorder(rows: Sequence[Row], order: Sequence[str], target: Sequence[str] = Q7_VARS) -> list[Row]:
    """Permute rows whose columns follow ``order`` into the column order ``target``."""
    idx = [list(order).index(v) for v in target]
    return [tuple(r[i] for i in idx) for r in rows]
