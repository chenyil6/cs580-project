"""Problem 7: GenericJoin (fixed and arbitrary orders), GHD and FHD against brute force."""

from __future__ import annotations

import random

import pytest

from cs580joins import (
    Q7_VARS,
    BudgetExceeded,
    fhd_join,
    generic_join,
    generic_join_order,
    ghd_join,
    ghd_root_bag,
    intersect,
    q7_atoms,
    reorder,
    triangle_wcoj,
)

from bruteforce import brute_q7, brute_triangles, random_q7_instance, random_relation


def test_intersect_scans_smallest_set():
    assert sorted(intersect({1, 2, 3, 4}, {2, 4, 6}, {4, 2})) == [2, 4]
    assert intersect({1}, set()) == []


def test_triangles_match_brute_force(rng):
    for _ in range(100):
        d = rng.randrange(2, 7)
        r1, r2, r3 = (random_relation(rng.randrange(0, 30), d, rng) for _ in range(3))
        expected = brute_triangles(r1, r2, r3)
        assert sorted(triangle_wcoj(r1, r2, r3)) == expected
        assert sorted(ghd_root_bag({1: r1, 2: r2, 3: r3})) == expected


@pytest.mark.parametrize("algorithm", [generic_join, ghd_join, fhd_join])
def test_q7_algorithms_match_brute_force(rng, algorithm):
    for _ in range(60):
        R = random_q7_instance(rng)
        assert sorted(algorithm(R)) == brute_q7(R)


def _connected_orders(rng: random.Random, count: int) -> list[list[str]]:
    neighbours = {v: set() for v in Q7_VARS}
    for u, v, _ in q7_atoms({i: [] for i in range(1, 11)}):
        neighbours[u].add(v)
        neighbours[v].add(u)
    orders = []
    for _ in range(count):
        order = [rng.choice(Q7_VARS)]
        while len(order) < len(Q7_VARS):
            frontier = sorted({w for v in order for w in neighbours[v]} - set(order))
            order.append(rng.choice(frontier))
        orders.append(order)
    return orders


def test_generic_join_order_is_correct_for_every_order(rng):
    orders = [Q7_VARS, list(reversed(Q7_VARS)), sorted(Q7_VARS, key=lambda v: rng.random())]
    orders += _connected_orders(rng, 10)
    for _ in range(30):
        R = random_q7_instance(rng)
        expected = brute_q7(R)
        for order in orders:
            out = generic_join_order(q7_atoms(R), order)
            assert sorted(reorder(out, order)) == expected


def test_generic_join_order_counts_and_budget(rng):
    R = random_q7_instance(rng, max_size=40)
    counts: dict[str, int] = {}
    out = generic_join_order(q7_atoms(R), Q7_VARS, counts=counts)
    assert set(counts) == set(Q7_VARS)
    assert counts["A10"] == len(out)  # every binding of the last variable is an output tuple
    total = sum(counts.values())
    if total > 0:
        with pytest.raises(BudgetExceeded):
            generic_join_order(q7_atoms(R), Q7_VARS, budget=total - 1)
