"""Brute-force reference evaluators and random instances for the tests."""

from __future__ import annotations

import random

from cs580joins import nested_loop_join
from cs580joins.types import Q7Instance, Relation


def random_relation(n: int, domain: int, rng: random.Random) -> Relation:
    """Up to n distinct pairs over {0, ..., domain - 1}^2."""
    return list({(rng.randrange(domain), rng.randrange(domain)) for _ in range(n)})


def random_q7_instance(rng: random.Random, max_size: int = 18) -> Q7Instance:
    domain = rng.randrange(2, 6)
    return {i: random_relation(rng.randrange(0, max_size), domain, rng) for i in range(1, 11)}


def brute_line(rels: list[Relation]) -> list[tuple]:
    """k-line join by repeated nested-loop joins, sorted."""
    result = list(rels[0])
    for r in rels[1:]:
        result = nested_loop_join(result, r)
    return sorted(result)


def brute_triangles(R1: Relation, R2: Relation, R3: Relation) -> list[tuple]:
    s3 = set(R3)
    return sorted((a1, a2, a3) for (a1, a2) in R1 for (b2, a3) in R2 if a2 == b2 and (a1, a3) in s3)


def brute_q7(R: Q7Instance) -> list[tuple]:
    """Problem 7 query: all triangles, extended along the tail with nested-loop joins."""
    partial = brute_triangles(R[1], R[2], R[3])
    for i in range(4, 11):
        partial = nested_loop_join(partial, R[i])
    return sorted(partial)
