"""Brute-force reference evaluators and random instances for the tests."""

from __future__ import annotations

import random

from cs580joins import nested_loop_join
from cs580joins.types import Relation


def random_relation(n: int, domain: int, rng: random.Random) -> Relation:
    """Up to n distinct pairs over {0, ..., domain - 1}^2."""
    return list({(rng.randrange(domain), rng.randrange(domain)) for _ in range(n)})


def brute_line(rels: list[Relation]) -> list[tuple]:
    """k-line join by repeated nested-loop joins, sorted."""
    result = list(rels[0])
    for r in rels[1:]:
        result = nested_loop_join(result, r)
    return sorted(result)
