"""Problems 1-3: hash join, Yannakakis and binary joins against brute force."""

from __future__ import annotations

import pytest

from cs580joins import (
    backward_semijoins,
    binary_line_join,
    forward_semijoins,
    full_reducer_line,
    hash_join,
    nested_loop_join,
    yannakakis_line,
)

from bruteforce import brute_line, random_relation


def test_hash_join_matches_nested_loop(rng):
    for _ in range(200):
        r1 = random_relation(rng.randrange(0, 40), rng.randrange(1, 15), rng)
        r2 = random_relation(rng.randrange(0, 40), rng.randrange(1, 15), rng)
        assert sorted(hash_join(r1, r2)) == sorted(nested_loop_join(r1, r2))


def test_hash_join_extends_wide_left_input():
    left = [(1, 2, 3), (4, 5, 6)]
    right = [(3, 7), (3, 8), (9, 9)]
    assert sorted(hash_join(left, right)) == [(1, 2, 3, 7), (1, 2, 3, 8)]


def test_hash_join_empty_inputs():
    assert hash_join([], [(1, 2)]) == []
    assert hash_join([(1, 2)], []) == []


@pytest.mark.parametrize("k", range(2, 11))
def test_line_joins_match_brute_force(rng, k):
    for _ in range(40):
        domain = rng.randrange(2, 8)
        rels = [random_relation(rng.randrange(0, 25), domain, rng) for _ in range(k)]
        expected = brute_line(rels)
        assert sorted(yannakakis_line(rels)) == expected
        assert sorted(binary_line_join(rels)) == expected


@pytest.mark.parametrize("k", range(2, 11))
def test_yannakakis_intermediates_bounded_by_output(rng, k):
    for _ in range(20):
        rels = [random_relation(30, 6, rng) for _ in range(k)]
        sizes: list[int] = []
        out = yannakakis_line(rels, sizes)
        assert len(sizes) == k - 1
        assert all(s <= len(out) for s in sizes)


@pytest.mark.parametrize("k", [2, 4, 7])
def test_full_reducer_leaves_no_dangling_tuples(rng, k):
    for _ in range(30):
        rels = [random_relation(25, 5, rng) for _ in range(k)]
        reduced = full_reducer_line(rels)
        out = brute_line(rels)
        # A tuple of R_i survives iff it is the projection of some output tuple on (A_i, A_{i+1}).
        for i, rel in enumerate(reduced):
            assert set(rel) == {(t[i], t[i + 1]) for t in out}


def test_semijoin_passes_do_not_modify_inputs(rng):
    rels = [random_relation(20, 4, rng) for _ in range(4)]
    copies = [list(r) for r in rels]
    backward_semijoins(forward_semijoins(rels))
    yannakakis_line(rels)
    assert rels == copies


def test_binary_join_reports_intermediate_sizes():
    rels = [[(1, 1), (2, 1)], [(1, 5), (1, 6)], [(5, 9)]]
    sizes: list[int] = []
    assert sorted(binary_line_join(rels, sizes)) == [(1, 1, 5, 9), (2, 1, 5, 9)]
    assert sizes == [4, 2]  # R1 ⋈ R2 has 4 tuples, 2 of them dangling
