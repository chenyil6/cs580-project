"""The supplied datasets are intact and the saved outputs in results/ are reproducible."""

from __future__ import annotations

import pytest

from cs580joins import (
    fhd_join,
    hash_join,
    load_dataset,
    load_q7_dataset,
    load_relation,
    write_tuples,
    yannakakis_line,
)

DATASETS = ["problem1_hash_join", "problem4_random_4line", "problem5_selective_4line", "problem7_triangle_tail"]


@pytest.mark.parametrize("name", DATASETS)
def test_checksums_match_schema(data_dir, name):
    relations = load_dataset(data_dir / name, verify=True)
    assert relations and all(relations.values())


def _saved(path):
    return [tuple(int(x) for x in line.split()) for line in path.read_text().splitlines() if line]


def test_problem1_output(data_dir, results_dir):
    R = load_dataset(data_dir / "problem1_hash_join")
    out = hash_join(R["R1"], R["R2"])
    assert len(out) == 120_400
    assert sorted(out) == _saved(results_dir / "p1_output.txt")


@pytest.mark.parametrize(
    ("folder", "tag", "size"), [("problem4_random_4line", "p4", 193), ("problem5_selective_4line", "p5", 500)]
)
def test_line_outputs(data_dir, results_dir, folder, tag, size):
    R = load_dataset(data_dir / folder, ["R1", "R2", "R3", "R4"])
    out = yannakakis_line([R[n] for n in ["R1", "R2", "R3", "R4"]])
    assert len(out) == size
    assert sorted(out) == _saved(results_dir / f"{tag}_output.txt")


def test_problem7_output(data_dir, results_dir):
    out = fhd_join(load_q7_dataset(data_dir / "problem7_triangle_tail"))
    assert len(out) == 36
    assert sorted(out) == _saved(results_dir / "p7_output.txt")


def test_write_and_load_round_trip(tmp_path):
    rows = [(3, -1), (1, 2)]
    write_tuples(tmp_path / "R.txt", rows)
    assert (tmp_path / "R.txt").read_text() == "1 2\n3 -1\n"
    assert load_relation(tmp_path / "R.txt") == sorted(rows)


def test_verify_detects_a_modified_file(tmp_path, data_dir):
    folder = tmp_path / "ds"
    folder.mkdir()
    src = data_dir / "problem1_hash_join"
    (folder / "schema.json").write_text((src / "schema.json").read_text())
    (folder / "R1.txt").write_text((src / "R1.txt").read_text())
    lines = (src / "R2.txt").read_text().splitlines()
    (folder / "R2.txt").write_text("\n".join(lines[:-1] + ["123456 654321"]) + "\n")
    with pytest.raises(ValueError):
        load_dataset(folder, verify=True)
