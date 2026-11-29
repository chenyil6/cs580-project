# Dangling Tuples, Join Orders, and Decomposition Width

![python](https://img.shields.io/badge/python-3.9%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

An experimental study of join algorithms on line joins and on a cyclic query.
It is the course project (Option iv) of **CS 580: Query Processing on Database
Systems** at the University of Illinois Chicago, Fall 2026.

The algorithms are implemented in pure Python with hash tables and no third-party
dependencies:

| Problem | Algorithm | Bound | Function |
| --- | --- | --- | --- |
| P1 | Hash join | `O(N + OUT)` | `hash_join` |
| P2 | Yannakakis for k-line joins (k ≤ 10) | `O(N + OUT)` | `yannakakis_line` |
| P3 | Left-deep plan of binary hash joins | unbounded intermediates | `binary_line_join` |
| P6 | The same 4-line join on MySQL, with and without indexes | – | `experiments/run_p6_mysql.py` |
| P7 | GenericJoin (worst-case optimal) | `Õ(N^ρ*) = Õ(N^5)` | `generic_join` |
| P7 | Generalized hypertree decomposition, width 2 | `O(N^2 + OUT)` | `ghd_join` |
| P7 | Fractional hypertree decomposition, width 3/2 | `O(N^1.5 + OUT)` | `fhd_join` |

The P7 query is a triangle with a 7-atom tail:

```
q(A1..A10) :- R1(A1,A2), R2(A2,A3), R3(A1,A3), R4(A3,A4), R5(A4,A5), ..., R10(A9,A10)
```

## Main results

Supplied datasets, Apple M1 Pro, Python 3.11, MySQL 26.10. Times are medians of
5 runs and exclude loading.

| Dataset | Output | Yannakakis (P2) | Binary joins (P3) | MySQL, no index | MySQL, index |
| --- | ---: | ---: | ---: | ---: | ---: |
| random 4-line (P4) | 193 | 0.37 ms | 0.44 ms | – | – |
| selective 4-line (P5/P6) | 500 | 1.83 ms | 610 ms | 664 ms | 17.7 ms |

| Dataset | Output | GenericJoin | GHD (width 2) | FHD (width 3/2) |
| --- | ---: | ---: | ---: | ---: |
| triangle + tail (P7) | 36 | 2,559 ms | 4.51 ms | 1.15 ms |

* On the selective dataset, binary joins materialize 2,025,500 intermediate
  tuples for 500 answers. Yannakakis removes these dangling tuples first and is
  334× faster. Across two synthetic families, binary-join time is close to
  linear in the number of intermediate tuples, at about 148 ns per tuple.
* Without indexes MySQL runs the same left-deep hash-join plan as P3 and grows
  the same way. Its hash joins also spill to disk once the build side outgrows
  the 256 KiB join buffer. With indexes it picks a join order that avoids the
  blow-up.
* On the cyclic query, FHD beats GHD as the widths predict: the empirical
  scaling is N^1.0 vs. N^2.0 on a skewed family. GenericJoin's work depends on
  the variable order: across 23 orders it varies by 7,264×, while its
  worst-case bound is the same for every order.

## Repository layout

```
├── src/cs580joins/          the library (standard library only)
│   ├── line_joins.py        P1 hash join, P2 Yannakakis, P3 binary joins
│   ├── cyclic.py            P7: GenericJoin, GHD- and FHD-based evaluation
│   ├── variable_orders.py   GenericJoin for binary atoms under any variable order
│   ├── generators.py        synthetic instance families for the scaling experiments
│   ├── datasets.py          reading/writing relations, checksum verification
│   ├── timing.py            timing helpers, machine description
│   └── mysql_utils.py       loading tables, timing queries, EXPLAIN (needs PyMySQL)
├── experiments/
│   ├── run_experiments.py   P1, P4, P5, P7 on the supplied data     -> results/
│   ├── run_p6_mysql.py      P6 on MySQL                             -> results/p6_*
│   ├── run_analysis.py      phases, variable orders, scaling families -> results/analysis/
│   ├── run_join_buffer.py   MySQL join-buffer spill experiment      -> results/analysis/
│   └── make_figures.py      figures of the report                   -> report/figures/
├── tests/                   pytest suite (brute-force checks, dataset regression tests)
├── data/                    the four supplied datasets, with schema.json and SHA-256 checksums
└── results/                 the measurements reported in the paper (M1 Pro)
```

## Quick start

Python 3.9 or later. The algorithms need nothing else. PyMySQL is needed for the
MySQL experiments, matplotlib for the figures, and pytest for the tests.

```bash
git clone <this repository> && cd <repository>
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"          # or: pip install pytest pymysql matplotlib

pytest                           # 55 tests, well under a minute
python experiments/run_experiments.py
```

The scripts also run from a fresh clone without `pip install -e .`, because each
script adds `src/` to the import path.

Use the library directly:

```python
from cs580joins import load_dataset, yannakakis_line, binary_line_join

R = load_dataset("data/problem5_selective_4line", verify=True)
rels = [R["R1"], R["R2"], R["R3"], R["R4"]]

sizes = []
binary_line_join(rels, sizes)    # sizes == [2025500, 2025500, 500]
out = yannakakis_line(rels)      # 500 tuples (a1, ..., a5)
```

## Reproducing the experiments

| Step | Command | Writes |
| --- | --- | --- |
| Tests | `pytest` | – |
| P1, P4, P5, P7 | `python experiments/run_experiments.py` | `results/summary.{json,txt}`, `results/p*_output.txt` |
| P6 (MySQL) | `python experiments/run_p6_mysql.py` | `results/p6_summary.json`, `results/p6_explain.txt` |
| Analysis | `python experiments/run_analysis.py` (`--no-mysql` to skip MySQL) | `results/analysis/*.json` |
| Join buffer | `python experiments/run_join_buffer.py` | `results/analysis/join_buffer.json` |
| Figures | `python experiments/make_figures.py` | `report/figures/*.{pdf,png}` |

`make all` runs every step in this order, and `make help` lists the targets.
Every script prints its options with `--help`.

**MySQL.** The MySQL scripts need MySQL 8.0.18 or later, the first version
with hash joins. They connect to `root@127.0.0.1:3306` with an empty password by
default; use `--user`/`--password`/`--host`/`--port` to change that. On macOS:

```bash
brew install mysql && brew services start mysql
python experiments/run_p6_mysql.py            # add --password '...' if root has one
```

The scripts create and overwrite the tables `R1`–`R4` in a database named
`cs580_project`. The join-buffer experiment changes `join_buffer_size` for its
own session only and leaves the global configuration untouched.

**Methodology.** Timings exclude data loading and generation. `run_experiments.py`
reports the median of 5 runs. The analysis experiments run once untimed as a
warm-up, then report the median of 5 runs (21 for the phase breakdown) and store
every run, so that the figures can show min–max error bars. Every script checks
that all algorithms return the same tuples before it saves a time. MySQL times
are `execute` plus `fetchall` through PyMySQL.

## Data format

Each dataset folder contains one file per relation, `R<i>.txt`, with two
space-separated signed integers per line and no header. Relations have set
semantics. `schema.json` lists each file's attributes, row count and SHA-256
checksum, and `load_dataset(..., verify=True)` checks them.

| Folder | Relations | Used by |
| --- | --- | --- |
| `problem1_hash_join` | R1(A,B), R2(B,C), 1,000 rows each | P1 |
| `problem4_random_4line` | R1–R4, random 4-line join | P4 |
| `problem5_selective_4line` | R1–R4, heavy hitters, output 500 | P5, P6 |
| `problem7_triangle_tail` | R1–R10, triangle + tail | P7 |

The datasets were provided with the course project.

## Authors

Dehai Min, Huiyi Chen, and Weihao Liu (University of Illinois Chicago).
Course: CS 580, taught by Prof. Stavros Sintos.

## License

[MIT](LICENSE)
