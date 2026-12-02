"""Join algorithms and experiments for the CS 580 project (UIC, Fall 2026).

The package implements, in pure Python:

* a hash join (Problem 1),
* the Yannakakis algorithm for k-line joins (Problem 2),
* a left-deep plan of binary hash joins (Problem 3),
* GenericJoin, a GHD-based and an FHD-based evaluation of the cyclic
  "triangle + tail" query (Problem 7),

plus the synthetic instance generators and helpers used by the experiments in
``experiments/``. Relations are lists of integer tuples with set semantics.
"""

from .cyclic import (
    Q7_TAIL,
    adjacency,
    fhd_join,
    generic_join,
    ghd_join,
    ghd_root_bag,
    intersect,
    triangle_wcoj,
)
from .datasets import load_dataset, load_q7_dataset, load_relation, write_tuples
from .line_joins import (
    backward_semijoins,
    binary_line_join,
    forward_semijoins,
    full_reducer_line,
    hash_join,
    nested_loop_join,
    yannakakis_line,
)
from .timing import machine_info, time_it, timed
from .variable_orders import Q7_VARS, BudgetExceeded, generic_join_order, q7_atoms, reorder

__version__ = "1.0.0"

__all__ = [
    "Q7_TAIL",
    "Q7_VARS",
    "BudgetExceeded",
    "adjacency",
    "backward_semijoins",
    "binary_line_join",
    "fhd_join",
    "forward_semijoins",
    "full_reducer_line",
    "generic_join",
    "generic_join_order",
    "ghd_join",
    "ghd_root_bag",
    "hash_join",
    "intersect",
    "load_dataset",
    "load_q7_dataset",
    "load_relation",
    "machine_info",
    "nested_loop_join",
    "q7_atoms",
    "reorder",
    "time_it",
    "timed",
    "triangle_wcoj",
    "write_tuples",
    "yannakakis_line",
]
