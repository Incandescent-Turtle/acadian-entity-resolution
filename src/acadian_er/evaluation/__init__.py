"""Retrieval metrics (Recall@K, MRR) and per-tier report tables."""

from .metrics import rank_of_target, summarise
from .bootstrap import PAIRED_COMPARISONS, bootstrap_tables
from .report import write_ci_report, write_report

__all__ = ["PAIRED_COMPARISONS", "bootstrap_tables", "rank_of_target", "summarise",
           "write_ci_report", "write_report"]
from .exact_search import rank_in_row, summarise_unblocked

__all__ += ["rank_in_row", "summarise_unblocked"]
