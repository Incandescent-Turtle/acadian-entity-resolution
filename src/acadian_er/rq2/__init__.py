"""RQ2: LLM verification of a candidate pair (match / not_match / insufficient),
with cited evidence, for k=0 (two records) vs k=2 (records + 2-hop family)."""

from .backends import ContextOverflowError, FakeBackend, LLMBackend, MissingReplyError, OllamaBackend, OpenAICompatBackend, ReplayBackend, make_backend
from .context import Fact, PairContext, build_context
from .faithfulness import check_faithfulness
from .labels import LabelledPair, read_labels, write_labels
from .metrics import (GROUPS, active_groups, found_vs_min_k, group_rows, min_correct_k, paired_bootstrap,
                      read_responses, unsure_by_k, unsure_summary, verification_metrics)
from .parse import Verdict, parse_response
from .prompt import build_prompt
from .sources import select_pairs

__all__ = ["ContextOverflowError", "GROUPS", "active_groups", "group_rows", "paired_bootstrap", "FakeBackend", "LLMBackend", "MissingReplyError", "ReplayBackend", "OllamaBackend", "OpenAICompatBackend", "make_backend",
           "Fact", "PairContext", "build_context", "check_faithfulness", "LabelledPair",
           "read_labels", "write_labels", "verification_metrics", "unsure_summary", "unsure_by_k", "found_vs_min_k", "min_correct_k", "read_responses", "Verdict", "parse_response",
           "build_prompt", "select_pairs"]
