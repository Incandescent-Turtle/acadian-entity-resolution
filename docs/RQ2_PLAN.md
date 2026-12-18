# RQ2 plan (hand-off, 2026-12-17)

Where RQ2 stands and what was decided, for the session that runs it. RQ1 is finished (see
`REAL_DATA_PLAN.md`, Step 6, and `../report/REPORT_NOTES.md`). Read `CLAUDE.md`,
`DATASET_NOTES.md` and `RESEARCH_DESIGN.md` (RQ2) first.

**RQ2:** does an LLM decide match / not match / insufficient more accurately, and cite facts
more faithfully, with the 2-hop family context (k=2) than with the two records alone (k=0)?
The pipeline exists and is tested with a fake backend (`acadian-er rq2-candidates`, `rq2`,
`rq2-synthetic`; `src/acadian_er/rq2/`; EXPERIMENTS.md, section 2). Nothing has run on real
pairs yet.

## Decided (user, 2026-12-17)

### Pair sources (decision 1.3): about 170 pairs, each with its `source` recorded
| # | Source | Pairs | Purpose |
|---|---|---|---|
| 1 | Shared citation: same source title, same `PAGE`, same event date, different trees (the library's `genealogie-erreurs` check "Même source et page"; 696 record pairs also share the date) | ~40 | likely matches, some with differing names (hard positives) |
| 2 | Top 1–3 candidates of an **own-facts** ranker (`tfidf` or `criteria_own`) for real people, kept only when the two normalised names differ | ~50 | mixed; names do not settle it |
| 3 | Old-method pairs: `person_comparisons` with `n_criteria >= 4` (identical names by construction) | ~30 | mostly easy matches |
| 4 | Same normalised name and birth year in different trees, with different known parents | ~30 | hard non-matches: only the family says no |
| 5 | Random pairs with the same surname, different trees | ~20 | clear non-matches |

- Aim for roughly 40–50% matches; the real share is known only after labelling.
- **Candidates must come from rankers that do not see family** (own facts only). A family-aware
  ranker would propose pairs whose families already agree and favour k=2. Note: the config
  default `rq2.candidate_method` is still `criteria_family`; change it.
- Sources 1 and 4 balance each other: family should confirm the first and reject the second.
- Exclude the ignored trees (the library's `ARBRES_IGNORES`) and the RQ1 clone trees; never
  pair two people of the same tree; no person twice in a pair.
- Deduplicate pairs across sources (keep the first source, record the others).

### Sources and notes (decision 1.4)
Left out of the main comparison; future work (`REAL_DATA_PLAN.md` 1.4). Optional extra
condition if time allows: k=2 + sources as short facts, hosted model only.

### Models
1. **Jellyfish-8B, local** (entity-matching fine-tune), quantised to fit the 6 GB GTX 1060
   (Q4/Q5 GGUF through Ollama; check the context window it supports against the longest k=2
   prompt).
2. **A general-purpose local 7–8B instruct model** (e.g. Qwen2.5-7B-Instruct or Llama-3.1-8B-Instruct)
   through Ollama, same quantisation.
3. **A hosted GPT-4-class model**: the user will choose a cloud provider with the next session
   (`openai_compat` backend: OpenRouter or another OpenAI-compatible endpoint; key in `.env`,
   never committed). Rough budget: ~400 calls per model, under 1M input tokens.

Ollama is not installed yet: it needs `sudo` in a real terminal (README, "GPU and local LLM
setup"; check with `uv run python scripts/check_setup.py --config configs/rq2_ollama.yaml`).

## Labelling protocol (agreed 2026-12-14)
- The user labels each pair: `match` / `not_match` / `unsure`, plus whether the family was
  decisive for the decision (labels are made with the whole tree visible, which can favour
  k=2). Make a labelling file that is quick to fill in: both records and their families side
  by side, one pair per block, with the label fields at the top.
- Optional second labeller (e.g. someone at the Centre acadien) on ~40 pairs, for Cohen's kappa.
- Effort: 1–2 min a pair, 3–5 hours for ~170. 150 is the floor promised in Milestone 2.

## Running and reporting
- Temperature 0; pin each model version in the config; keep raw replies (`responses.jsonl`).
- One fixed fact serialisation and order for both k; log context length per k.
- Report "insufficient" as its own outcome: coverage, plus precision / recall / F1 on answered
  pairs; faithfulness = share of cited fact ids present in the context.
- Rerun ~30 pairs 3 times per hosted model to measure stability.
- Bootstrap CIs and paired k=2 − k=0 differences, as for RQ1 (`evaluation/bootstrap.py`).
- Break results down by pair source and by "family decisive".

## Steps
1. Implement the five pair sources in `rq2-candidates` (config-driven quotas, seeded), with tests
   on synthetic data; produce `data/rq2/candidates_to_label.jsonl` and the labelling file.
2. User labels (`data/rq2/labelled_pairs.jsonl`).
3. Install Ollama, pull the two local models; choose and configure the hosted provider.
4. `rq2-synthetic` with each backend to test prompts (never report these numbers), then `rq2`
   on the labelled pairs, k=0 and k=2, all three models.
5. Results into `../report/REPORT_NOTES.md`.
