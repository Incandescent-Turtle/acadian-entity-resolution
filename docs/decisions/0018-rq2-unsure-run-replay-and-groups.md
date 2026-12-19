# 0018 — RQ2: the unsure extra, group reporting, replay and resume

**Context.** Labelling finished with 38 `unsure` pairs of 190. The pre-agreed analysis splits the
pairs by how they were chosen (RQ2.md, "Analysis plan"), the local GPU is slow for long prompts,
and runs need to survive interruption.

**Decision.**
- **Unsure pairs are an exploratory extra.** They are run only when `rq2.include_unsure` is true
  (all three RQ2 configs set it) and get their own tables (`summary_unsure.csv`, `unsure_by_k.csv`).
  They have no ground truth and are never scored as right or wrong.
- **Results are reported by the pre-agreed groups**: headline (sources 1, 2, 5), family-informed
  (3, 4, 6) and all decided pairs, with the k=2 minus k=0 difference as a paired bootstrap over
  pairs (complete cases, pairs resampled). Per-source, name-relation and "family decided it" tables
  are exploratory. A prompt that fills the context window gets status `overflow`, is left out of
  the metrics and is counted in `n_overflow`.
- **Remote notebook replies are replayed through the normal scoring.** Prompts are exported
  (`scripts/rq2_export_prompts.py`), run by `remote/run_ollama.py`, and the `replay` backend looks
  each reply up by prompt hash, so parsing, faithfulness and metrics are the same code as for any
  backend. Each notebook run is a separate result directory.
- **`rq2.resume` reuses replies by prompt hash** (errors and overflow are retried), and replies
  are flushed after every call, so an interrupted or extended run does not repeat finished calls.
- **Broken replies are retried with secondary seeds** (decided 2026-12-18, after a partial local run
  showed empty replies, and before any local-model precision or recall had been computed): a reply
  that parses to no usable verdict (empty, no JSON object, unknown verdict) is retried up to twice,
  with seeds 1 and 2 (base seed 0); temperature, context size and prompt do not change. Context
  overflow is never retried. The rule depends only on whether the reply is usable. Each record keeps
  `attempts`, `verdict_attempt1` and `seed_used`, and the result tables report the first-attempt
  invalid rate next to the final one. A reply still invalid after the last attempt is scored as
  `invalid`: a missed match for recall, not a false match, and outside the decided rate. The hosted
  run had no invalid replies and was made before the rule, so it is unaffected.

- **Silent truncation counts as overflow** (found 2026-12-18 in the Llama notebook run, before
  its results were reported). Ollama does not always fill the window on a prompt longer than
  `num_ctx`: it can cut the prompt to about half the window (4,098 tokens read at `num_ctx` 8192)
  and answer anyway, without the instructions at the start, so the reply has no verdict. The 8
  longest k=2 prompts (about 8,250 to 10,500 tokens) were cut this way. A prompt is now an overflow
  when the tokens read fill the window **or** are fewer than 0.2 per character of the prompt
  (`rq2/backends.py` `truncated`, same rule in `remote/run_ollama.py`); measured on the 570 notebook
  prompts, whole prompts read at least 0.25 tokens per character and the cut ones 0.13 to 0.17.
  Llama 3.1 supports long contexts, so its 8 cut prompts were rerun at `num_ctx` 16384 in a separate
  notebook and merged into its replies; for prompts that already fit, the window size does not change
  what the model reads. Jellyfish-8B (Llama 3 based, 8k native) keeps them as overflow.

**Consequences.**
- Real names leave the machine for the hosted model and for the notebook route; both are stated in
  RQ2.md, "Threats to validity".
- Where a local and a notebook run of the same model overlap, they are a cross-check, not an exact
  replication: builds, precision and hardware differ.
- The bootstrap treats pairs as independent, which they are not quite (a match implies matches
  among relatives), so intervals are somewhat optimistic.
