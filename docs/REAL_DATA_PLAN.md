# Moving the pipeline to the real data

The pipeline runs end to end, but it was designed and tested before the full database was
available. On 2026-11-26 `scripts/audit_real_data.py` checked our assumptions against the
export (results in `DATA_MODEL.md`, "Assumptions about the real data"). This document lists
what has to change because of that, in order. Items marked **decision** need the user's OK
before any code changes.

Rerun the audit with:
```bash
uv run python scripts/audit_real_data.py --config configs/rq1_webtrees.yaml   # ~1 min, 1.6 GB
```

## Summary of the findings that matter
- The plumbing is fine: loaders, snapshot, graph and candidates work at full scale (2-hop
  neighbourhoods have a median of 11 people, max 106; 16,661 people qualify as anchors).
- **No real ground truth comes for free.** Shared `_UID`s only mark copies of whole trees.
  RQ1 stays clone-based, and RQ2's hand labels remain the only real evaluation.
- **HANKINSON was imported from the HARRINGTON file**, so the same 203 records are in the
  snapshot twice.
- **Dit names are mostly nicknames** (the name the person went by), not alternative
  surnames. Our tier 1 and the library's candidate keys treat them as surnames.
- **The data is mostly 19th–20th century** (median year 1895), sparser than the synthetic
  data (birth year 45%, places 20–30%), and has no married-name or `_AKA` rows.
- **Overlap between trees is modest.** Only 4.9% of people with a birth year have someone
  with the same name and year in another tree, so real matches will be rare among RQ2
  candidates.

## Step 1 — decisions (user)
1. **HANKINSON / HARRINGTON. Done:** HANKINSON (overwritten with the HARRINGTON file on the
   site) is in the library's `ARBRES_IGNORES`; the snapshot has 140,045 people in 65 trees.
2. **Tier 1 with nickname dits.** Today `t1_name` uses the dit as the *surname* ("Timothée
   Tim"). What happens in the data is that another tree records the nickname as the
   *given name* ("Tim Comeau" for "Timothée COMEAU dit Tim"). Proposed: rename the
   perturbation to "dit nickname used as given name" and add a surname-dit variant only
   when the alias really is a surname. This changes the research design (RESEARCH_DESIGN.md
   tier table). **Decided and implemented (2026-12-14, Step 3.1); the RQ1 benchmark must
   be rebuilt.**
   - 2026-12-17: tiers now use only anchors their perturbation can change (49 of 200 t1
     queries were unperturbed copies of t0). Each tier walks a shared seeded anchor pool
     and skips non-applicable anchors; `benchmark.json` records anchors and skips per tier.
   - The user's intent for dits (2026-11-26): a dit is an aka, and a person may be known
     **only** by their dit name in another tree, sometimes with no proper given name at all.
     The surname reading came from the library's assumption (classic Acadian surname dits),
     not from the user.
3. **Where RQ2 pairs come from.** With few real matches, the top-N candidates of a ranker
   will be mostly non-matches. Proposed: mix ranker top-N with old-method pairs that meet
   several criteria (`person_comparisons` with `n_criteria >= 4`: 541 pairs, fewer once the
   HANKINSON/HARRINGTON copies are removed), and record
   each pair's origin (`source` already exists). **decision**
   - *Found 2026-12-14:* every `person_comparisons` pair has an identical normalised full
     name (DATASET_NOTES), so old-method pairs are all name-easy. A good mix also needs
     ranker pairs with differing names, and some random same-surname pairs as clear
     non-matches; aim for roughly 40–50% matches among 150–200 labelled pairs, and record
     each pair's source. **Decided (2026-12-17): five sources, ~170 pairs, candidates from
     own-facts rankers only; models: Jellyfish-8B and a general 7–8B model locally, plus a hosted
     model. Details: `RQ2_PLAN.md`.**
   - *RQ2 points discussed with the user (2026-12-14), not yet decided:* labels are made with
     the whole tree visible, which can favour k=2, so record per label whether family was
     decisive, and ideally have a second labeller (e.g. someone at the Centre acadien) label
     ~40 pairs for Cohen's kappa; report "insufficient" as its own outcome (coverage, plus
     precision/recall on answered pairs); rerun ~30 pairs 3 times per hosted model for
     stability; fix one fact serialisation and order, and log context length per k.
   - *Models (decided 2026-12-14):* three, chosen to fit a 6 GB GPU: a
     GPT-4-class hosted model, a local 7–8B model, and a cheap or specialised one
     (Jellyfish-8B is a candidate). Rough cost: ~400 calls per model, under 1M input tokens.
4. **Sources and notes** (343k citations, 117k notes). Proposed: leave them out of RQ1 and
   RQ2 for now and mention them as future work. Shared source titles could later be
   a signal, or RQ2 context. **Decided (2026-12-17): left out of RQ1 and of the main RQ2
   comparison; future work.** RQ1 never used them (the `Personne` model has no source or note
   fields). In RQ2 they would change a second variable next to k (0 vs 2), notes are free text
   that the faithfulness check cannot verify (it checks cited fact ids), 63% of notes are import
   logs, and they would lengthen k=2 prompts beyond what the local model handles. Optional, if
   time allows: one extra RQ2 condition "k=2 + sources", each citation as a short fact
   (`[S3] cites "<title>", p. 112, baptism`), same pairs, hosted model only.

## Step 2 — library fixes (`genealogie-acadienne`, then push and bump the pin)
1. `donnees.noms.ARBRES_IGNORES`: HANKINSON added (library `3a3fb31`).
2. ~~`commun.variantes.cles_noms_famille`: stop using a dit alias as a surname key when it
   is one of the person's own given names.~~ **Rejected (2026-12-14):** a junk surname key
   costs little, and a rare surname that is also a given name must not be missed. Dit
   aliases stay surname keys.
3. **Done (library `c62a140`, branch `feat/noms-variantes`).** `commun.variantes.GROUPES_PRENOMS`: add the nickname forms the audit shows (Harry →
   Henri, Hattie → Henriette, Bob → Robert, Ralph → Raphaël, Tim → Timothée, Alphée →
   Alpheus…). Take the list from the audit's "other nickname" rows; the library's tests
   must not use real data, so write them with made-up names.
4. **Done (library `dceacf0`..`1836c3d`, branch `feat/noms-variantes`)**, with more rules
   than planned, all from a survey of the real names (`../investigations/irregular_names/`,
   outside both repos; its `output/` holds real names and is never committed). Implemented:
   parentheses (both a surname key and a given-name token for blocking; `classer_parentheses`
   for scoring), placeholders as missing data, numerals and titles dropped, née/veuve as extra
   surname keys, "dit aussi", Mac/Mc, nicknames in several groups (fred -> alfred, frederic),
   and two new `Personne` fields: `prenoms_ascendants` (the "à" chain: father, grandfather...)
   and `suffixe` (junior, senior, aine, jeune, cadet...). Not done: extra words after the
   surname (survey rule 10, not approved). The new fields are not yet used by `comparer`.
   Original item: `commun.noms`: handle alternatives in parentheses ("Michel (Pierre) DUGAS", "Johnson
   (Jeanson)", "(dit Jasmin)") and "dit X dit Y" / "dite soit X ou Y".
5. **Done (library `78c07b2`, 2026-12-17).** `commun.dates.analyser_date` reads "A OR B" as
   about the earlier date (like `ABT`) and rejects years outside 1400..next year. The same
   round also cleans place annotations and recovers baptism dates written in birth places,
   removes placeholder names from `nom_norm`, and reads births recorded as `EVEN BirthIlleg`
   / `Stillborn`. Every data problem, with counts, its check and its fix:
   `../genealogie-acadienne/documents/problemes_donnees.md` (`genealogie-erreurs`).
6. After 2–4, rerun the audit and compare candidate-list sizes (now median 17, p90 275,
   max 2,033) and the share of people with no candidate (19%).

## Step 3 — project changes
1. **Done (2026-12-14, branch `feat/tier1-dit-given-name`).** `benchmark/tiers.py`: tier 1
   as decided in 1.2. A dit is read as a given name when it is a known given-name form or
   a form of the person's own given name (3+ letters it starts with: "Zeph" for
   "Zéphirin"); otherwise as a surname. On the real snapshot: 10,045 dits as given names,
   4,632 as surnames (heuristic: nicknames missing from the variant table fall in the
   surname group). The dit now comes before "dropped first given name". **Still to do:**
   rebuild the RQ1 benchmark, and report how often each tier-1
   variant fires: only about 40% of people have two given names, so "dropped first given
   name" cannot apply to most anchors.
2. **Done (2026-12-17, branch `feat/real-features`):** generic place tokens are skipped (`GENERIC_PLACE_TOKENS`) and the real configs set `year_center: 1875`. Original note: Features (`graph/features.py`): set `year_center` near the real median (about 1850–1900
   instead of 1750) in the real-data configs. Leave out generic place tokens ("nouvelle",
   "ecosse", "canada", "comte", "?") or keep only the first non-empty level, because
   they dominate the 32-dim hash today. Standardising places through `wt_places` is
   optional, later.
3. RQ2 (`experiments/rq2.py`): candidate mix as decided in 1.3.
4. Docs: RESEARCH_DESIGN.md (threats: no real RQ1 ground truth, nickname dits, modest
   overlap, anchor bias: anchors need a score ≥ 4 while the median person has 3).

## Step 4 — make the synthetic data look like the real data (library `commun.synthetique`)
Tests and dev runs keep using synthetic data, so it should match what we measured:
- period: 19th–20th century as well, not only founders in 1640–1680;
- fill rates: birth year about 45%, baptism 25%, death 14%, burial 9%, marriage 42%;
  places 20–30%;
- given names: 60% one, 37% two, 3% more;
- dits on about 10% of names, mostly nicknames from the person's own given names, some
  "X ou Y";
- no married-name rows.

Update the "What the synthetic generator imposes" section of DATA_MODEL.md to match.

## Step 5 — small real-data run
**Done (2026-12-17):** 20 anchors, 1 epoch: 1 min 40 s, 3.2 GB RAM. A full run takes ~14 min.
Run `rq1` on the real snapshot with a few anchors (e.g. `n_anchors: 20`, 1–2 epochs) to
check time and memory on the target machine before any full run. Watch the queries with the
largest candidate lists (up to about 2,000) and the sentence-transformer encoding of the
whole snapshot.

## Step 6 — full runs
`rq1` with `clone_depth` 1 and 2 (configs exist), then `rq2-candidates`, hand labelling,
and `rq2`.
- **RQ1 done (2026-12-17)** on the snapshot rebuilt with library `69e6376`: `results/rq1_webtrees/`
  and `results/rq1_webtrees_depth2/` (logs in `results/logs/`). The two depths agree within 0.015
  MRR. Still to do: bootstrap CIs per tier and failure cases. Three tiers (t0, t3, t5) are at the
  ceiling for most methods; only t1, t2 and t4 separate them.
