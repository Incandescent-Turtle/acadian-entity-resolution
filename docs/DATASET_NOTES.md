# Notes on the Acadian WebTrees dataset

Practical notes on the dataset itself, for anyone who works with it: traps, quirks, and
what turned out *not* to be useful. They do not depend on any code that uses the data.

**Read this before** loading, filtering, counting or matching people in this data, choosing
which trees to use, or drawing conclusions from it. **Add to it** when you find a new quirk
of the data. Keep it about the data only: no project code, methods or results.

All numbers were measured directly on the tables of the dump `webtree-testing.sql`
(MariaDB, 317 MB, sha256 `e050c18a6d4b8a90…`) in November 2026. A newer dump may differ;
the checks at the end show how to verify the most important points. Counts marked
"kept trees" were measured in December 2026 on the 140,045 people outside the excluded trees.

The library keeps a catalogue of every known data problem, with counts, the check in
`genealogie-erreurs` (`pipeline/trouver_erreurs.py`) that finds it, and where the loader fixes
it: `../genealogie-acadienne/documents/problemes_donnees.md` (French).

## What it is
- One WebTrees install, 69 trees (`wt_gedcom`) with 149,553 individuals. Most trees are named
  after a family (COMEAU, LEBLANC, DOUCET…) and are maintained separately, so the same
  person can appear in several of them. Sizes range from 41 to 10,627 people (median 1,100).
- Tables: `wt_individuals` (one GEDCOM record per person, in `i_gedcom`), `wt_name`,
  `wt_families`, `wt_link` (every xref reference: FAMC, FAMS, CHIL, HUSB, WIFE, SOUR, NOTE,
  REPO), `wt_dates`, `wt_places`, `wt_place_location`, `wt_sources`, `wt_other` (notes,
  repositories). `wt_media` is empty.
- `person_comparisons` is not a WebTrees table. It was added later and holds 29,980 pairs of
  people from different trees with the same name, each with the facts they agree on.
  "Same name" means an IDENTICAL normalised full name (`nom_norm`): the old pairing step
  groups by it. So every pair, whatever its `n_criteria`, agrees on surname and given names
  by construction, and the table says nothing about how names vary between records of one person.
  541 of its pairs have `n_criteria >= 4` (before the HANKINSON/HARRINGTON copies are removed; fewer
  after). The old method counts 7 criteria: birth, baptism, death and burial (the person's own
  facts) plus marriage (spouse names), parents and children (relatives' names); the estimated
  lifespan is not counted.
- `person_comparisons0` and `person_comparisons1` are older copies of it with the same
  columns (neither is a WebTrees table). `person_comparisons1` (29,980 pairs) has the same
  pairs and values; only `comparison_date` differs. `person_comparisons0` is a partial
  set of 18,964 of those pairs; one of them differs in its descendants criterion. Use
  `person_comparisons`, the latest.
- xrefs (`@I123@`) are only unique **within** a tree; always key people by
  `(tree id, xref)`.
- The dump also contains WebTrees user and session tables: never publish it.

## Trees to exclude
| id | Tree | People | Why |
| --- | --- | --- | --- |
| 71 | `FAMILLES.ACADIENNES` | 6,910 | Copy of AMIRAULT + BABIN + ALLAIN (4,515 + 1,912 + 483, same `_UID`s). Imported from `Amirault__.ged`. |
| 72 | `babin_test` | 1,912 | Test copy of BABIN. Its name is lowercase in `wt_gedcom`, so case-sensitive filters miss it. |
| 70 | `MY_PROJECT` | 483 | Test project (from a Gramps export). |
| 39 | `HANKINSON` | 203 | **Overwritten with the HARRINGTON tree on the site itself** (see below). It holds the same 203 people as HARRINGTON (40), with the same xrefs and identical records. Keep HARRINGTON. |
| -1 | `DEFAULT_TREE` | 0 | WebTrees placeholder. |

If HANKINSON is kept, every HARRINGTON person has a perfect duplicate; these are also the
201 pairs of `person_comparisons` whose two people share a `_UID`.

**What happened to HANKINSON.** The site's own activity log (`wt_log`, in the dump) shows it:
- The tree existed well before: its settings were changed in January and March 2024.
- On 2025-03-18, from about 01:04, an administrator re-imported every family tree through
  the WebTrees admin pages, one after another in alphabetical order, from files named
  `<TREE>_cleaned.ged`. These were exports made on 1 Mar 2025 (webtrees 2.1.22), as their
  GEDCOM headers say.
- At 01:29:59 tree 39 (HANKINSON) was given `HARRINGTON_cleaned.ged` and imported. At
  01:30:19 tree 40 (HARRINGTON) got the same file, correctly. A WebTrees import replaces
  the tree's whole contents, so the previous Hankinson data was overwritten.
- The log never names a Hankinson file. No Hankinson data is left anywhere in the database
  (3 people named Hankinson, in other trees).
- So this happened on the site's database (the dump is a `mariadb-dump` of it), by a
  wrong file choice during that manual import, not in any later export or processing. The
  Hankinson data can only come back from the 1 Mar 2025 export (`HANKINSON_cleaned.ged` or
  similar) or a backup made before 2025-03-18. Worth reporting to whoever maintains the site.
- The dump comes from a database named `webtree-testing`; whether a separate public site was
  affected the same way can't be told from it.
- What the old HANKINSON tree held cannot be recovered from the dump. There is no edit history
  (`wt_change` has a single row, from 2026), and page-hit counts (`wt_hit_counter`) have no dates.
  The one trace: each tree has a "home person" set for all 1,043 user accounts
  (`wt_user_gedcom_setting.gedcomid`), and a re-import doesn't change it. HANKINSON's is `I0005`
  and HARRINGTON's `I0001`; today `I0005` in HANKINSON is "Marie Anne Harrington". So the
  original Hankinson tree most likely had its own, different content.
- No other tree got the wrong file: every other tree's GEDCOM header names its own file. The
  exports are dated 1–2 Mar 2025, except the three copy/test trees.

## Identifiers that look useful but aren't
- **`_UID`** (non-empty on 65% of records): it does **not** link the same person across
  independently built trees. All 7,113 `_UID`s found in more than one tree come from the
  copied trees above; apart from those, no two trees share a `_UID`. It gives no ground truth
  for duplicates.
- **`REFN`**: a per-tree record counter (`1056`, `4416`…), not an identity.
- **`n_soundex_*`, `p_*_soundex`**: WebTrees' own phonetic codes, designed for English
  names. How they are built (checked on the 140k names outside the ignored trees):
  - Each code column is a `:`-separated list. `n_givn` / `n_surn` are split on spaces; each
    word gets one code, and when there are several words one more code is added for all the
    words joined (`Jean Baptiste` -> `J500:B132:J511`). Duplicate codes are dropped.
  - Only the ASCII letters of a word count. Accented letters are dropped, not turned into
    their base letter (`Cécile` -> `C400`, as `Ccile`); hyphens and apostrophes join the
    words (`Marie-Anne` is one word, `d'Entremont` -> `D536`).
  - `Soundex` (`_std`): standard American Soundex where H and W separate two letters with
    the same code (`Josephphilippe` -> `J211`). A name that is only a placeholder
    (`@P.N.`, `@N.N.`) has a NULL code (351 given, 440 surname rows).
  - Daitch-Mokotoff (`_dm`): 6 digits per code, several alternatives per word, in no sorted
    order. Its table gives an initial `C` the codes `5` and `34` (`Comeau` -> `560000:346000`),
    and an initial `J` the codes `1`, `4` and `5`; the common Morse/abydos rules give `4` for
    `C` and `1`, `4` for `J`. Names with several words add codes for the joined words.
  - A handful of rows (18 surname rows, e.g. `Hubbard`) carry codes of other names too, as if
    the name text had been edited after the codes were made.

## Names
- `wt_name.n_type` is always `NAME`: there are no `_MARNM` (married name) or `_AKA` rows.
  Only 41 people have two name rows (28 outside the excluded trees). Alternative names live **inside** `n_full`.
- `n_givn` / `n_surn` are reliable: filled for 99.8%, and `n_givn` is always part of
  `n_full`. About a third of the trees write surnames in CAPITALS.
- Sex: M 50.5%, F 49.1%, U 0.4%.
- 60% of people have one given name, 37% two, 3% three or more.
- **Dit names** (10.3% of names) are written after the surname as `dit` / `dite`:
  "Timothée COMEAU dit Tim", "Marie Léa Comeau dite Léa". They are the name the person went
  by (an aka), usually a form of one of their own given names (63%) or a nickname (26%: Harry,
  Joe, Hattie, l'aîné). Few are surnames (at most 7% match a surname in the database, and even those are often nicknames). Another tree may know the person **only** by that
  name ("Tim Comeau", or no proper given name at all), so a dit is a possible given name.
  - 5% list several: "dit Alphée ou Alpheus", "dite soit Rosalie ou Rose Anne", "dit X dit Y".
  - Parentheses also carry alternatives: "Michel (Pierre) DUGAS", "Johnson (Jeanson)",
    "(dit Jasmin)". Question marks mark doubt ("McDcollt (?)").
- Expect English and French forms of the same name across trees (Marie/Mary, Henri/Harry)
  and surname spelling variants (Comeau/Comeaux, Doucet/Doucette).
- **Placeholders stand in for unknown names** (kept trees): `@N.N.` for an unknown surname
  (440 people) and `@P.N.` for an unknown given name (351). They are written into `n_full`
  too, so a normalised full name reads "marie n n" or "p n saulnier"; 83 such names recur in
  several trees (350 people) and look like shared names. Another 675 given names are stand-ins
  rather than names ("anonyme" 657, "Unknown", "?"). Four names say "non identifiée" in the given
  name: "non identifiée ? SANS NOM", "Non identifiée @N.N." and "Épouse non identifiée @N.N."
  (twice). The library's loader treats the given name as absent, but `est_inconnu` on the full
  name returns False and `normaliser_nom` leaves "non identifiee", so check the given-name path
  before relying on a whole-name test.
- Inside one tree, 826 groups of people with real names share a normalised name and a birth
  year (827 with the cleaned loader, December 2026). 13 include a record with no parents. How many of
  the others list parents that do not match depends on how parents' names are compared:
  - by exact normalised name, 742 groups have no parent name in common between any two members;
  - with the library's name variants (same surname key, and the given-name keys of one parent
    contained in the other's), 693 groups have no matching parent between any two members.
  About 50 groups that seem to have different parents by exact name have parents that match as
  variants. An earlier count (803 groups "with different known parents") used a looser definition
  and overstated it.
- **Caveat (the one home for it): different parents suggest, never prove, that two records are
  different people.** A tree can attach a person to the wrong family, record step-parents or
  adoptive parents, or misspell a parent beyond the variant tables; and "different parent names" is
  weaker still, because names are written differently from one record to another. Likewise, a
  shared citation, a shared marriage date or an identical name suggests, but does not prove, the
  same person. Other documents link here instead of repeating this.
- **Parents' names are written differently from one record to another**, inside a tree and across
  trees: an initial or an extra given name ("J. Ernest Arseneau" / "Ernest Arseneau"), a short form
  ("Elizabeth" / "Elise Gaudet"), a variant spelling. Compare relatives' names with the name
  variants, not as exact strings.

## Dates and events
- 99.7% of 169,582 event dates parse; 93% are exact, 6% `ABT`, the rest `BEF`/`AFT`/`BET`.
- Dates follow standard GEDCOM (English month abbreviations, `ABT`/`BEF`/`AFT`/`BET`). The few
  odd ones (0.3%) are mostly alternatives ("22 AUG 1892 OR 25 AUG 1892", "1706 OR 1707") or
  a day and month with no year. 8 Julian dates, no dual dating (1745/46). Kept trees: 314 of
  131,064 dated event lines are odd: 249 "A OR B" (plus 190 marriage dates), 40 day and month
  without year, 7 Julian, 13 typos ("12 OCR 1888", "APRÈS 1950"), 4 like "19??".
- **The data is mostly recent:** median event year 1895, 90th percentile 1949, a few in the
  2000s (living people may be present). A few years are typos (150, 196, 1014, 2935, 2977).
- Fill rates: birth on 50% of records (45% dated), baptism 24%, burial 9%, `CHR` almost
  never. `1 DEAT` is on **every** record but dated on only 14%: a bare `DEAT` just means
  "deceased". Marriage is on 96% of families, dated on 53%.
- `1 EVEN` on 73% of records is not a real event: mostly `TYPE ChildParent` (61k) and
  `EVEN LEGITIMATE_CHILD` (47k), leftovers of the software the trees were exported from.
  A few are meaningful (`BirthIlleg` 263, `Annulment` 33, `Stillborn` 23). For 264 people in
  the kept trees (`BirthIlleg` 241, `Stillborn` 21, `Birth-Covt` 2) that `EVEN` holds the only
  birth date and place: there is no `BIRT`. About 2,200 `EVEN TYPE Note` carry a date and place
  (residences, moves).
- **Dates that contradict each other** (kept trees; data entry errors, useful as evidence
  against a match). Counts from `genealogie-erreurs`: birth certainly after death 15; baptism
  before birth 9 (and 3 baptisms written in the birth place); burial before death 47; age over
  120: 7. Between parents and children (pairs, then distinct parents): child born before the
  parent 25 (15); parent under 15 at the birth 101 (63); mother over 50: 149 (80); father over
  70: 53 (26); child born more than a year after the parent's death 117 (52). Married before 12:
  88, after 90: 13. Details: the library catalogue.

## Places
- Free-text `PLAC`, comma-separated, 1–9 levels (median 3); 11,519 distinct strings. The same place is
  written in many forms: "Meteghan, comté de Digby, Nouvelle-Écosse" vs
  "?, , , , CANADA, Meteghan, Nouvelle-Écosse".
- Filled on only 20–30% of events.
- **Some `PLAC` values are not (only) places.** Annotations are written into the place,
  usually as its first comma-separated part:
  - Birth places (about 2,400 of 39,500 filled, 6%) often hold the baptism date instead:
    "baptisé le 17 nov 1913, Doucetteville, comté de Digby, Nouvelle-Écosse, Canada", or only
    "baptisé le 5 mai 1864". Misspelt too ("baptsée", "baptsié"), sometimes with "né hier" or
    "âgée de 4 jours".
  - Baptism places (rarer, under 1,000) hold ages and other notes: "âgé de 3 mois et 20 jours,
    Plympton…", "né le 30 nov 1855, paroisse St. Michel (Wedgeport)…", "cérémonies supplées
    le 6 février 1883…", Latin from the register ("(die 14 … mensis natum)").
  - So the text of a place can carry a date that is not in the event's `DATE`. Anything that
    reads the place text (place matching, text embeddings, prompts) sees it, and changing a
    record's dates does not change it. Drop such annotations before using places.
- Some events also have an `ADDR` block (`2 ADDR` with `3 CITY` / `3 STAE` / `3 CTRY`; 12,327
  events in the kept trees, mostly marriages, births and baptisms). It is not a second source of
  places: every one of these events also has a `PLAC`, and the address only repeats it
  (`PLAC Acadie, Port-Royal` with `CITY Port-Royal`). Reading `PLAC` alone loses nothing.
- `wt_places` is a per-tree place hierarchy; `wt_place_location` has coordinates for 74% of
  its rows. Both could help standardise places.
- The most common places are in southwestern Nova Scotia (Sainte-Anne-du-Ruisseau,
  Wedgeport, Saulnierville, Meteghan, Pointe-de-l'Église), plus pre-Deportation Acadie
  (Port-Royal).

## Families
- At most one `FAMC` per person (63.5% have one); `PEDI` is `birth` except 9 `adopted`.
- 61,681 families; 27,542 have no children (couple only), about 2,400 lack one spouse.
  8 same-sex and 13 unknown-sex couples are most likely entry errors.
- Raw link errors (kept trees): 1 person is their own parent. Spouse roles disagree with sex in
  a few families (37, counting unknown sex). 401 families have no husband and 1,854 no wife; 9
  families have neither, with an empty string, not NULL, in both spouse columns (so a naive
  "husband = wife" test finds them). 4,518 people married more than once (up to 5).
- Families are small in each tree: in a sample of 3,000 people, the family within two links
  (parents, children, spouses, and theirs) had a median of 11 people (p99 61, max 106).

## Sources and notes
- 343,308 citations (`SOUR` links) to 7,537 sources. Sources are per tree (`@S12@` means
  nothing elsewhere), but 541 titles appear in several trees, so they can be compared by
  title. Most cited: Centre acadien's *Feuilles*, Bona Arsenault, the Sainte-Anne-du-Ruisseau
  register, Placide Gaudet, Stephen White's *Dictionnaire*.
- One "source", **"My Assumption, personnel du Centre acadien"** (12k citations), is the
  staff's own inference, not a document. Facts cited only to it are weaker.
- 117k notes in `wt_other` (113,600 in the kept trees). **63% are import logs**, not genealogy:
  they start "Records not imported into INDI/FAM/…" and list the tags the import dropped. Filter
  them out before using notes for anything. The rest are mostly register or book citations in
  prose, ages and date details; notes that say two records are the same person are rare (well
  under 1%).
- 63% of source records (4,388 of 6,978) are never cited.
- People in different trees often cite the same source and page for the same event (1,639
  groups; 696 pairs of records also share the event's date). Pages are coarse ("p. 12"), so a
  shared citation suggests, but does not prove, the same person.
- Inside **one** tree, shared citations are mostly not duplicates: people baptised or buried on
  the same day appear on the same register page. In a seeded draw of 40 record pairs sharing the
  source title, page, event and date, from any trees (December 2026), 35 were in the same tree,
  and at least 17 of those 35 were siblings or spouses of each other. Use shared citations across trees.

## How much the trees overlap
Without the excluded trees (about 140,000 people):
- About 12,000 names are shared by more than one person.
- 46% of people have someone in another tree with exactly the same name, but of the people
  with a birth year, only 4.9% have someone with the same name **and** birth year.
- 19% have nobody in another tree sharing even a surname (allowing spelling variants and
  dits) and a given name.
- So real cross-tree duplicates exist but are a minority: most same-name pairs are different
  people (316 "Marie LeBlanc" in 42 trees).

## Record pairs to investigate
Pairs found by hand that are not settled yet. Note what was checked and the outcome once
resolved.

- **CORPORON `I0151` vs MIUS `I0376`** (found December 2026). Same name, birth year 1810,
  parents (CORPORON `F0060` = MIUS `F0169`: same couple) and husband (CORPORON `I0152` = MIUS
  `I0374`). The husband's first wife is the same in both trees (CORPORON `I0357` = MIUS `I0375`),
  and both trees date the marriage between 27 Mar 1848 and 25 Sep 1851. They disagree on:
  - birth: 17 Jul 1810 at Sainte-Anne-du-Ruisseau (baptised 22 Jul) vs 29 Jul 1810, no place;
  - death: 8 Oct 1878, Paroisse St-Ambroise, Yarmouth vs 30 Apr 1904, Buttes Amirault;
  - burial: 11 Oct 1878, St-Ambroise vs 2 May 1904, Buttes Amirault.

  The death sources differ: CORPORON cites the St-Ambroise register (BMS 1877-1918), MIUS the
  Buttes Amirault register (1900-1912) and the 1901 census. Most likely one woman with a wrong
  death in one tree (a namesake's 1904 burial, or a misread 1878 entry). Open: which death is
  hers; check both registers.

## Checking a newer dump
- **Copied trees:** list `gedcom_filename` against `gedcom_name` in `wt_gedcom`, then count
  `_UID`s shared between each pair of trees (`1 _UID` lines of `i_gedcom`). A pair sharing
  hundreds of UIDs is a copy.
- **Name types:** `SELECT n_type, COUNT(*) FROM wt_name GROUP BY n_type`.
- **Dits:** `n_full LIKE '% dit %' OR n_full LIKE '% dite %'`.
- Tree names are not consistently cased (`babin_test`): compare them case-insensitively.
