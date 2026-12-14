# Proposed parsing rules for irregular names

## Implementation status (library branch `feat/noms-variantes`, not committed)

| Rule | Status |
| --- | --- |
| 1, 2 Parentheses | Done for blocking: a parenthesised word is a surname key AND a given-name token (`Johnson (Jeanson)` gives two keys). Scoring side: `variantes.classer_parentheses` (nom / prenom / les_deux, difflib threshold 0.7), exposed as functions, not stored. |
| 3 Placeholders | Done: `?`, SANS NOM, @N.N., @P.N., NN, unknown, inconnu, anonyme are never keys or tokens. |
| 4 "à" chain | Done: `noms.prenoms_ascendants`, stored in `Personne.prenoms_ascendants` and the snapshot; removed from given tokens and aliases; not a blocking key. Place names after "à" are not detectable (see `output/a_chain_suspect_links.csv`). |
| 5 Mac/Mc | Done in `cle_nom_famille` (mac + 3 letters or more folds to mc). |
| 6 Suffixes | Done: `Personne.suffixe` (junior, senior, fils, pere, aine, jeune, cadet); the words also stay given tokens and dit aliases for blocking. |
| 7 Titles | Done: removed from tokens, aliases and keys, not stored. Always removed: Dr, Docteur, Rev, Abbé, Frère, Soeur, Sister, Mme, Mlle, Mr, Mrs, Capt, Sieur, Sgt, Seigneur... Only as FIRST word: Père, Mère, Sr, Fr (elsewhere "père"/"sr" are suffixes). Saint/Sainte are never removed. |
| 8 Roman numerals, digits, ordinals | Done: stripped, not stored. |
| 9 Dit forms | Done: "dit aussi", "dite soit", tails after a parenthesis or "à" no longer pollute the alias. |
| 10 Extra words after the surname | NOT approved, not implemented. |
| 11 née / veuve | Done: the following name is an extra surname key, never a given name. |

Before/after counts: `output/before_after.csv`; blocking: `output/blocking_stats_*.json`.
The sections below are the original proposals (before the decisions).

Based on `output/report.md` (140,086 names in 65 trees, 22.2% in at least one category;
categories overlap). Nothing here is implemented. "Wrong" = the current library output
(`tokens_prenoms`/`cles_prenoms`, `alias_dit`, `cles_noms_famille`) contains junk.
Examples are shortened and re-typed; real ones are in `output/examples_*.csv`.
Rules are ordered by impact. **[JUDGMENT]** marks the ones that need a decision.

## 1. Parentheses in `n_givn` / `n_surn`: alternative spellings  (2,331 + 1,165 names)
Typical: surname field `Johnson (Jeanson)`, given field `François (Francis)`.
- Today: the surname key glues everything (`johnsonjeanson`), so the person can never match
  `Johnson`. 1,165 surnames (0.83%) get a wrong key. Given-name parentheses add the
  alternative as another given name (this is fine and even useful) but also add junk
  such as `(Soeur Elisabeth)`.
- Rule: parse `X (Y)` in the surname as TWO surname keys (X and Y), and in the given name as
  extra given-name tokens. Stop at the first `)`; accept unclosed parentheses.
- Example: surname `Johnson (Jeanson)` -> keys {`jonson`, `jenson`} (instead of one junk key).
- Risk: low. Over-matching slightly more (more keys), which blocking tolerates.

## 2. Parentheses after the surname (general)  (8,853 names, 6.3%; 5,497 wrong given names)
Typical: `Rosalie Doucet (Dousset)`, `Marie Rose MELANSON (Melançon) dite Rose`.
- Today: the parenthesised word becomes a given-name token (`dousset`), polluting the
  given-name set and breaking exact/partial given-name matching.
- Rule: split the name into given part, surname, and tail; parenthetical words after the
  surname are surname variants (extra surname keys), not given names. Exceptions: `(dit X)`
  (rule 9), `(à X)` (rule 4), `(Jr.)`/`(1er)` (rule 6), `(née X)`/`(veuve X)` (rule 11),
  `(Soeur X)` (rule 7).
- Risk: some parentheses are given-name alternatives placed after the surname
  (`Marie Aida(Ida) ROBICHAUD`); misclassifying them loses a given-name match. Mitigation:
  also keep them as a low-weight given-name token. **[JUDGMENT]**: keep or drop?

## 3. Unknown/placeholder names  (1,257 `unknown/inconnu/NN/sans nom`, 787 `@P.N./@N.N.`, 354 `?`)
Typical: `Mary ? SANS NOM`, `anonyme Babin`, `@P.N. Fraser`, `Rosalie Comeau @N.N.`.
- Today: 713 get a junk surname key (`sansnom`, `n`, `unknown`) shared by many unrelated
  people (a huge false block); `anonyme`/`unknown` becomes a given name.
- Rule: treat `?`, `SANS NOM`, `@N.N.`, `NN`, `unknown`, `inconnu`, `anonyme` as EMPTY
  surname; `@P.N.`, `anonyme`, `unknown` as EMPTY given name. A person with an empty surname
  is dropped from surname blocking (as it is today when the field is empty).
- Risk: low. Loses nothing real; removes the biggest junk blocks. Note this also removes
  people with a real given name and unknown surname from blocking (they cannot be matched
  by name anyway).

## 4. Acadian patronymic "à" chain  (514 names, 0.37%; 513 wrong given names; 110 wrong aliases)
Forms: `Pierre DOUCET (à Jean)` (288), `Marc LEBLANC à Benjamin` (226), `X à Y à Z` (38),
`Hilarion LeBlanc dit Hilaire à Luc` (60 with dit), `Philippe à Josué d'Entremont`.
- Today: `jean` is added as a given name of the person (wrong: it is the FATHER's name), and
  `dit X à Y` yields the alias `x a y`.
- Rule: parse "X à Y à Z" as person X, father Y, grandfather Z. Remove everything after
  `à` from the person's given-name tokens, and drop it from aliases. Store it as a new
  field (e.g. `pere_prenom`, `grand_pere_prenom`) that comparison could use as evidence
  (a match on the father's given name is positive evidence).
- Risk: the form `Germain (à Joseph) LeBlanc` / `Joseph (à Claude) Saulnier` puts it
  between given and surname; the rule must work anywhere in the string. Rare: `à` followed
  by a place (`dit Jacques à Creek`), where the following word is not a person.
  **[JUDGMENT]**: (a) discard, or (b) keep as a separate field used by comparison and as
  `pere_prenom` evidence? Recommended: (b), but only (a) is needed for blocking.

## 5. "Mac"/"Mc" spelling  (408 names, 0.29%)
Typical: `n_surn` is `MacGRATH` while `n_full` says `MCGRATH`.
- Today: the surname key of `MacGrath` differs from that of `McGrath`.
- Rule: in `cle_nom_famille`, fold a leading `mac` to `mc` (and `mc`, `mac ` with a space).
- Risk: could merge a real "Mack..."; limit to the prefix `mac` followed by a consonant.
  This is a surname-key rule, not name parsing, but it is the same data issue.

## 6. Suffixes Jr/Sr/Junior/fils/père/aîné/jeune/cadet  (189 names; 184 wrong)
Forms: `Lester I. French Jr.` and `Bernard Jr. ROBICHAUD` (sits between given name and
surname), `Pierre d'Entremont (Sénior)`, `Jean ROBICHAUD dit Cadet`, `Sr. SAINTE-VÉNÉRANDE`.
- Today: `jr`, `sr`, `jeune`, `cadet` become given-name tokens (and `dit Cadet` a surname
  key).
- Rule: strip these tokens from the given-name set and store in a `suffixe` field
  (`jr`, `sr`, `fils`, `pere`, `aine`, `jeune`, `cadet`, ...). Comparison may later use it:
  Jr vs Sr with the same name are DIFFERENT people (father and son), a useful negative.
- Risk: `Cadet`/`Jeune`/`Le Jeune` after `dit` can be a real dit-surname (`Robichaud dit
  Cadet`). Keep dit aliases as surname keys (decision) but remove them from given-name tokens
  only when the word is in the suffix list. `Junior` alone as a first name (`Junior
  Gennette`) is a real given name used as a nickname; keep it when it is the only given
  token. **[JUDGMENT]**: what to do with `jeune`/`cadet` after `dit`.

## 7. Titles and prefixes  (136 names; 115 wrong)
Forms: `Père Jean Mandé Sigogne`, `Adèle LEBLANC (Soeur Ursule)`, `Dr`, `Abbé`, `Sgt. Ret'd`,
`baron de ...`, `Seigneur`.
- Today: `pere`, `soeur`, `abbe`, `docteur`, `sgt` become given names.
- Rule: strip titles (list in the script) from given-name tokens; keep the religious name
  in `(Soeur Ursule)` as an extra given-name token (it is a name the person used).
- Risk: the word `Père` is both a title (first token) and a suffix (after the name); the
  rule uses position. `Mère`/`Soeur` followed by a name is a religious name, drop only the
  title word.

## 8. Roman numerals and ordinals  (22 + 16 digits + 7 ordinals)
Forms: `Charles II d'ENTREMONT`, `Pierre IV Surette`, `Nicolas Babineau 1er`, `Eva OSBORNE 2`,
`Jacques Amirault 3ième`, `Jean Baptiste II Mius`.
- Today: `ii`, `iv`, `1er`, `3ieme` become given names; digits stay in tokens.
- Rule: strip Roman numerals (I..XII after the first token, uppercase only) and digit
  tokens/ordinals from given-name tokens; store as `rang` (an integer) in the same field as
  the suffix. Different `rang` with the same name should be a negative signal.
- Risk: very few names; `Vi @N.N.` (a real given name Vi) and `Jean II` as a real person
  name both exist. **[JUDGMENT]**: Roman numerals, discard or keep as rank? Low impact
  (45 names); recommended: strip only.

## 9. Dit forms  (about 14,600 names with dit, 10.4%)
- `dit X` (13,820): fine as is, except when followed by `à Y`, `(Z)`, `aussi`.
- `dit aussi X` (309; all 309 wrongly produce the alias `aussi x`): drop `aussi` / `soit`.
- `dit X ou Y` (582), `dit X dit Y` (133), `dite soit X ou Y` (2): already handled, apart
  from tails (29 of the multiple-dit names get a bad alias, e.g. a parenthesis glued onto the last one:
  `abraham crouteous`).
- `(dit Jasmin)` (189): alias is read right today; no change needed.
- Rule: cut the dit tail at the first `(`, ` à `, or end; drop `aussi`/`soit`; apply the
  suffix and title lists to the alias words.
- Risk: very low. Dit aliases remain surname keys (decision of 2026-12-14).

## 10. Surname-position oddities  (extra words after surname 591; 413 wrong)
Typical: `Basile Joseph Johnson (Jeanson) le petit Basile`, `John Gilbert «Jack» Thériault Sgt.`,
`Rosalie ... veuve Muise`.
- Today: every word after the surname becomes a given-name token.
- Rule: after the surname (as found in `n_surn`), only dit/dite/dits (rule 9) tails and
  parentheses produce given-name tokens; other tail words are descriptors and are ignored,
  except a short quoted nickname (`«Jack»`), which stays a given-name token.
- Risk: moderate; when `n_surn` is wrong or the surname is not found (4 names), skip the
  rule and keep today's behaviour.

## 11. Maiden/widow forms: `née`, `veuve`, `wid.`  (6 + 14 names)
Forms: `Marie Eveline Deveau née Cottreau`, `Agnès GAUDET (veuve Mius)`.
- Today: `nee`, `veuve`, `cottreau` become given names (the maiden name is wrongly a
  given name).
- Rule: remove `née/né/veuve/wid` and the following word(s) from given-name tokens;
  keep the word after `née` as an extra surname key (maiden name), and after `veuve` as the
  husband's surname (a surname key as well).
- Risk: tiny number of names. **[JUDGMENT]** only if you want maiden names as surname keys.

## 12. Cosmetic / no action needed
- Initials and periods (`Hilda A. Surette`, 3,798 names with a period): initials of one
  letter are already dropped. No change.
- Hyphenated given names (4,060): `Charles-Amand` normalises to two tokens, `charles`
  and `amand`. Fine for matching.
- `n_surn` not found in `n_full` (4 names, besides the 408 Mac/Mc), empty surname (1),
  brackets (2), placeholders `____`/`...` (3), quotes (164): too few to matter, handled by
  rules 3 and 10.
- Slashes (GEDCOM `/Surname/`), `#`, non-Latin characters, ligatures (œ, æ...), empty given
  names: ZERO occurrences in the real data (the diacritics fix to `normaliser` is preventive).
- All-caps given names (395): most are `@P.N.` or initials (`M.A.`), not real names.

## Judgment calls, in order of importance
1. "à" chain (rule 4): discard or store the father's given name for comparison.
2. Parentheses after the surname (rule 2): keep a low-weight given-name token for the
   ambiguous ones?
3. `dit Cadet` / `dit Le Jeune` (rule 6): suffix or surname?
4. Roman numerals / ranks (rule 8): strip only or store a rank.
5. Maiden names as surname keys (rule 11).
