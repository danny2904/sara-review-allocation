# VERA — venue floor for Information Processing & Management (Elsevier, ISSN 0306-4573)

Primary venue from 2026-12-13 (Josh, `DECISIONS.md` §29). The KBS table moved to
`docs/VENUE_FLOOR_KBS.md`, the Scientific Reports one stays at `docs/VENUE_FLOOR_SR.md`. Read by
`floor_gate.py`.

Rules come from the journal's live Guide for Authors, read 2026-12-04 and reproduced in
`paper-workbench/papers/spanbound/paper/VENUE_FLOOR.md` (same ISSN, same guide). VERA's own upload
checklist (`backups/SUBMIT_CHECKLIST_IPM_20261204.md`) was built against the 2026-11-29 reading and agrees
on every numeric row. `kind` follows the house rule: `hard` = the venue publishes it, a breach is a FAIL;
`sample` = measured off printed articles, a breach is a WARN.

| metric | min | max | note | kind |
|---|---|---|---|---|
| abstract_words | - | 250 | "must not exceed 250 words"; no references inside the abstract | hard |
| keywords | 1 | 7 | "1 to 7 keywords"; single terms, no `and`/`of` joins | hard |
| words_body | - | - | the guide states no length cap, and no band was taken from printed articles | sample |
| references | - | - | no cap; every entry must resolve, DOIs where available | sample |
| tables | - | - | no cap; vertical rules and cell shading are prohibited | sample |
| figures | - | - | no cap; each figure a separate file, 300 dpi raster or vector | sample |

## Hard rules that are not a number

- **Double-anonymised review.** The title page (names, affiliations with full postal address and country,
  corresponding-author e-mail, acknowledgments, competing interests) is a separate file; the manuscript
  itself carries no author information.
- **Source format.** `.docx` or `.tex`, single column, no strikethrough or underline.
- **Generative-AI declaration.** Required at submission, in the manuscript's declarations.
- **References.** Every in-text citation appears in the list and every list entry is cited; DOIs where
  available.
- **Artwork.** Figures as separate files with a logical name (`Figure_1`, `Figure_2`, …), vector (EPS/PDF)
  for drawings, ≥300 dpi for raster, captions in the manuscript.
- **Article type.** *Methods manuscript* — the type declared for this paper in the 29/11 checklist.

**The two `hard` rows are counted by hand.** `floor_gate.py` does not implement abstract/keyword counting, so it
reports both as SKIP. A SKIP is not a pass: measure them on the build before any submission claim, as the 29/11
checklist did (247 words, 7 keywords).

## What this paper currently reports

Refresh 2026-12-17 (fourth refresh, after the Round 3 review fixes: Detox protocol deviation disclosed,
Amendment 1 evidence tables Q.4 / R.4, exploratory labels in table notes, ethics / data statements cover
all four corpora, Appendix Q citation converted to a Zotero field) on the build on file
`manuscript/_ipm/VERA_manuscript.docx` (sha256 `e79473fd…`, md5 `12c6b971…`, 1,438,931 B). This block is
descriptive, no gate reads it — re-measure from the build on file whenever it is quoted. Numbers on that
build: abstract **247** words, **7** keywords, **33** tables (Q.1–Q.4, R.1–R.4 in the two new appendices),
**8** figures, **51** references (86 live `CSL_CITATION` fields + 1 `ZOTERO_BIBL`), **9** display equations
and **111** `m:oMath` objects in total, body **16,658** words (floor gate `words_body`). Citation policy
note: the Measuring Hate Speech corpus is named in the text as an attribution to Kennedy, Bacon, Sahn and
von Vacano with its licence and is not in the reference list, because the citation gate bans arXiv
preprints and the corpus has no published bibliographic record with a DOI; `kennedy2020constructing` stays
in the registry uncited.

Every hard numeric row is satisfied (abstract 247 ≤ 250; keywords 7 in 1–7). The anonymity rule is met
by the default build: `build_draft.py` writes the anonymised file (no author block; the `--authors` flag
emits the single-file version only on request) and `anonymity_gate` passes on the saved file. `abstract_words`
and `keywords` are still SKIP rows of `floor_gate.py` and are counted by hand here — a SKIP is not a pass.

Length is context, not a rule: the guide states no length cap for IP&M, and the KBS sample band
(6,550–13,804 words) does not apply here.
