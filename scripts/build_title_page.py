#!/usr/bin/env python3
"""Build the submission title page for SARA — the author-identifying half of the submission package.

The manuscript itself is double-anonymised (no name, no affiliation, no e-mail, no repository link — the
builder enforces that with an anonymity gate). The journal needs the identifying details in a SEPARATE file
that is not uploaded with the manuscript, which is this one. The two files must agree: the title is imported
from the manuscript content module rather than retyped, and the statements are the same sentences the
anonymised manuscript carries, with the author named.

2026-12-28 (IP&M Guide for Authors pass):
- affiliation markers are lowercase superscript letters (a, b, c) with the asterisk for the corresponding
  author, instead of Arabic numerals;
- the three affiliations carry the official postal address of each institution (ward/city/country, after the
  2025 administrative reorganisation: Yersin 27 Ton That Tung, HUTECH 475A Dien Bien Phu, UEF 141-145 Dien
  Bien Phu);
- the Ethics, Data availability, Funding and generative-AI statements are the manuscript's own sentences
  (the two citations the Ethics and Data statements carry in the manuscript are dropped here because a title
  page has no reference list), and the statements follow the manuscript's order;
- the funding sentence is Elsevier's exact wording.

Usage:
    python3 scripts/build_title_page.py                 # writes the title page where it belongs (Drive)
    python3 scripts/build_title_page.py --out <path>    # anywhere outside the repository

The default output is the manuscript-of-record folder on Google Drive: a title page is part of the
submission package, and this repository holds artefacts only (see .hermes.md in the workspace root).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "manuscript"))

import build_docx as bd                                          # noqa: E402
import content_part1_2 as P12                                    # noqa: E402

DRIVE = Path("/Users/le/Library/CloudStorage/GoogleDrive-dannythanhfore@gmail.com/Drive của tôi/"
             "Tài liệu/Documents/Hoc tap/Speech and Language Processing/ts/vera")

# --- the author block. Two authors, three affiliations, in Josh's order (2026-11-29): affiliation a is
# YERSIN, b is HUTECH, c is UEF; the corresponding author is the UEF author. Markers are superscripts.
AUTHORS = (("Thanh Le", "a,b"), ("Thien Khai Tran", "c,*"))
AFFILIATIONS = (
    ("a", "Faculty of Information Technology, YERSIN University of Da Lat, 27 Ton That Tung, Lam Vien "
          "Ward, Da Lat, Lam Dong, Vietnam"),
    ("b", "Faculty of Information Technology, Hutech University, 475A Dien Bien Phu, Thanh My Tay Ward, "
          "Ho Chi Minh City, Vietnam"),
    ("c", "Faculty of Information Technology, Ho Chi Minh City University of Economics and Finance (UEF), "
          "141-145 Dien Bien Phu, Gia Dinh Ward, Ho Chi Minh City, Vietnam"),
)
CORRESPONDING = ("* Corresponding author. E-mail address: thientk@uef.edu.vn (T. K. Tran).")

# --- CRediT, named. Mirrors the sentence the anonymised manuscript carries.
CREDIT = ("Thanh Le: Conceptualization, Methodology, Software, Validation, Formal analysis, Investigation, "
          "Data curation, Writing – original draft, Writing – review & editing, Visualization. "
          "Thien Khai Tran: Supervision, Writing – review & editing.")
COMPETING = ("The authors declare that there are no known competing financial interests or personal "
             "relationships that could have appeared to influence the work reported in this paper.")
FUNDING = ("This research did not receive any specific grant from funding agencies in the public, "
           "commercial, or not-for-profit sectors.")
ETHICS = ("This paper uses publicly available datasets released by their original authors for research "
          "purposes: HateXplain and the Civil Comments toxicity sample distributed for unintended-bias "
          "research (Section 4); Wikipedia Talk Labels: Toxicity (Wikipedia Detox), released under CC0; "
          "Measuring Hate Speech, released under a Creative Commons Attribution (CC BY) licence by "
          "Kennedy, Bacon, Sahn and von Vacano, whose release is attributed here as its licence "
          "requires; and the Gab Hate Corpus, released for research use by its authors (Kennedy et al., "
          "2022). The post hoc external-validity check of Supplementary Appendix S adds the "
          "AfriHate-Annotators release in its Amharic configuration, published under CC BY 4.0 and "
          "attributed here as its licence requires. No new human-subject data were collected. The "
          "annotator labels analysed here are the ones the datasets publish; they were produced under "
          "the original releases' own consent and review arrangements, and no annotator identity is "
          "available to us or used. No content was collected from live platforms and no annotator was "
          "recruited, so ethical review requirements followed the policies applicable to secondary "
          "analysis at the authors' institution. The harms discussed are weighted errors under a stated "
          "cost matrix, not measurements taken on people.")
DATA = ("The pre-registrations of each run, the amendments and the dated change ledger are deposited "
        "under a persistent identifier (zenodo.org/records/25753047). The public benchmark datasets are "
        "available from their original authors under their own release terms: HateXplain and the Civil "
        "Comments toxicity sample, Wikipedia Talk Labels: Toxicity (Wikipedia Detox, CC0), Measuring "
        "Hate Speech (CC BY, attributed to its release as the licence requires) and the Gab Hate Corpus "
        "(available from its authors for research use). The post hoc external-validity check of "
        "Supplementary Appendix S uses the AfriHate-Annotators release in its Amharic configuration "
        "(CC BY 4.0, attributed to its release as the licence requires). The SARA implementation (the "
        "feature blocks, the estimator, the allocation and accounting code, the reported per-item "
        "artefacts and the digest the tables were built from) will be made publicly available upon "
        "acceptance, with a repository identifier cited in this section at that point; an anonymised "
        "frozen package with the split manifests, checkpoints, per-item predictions and the "
        "table-to-artefact map can be supplied to the editor on request for review. The deposit is an "
        "anonymised record, and the release contains no user-level content beyond what the public "
        "datasets already contain.")
AI_DECL = ("During the preparation of this work the authors used ChatGPT (OpenAI) to edit and improve "
           "the language of the manuscript draft. ChatGPT was not used to produce any result, "
           "annotation, table or claim, and no generative model was used to synthesise data. After "
           "using this tool, the authors reviewed and edited the content as needed and take full "
           "responsibility for the content of the published article.")
AI_HEADING = ("Declaration of generative AI and AI-assisted technologies in the manuscript "
              "preparation process")


def _line(doc, parts, size, space_after=2):
    """One centred line of (text, superscript?) runs."""
    p = doc.add_paragraph()
    p.alignment = bd.WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = bd.Pt(space_after)
    for text, sup in parts:
        r = p.add_run(text)
        r.font.name = bd.BODY_FONT
        r.font.size = bd.Pt(size)
        r.font.superscript = sup
        r.element.rPr.rFonts.set(bd.qn("w:eastAsia"), bd.BODY_FONT)
    return p


def build(out: Path) -> None:
    doc = bd.Document()
    bd.set_style(doc)
    bd.para(doc, P12.TITLE, size=16, bold=True, center=True, space_after=14)
    for name, marks in AUTHORS:
        _line(doc, [(name, False), (marks, True)], 12)
    for mark, aff in AFFILIATIONS:
        _line(doc, [(mark, True), (" " + aff, False)], 11)
    bd.para(doc, CORRESPONDING, size=11, align="center", space_after=16)
    for head, body in (("Ethics statement", ETHICS),
                       ("Data availability statement", DATA),
                       ("Declaration of competing interest", COMPETING),
                       ("CRediT authorship contribution statement", CREDIT),
                       ("Funding", FUNDING),
                       (AI_HEADING, AI_DECL)):
        bd.heading(doc, head, 1)
        bd.para(doc, body)
    bd.scrub_metadata(doc, P12.TITLE)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out))
    bd.strip_thumbnail(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build the SARA title page (author details, not for upload).")
    ap.add_argument("--out", default=str(DRIVE / "VERA_title_page.docx"))
    args = ap.parse_args()
    out = Path(args.out).expanduser().resolve()
    if REPO in out.parents:
        print(f"refusing to write a submission file inside the repository: {out}")
        return 1
    build(out)
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
