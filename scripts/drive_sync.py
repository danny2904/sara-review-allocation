#!/usr/bin/env python3
"""Keep Drive as the single source of truth for this paper.

Editing happens on the Drive copy (`ts/vera/`), so the local copies under `manuscript/` and
`figures/` are staging: they can go stale, and re-uploading must reuse the same file id (a new id
breaks every link to the file).

    python3 scripts/drive_sync.py status           # both sides, md5, no writes
    python3 scripts/drive_sync.py pull             # Drive -> local, before any rebuild
    python3 scripts/drive_sync.py push             # local -> Drive, same file ids, md5 verified
    python3 scripts/drive_sync.py pull --only drawio

Push is refused for hand-edited masters (the `.drawio`): that figure is edited on Drive, so pushing a
locally regenerated copy would overwrite those edits. Rebuild the PNG/PDF from a pulled `.drawio`
instead.
"""
from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import sys
import urllib.request

TOKEN_FILE = os.path.expanduser("~/.hermes/google_token.json")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FOLDER_ID = "1jBrPXYiF9sdeemvVHeUHEJmxl4875fYO"      # ts/vera
FIGDIR_ID = "1imMQVf-UNzd99XYKoUiNUs2FPEptl11R"      # ts/vera/figures

# key -> (drive id, path inside the repo, may this side push to Drive?)
FILES = {
    "docx":       ("1-0m-CIStsto1n_gUxbCHAIrm3sNGPpPy", "manuscript/_ipm/SARA_manuscript.docx", True),
    "supplement": ("1VpyV6hhUGKK42ChAL4nID2Bzx6tBhL5k", "manuscript/supplement/SARA_supplement.docx", True),
    # "drawio" retired 2026-12-19: Fig. 1 master is figures/fig_pipeline.html on Drive (HTML, not drawio).
}

# Every push of a .docx also exports that .docx to PDF (LibreOffice headless) and uploads it in place
# (Josh, 2026-12-18: "xuat pdf tren drive moi lan day"). key -> (pdf drive id, pdf name)
PDFS = {
    "docx":       ("1g7z8yQVqwhAM-UjXO9N3KKMzo0SLydRZ", "SARA_manuscript.pdf"),
    "supplement": ("1CqDMLB0SiD7u0L69NFXgpbobdvN3EmDe", "SARA_supplement.pdf"),
}


def pdf_of_docx(docx_path: str):
    """Convert with LibreOffice; returns the path of the produced .pdf in a temp dir."""
    import subprocess
    import tempfile
    out = tempfile.mkdtemp(prefix="drive_sync_pdf_")
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", out, docx_path],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=300)
    pdf = os.path.join(out, os.path.splitext(os.path.basename(docx_path))[0] + ".pdf")
    if not os.path.exists(pdf):
        raise RuntimeError("LibreOffice produced no pdf for %s" % docx_path)
    return pdf


def token() -> str:
    d = json.load(open(TOKEN_FILE))
    tok = d.get("token") or d.get("access_token")
    if not tok:
        sys.exit("no access token in %s" % TOKEN_FILE)
    return tok


def md5(path: str) -> str:
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def remote_meta(tok: str, fid: str) -> dict:
    req = urllib.request.Request(
        "https://www.googleapis.com/drive/v3/files/%s?fields=id,name,size,md5Checksum,modifiedTime" % fid,
        headers={"Authorization": "Bearer " + tok})
    return json.loads(urllib.request.urlopen(req).read())


def download(tok: str, fid: str) -> bytes:
    req = urllib.request.Request("https://www.googleapis.com/drive/v3/files/%s?alt=media" % fid,
                                 headers={"Authorization": "Bearer " + tok})
    return urllib.request.urlopen(req).read()


def upload(tok: str, fid: str, body: bytes, name: str) -> dict:
    mime = mimetypes.guess_type(name)[0] or (
        "text/xml" if name.endswith(".drawio") else "application/octet-stream")
    req = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files/%s?uploadType=media&fields=id,name,size,md5Checksum" % fid,
        data=body, method="PATCH",
        headers={"Authorization": "Bearer " + tok, "Content-Type": mime})
    return json.loads(urllib.request.urlopen(req).read())


def main() -> int:
    args = list(sys.argv[1:])
    action = args[0] if args else ""
    only = None
    if "--only" in args:
        only = args[args.index("--only") + 1]
        if only not in FILES:
            sys.exit("--only expects one of: %s" % ", ".join(FILES))
    if action not in ("status", "pull", "push"):
        sys.exit(__doc__)

    tok = token()
    rc = 0
    for key, (fid, rel, pushable) in FILES.items():
        if only and key != only:
            continue
        local = os.path.join(HERE, rel)
        meta = remote_meta(tok, fid)
        have = os.path.exists(local)
        lmd5 = md5(local) if have else None
        same = lmd5 == meta.get("md5Checksum")
        print("%-7s drive: %-32s size=%-8s md5=%s"
              % (key, meta["name"], meta.get("size"), meta.get("md5Checksum")))
        print("%-7s local: %-32s size=%-8s md5=%s"
              % ("", rel, os.path.getsize(local) if have else "-", lmd5))

        if action == "status":
            print("%-7s %s" % ("", "in sync" if same else "DIFFERENT -- pull or push"))
            continue

        if action == "pull":
            if same:
                print("%-7s already current" % "")
                continue
            data = download(tok, fid)
            os.makedirs(os.path.dirname(local), exist_ok=True)
            open(local, "wb").write(data)
            ok = md5(local) == meta.get("md5Checksum")
            print("%-7s pulled %d bytes | md5 match: %s" % ("", len(data), ok))
            rc |= 0 if ok else 1
            continue

        if not pushable:
            print("%-7s push refused: %s is edited on Drive, not here" % ("", meta["name"]))
            continue
        if same:
            print("%-7s already current" % "")
        else:
            out = upload(tok, fid, open(local, "rb").read(), os.path.basename(rel))
            ok = out.get("md5Checksum") == lmd5
            print("%-7s pushed to id=%s | md5 match: %s" % ("", out["id"], ok))
            rc |= 0 if ok else 1

        # Josh, 2026-12-18: every push also exports the .docx to PDF and replaces the Drive PDF.
        if key in PDFS and "--no-pdf" not in args:
            pdf_id, pdf_name = PDFS[key]
            pdf = pdf_of_docx(local)
            pmd5 = md5(pdf)
            pm = remote_meta(tok, pdf_id)
            if pm.get("md5Checksum") == pmd5:
                print("%-7s pdf already current (%s)" % ("", pdf_name))
            else:
                out = upload(tok, pdf_id, open(pdf, "rb").read(), pdf_name)
                pok = out.get("md5Checksum") == pmd5
                print("%-7s pdf -> id=%s | md5 match: %s" % ("", out["id"], pok))
                rc |= 0 if pok else 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
