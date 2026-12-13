"""Manual PDFs -> page-tagged text chunks (for retrieval and page citations).

Usage:  python -m src.rag.ingest

Every chunk remembers its PDF page number (what a PDF viewer shows) and, when it
can be detected from the page footers, the printed page number of the manual.
"""
import json
import re
from collections import Counter
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3
except ImportError:  # older installs
    import fitz

from src import config

CHUNKS_PATH = config.ARTIFACT_DIR / "manual_chunks.json"

# Footers look like "40 I Three-phase motors ... 12364818" or "... TGV I 41".
_FOOTER = (
    re.compile(r"^\s*(\d{1,3})\s*[I|]\s+\S"),
    re.compile(r"\S\s+[I|]\s*(\d{1,3})\s*$"),
)


def _printed_number(text: str):
    lines = [ln for ln in text.splitlines() if ln.strip()]
    for ln in lines[-4:] + lines[:2]:
        for rx in _FOOTER:
            m = rx.search(ln)
            if m:
                return int(m.group(1))
    return None


def extract_pages(pdf_path) -> list[dict]:
    doc = fitz.open(pdf_path)
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text", sort=True)
        pages.append({"pdf_page": i, "text": text, "printed": _printed_number(text)})
    doc.close()

    # Printed page = PDF page + constant offset. Use the most common offset seen.
    offsets = Counter(p["printed"] - p["pdf_page"] for p in pages if p["printed"] is not None)
    offset = None
    if offsets:
        off, n = offsets.most_common(1)[0]
        if n >= 3 or n >= 0.5 * sum(offsets.values()):
            offset = off
    for p in pages:
        if offset is not None:
            guess = p["pdf_page"] + offset
            p["printed"] = guess if guess >= 1 else None
    return pages


def chunk_text(text: str, max_chars: int = 800, overlap: int = 120) -> list[str]:
    lines = [ln.strip() for ln in re.sub(r"[ \t]+", " ", text).splitlines() if ln.strip()]
    chunks, cur = [], ""
    for line in lines:
        if cur and len(cur) + len(line) + 1 > max_chars:
            chunks.append(cur)
            tail = cur[-overlap:]
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            cur = f"{tail} {line}"
        else:
            cur = f"{cur} {line}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def build_chunks(manuals_dir=None):
    d = Path(manuals_dir or config.MANUALS_DIR)
    pdfs = sorted(d.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDF found in {d}. Put a text-based manual PDF there.")
    chunks, report = [], []
    for pdf in pdfs:
        pages = extract_pages(pdf)
        chars = sum(len(p["text"].strip()) for p in pages)
        report.append({
            "file": pdf.name, "pages": len(pages), "chars": chars,
            "looks_scanned": chars < 150 * max(1, len(pages)),
            "page_offset": next((p["printed"] - p["pdf_page"] for p in pages if p["printed"]), None),
        })
        for p in pages:
            for j, piece in enumerate(chunk_text(p["text"])):
                if len(piece) < 30:
                    continue
                chunks.append({"id": f"{pdf.stem}-{p['pdf_page']}-{j}", "source": pdf.name,
                               "pdf_page": p["pdf_page"], "printed_page": p["printed"],
                               "text": piece})
    return chunks, report


def ingest_all(manuals_dir=None, out_path=None):
    chunks, report = build_chunks(manuals_dir)
    out = Path(out_path or CHUNKS_PATH)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    return chunks, report


if __name__ == "__main__":
    chunks, report = ingest_all()
    for r in report:
        print(r)
        if r["looks_scanned"]:
            print("  WARNING: very little text - this PDF may be a scan and cannot be searched.")
    print(f"{len(chunks)} chunks written to {CHUNKS_PATH}")
