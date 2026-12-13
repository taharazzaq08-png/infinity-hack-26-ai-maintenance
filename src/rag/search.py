"""Keyword search over manual chunks.

Word TF-IDF + character n-gram TF-IDF, blended. Character n-grams let "overheating"
match "heats up"/"heating" without needing a heavy embedding model.
"""
import json

from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.rag import ingest


def ref(c: dict) -> str:
    """Human-readable page reference for a chunk."""
    p, printed = c["pdf_page"], c.get("printed_page")
    return f"PDF p.{p}" + (f" (printed p.{printed})" if printed and printed != p else "")


def load_chunks() -> list[dict]:
    path = ingest.CHUNKS_PATH
    pdfs = list(config.MANUALS_DIR.glob("*.pdf"))
    stale = bool(pdfs) and (not path.exists()
                            or max(p.stat().st_mtime for p in pdfs) > path.stat().st_mtime)
    if stale:
        return ingest.ingest_all()[0]
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError("No manual found. Put a text-based PDF in the manuals/ folder.")


class ManualSearch:
    def __init__(self, chunks: list[dict] | None = None):
        self.chunks = chunks if chunks is not None else load_chunks()
        if not self.chunks:
            raise FileNotFoundError("The manual has no searchable text (is it a scanned PDF?).")
        texts = [c["text"] for c in self.chunks]
        self.wv = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self.cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.wm = self.wv.fit_transform(texts)
        self.cm = self.cv.fit_transform(texts)

    def search(self, query: str, k: int = 5) -> list[dict]:
        if not query.strip():
            return []
        sw = (self.wm @ self.wv.transform([query]).T).toarray().ravel()
        sc = (self.cm @ self.cv.transform([query]).T).toarray().ravel()
        score = 0.6 * sw + 0.4 * sc
        order = score.argsort()[::-1][:k]
        return [{**self.chunks[i], "score": float(score[i])} for i in order if score[i] > 0]
