"""Keyword search over manual chunks.

Word TF-IDF + character n-gram TF-IDF, blended. Character n-grams let "overheating"
match "heats up"/"heating" without needing a heavy embedding model.

Two guards keep answers on target:
- a chunk must share at least one real (non-stop) word with the query, so unrelated
  questions return nothing instead of random text;
- for problem-style questions ("does not start", "noise"), fault-table / troubleshooting
  chunks get a boost, so they beat generic procedure text that merely repeats the word.
"""
import json
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.rag import ingest

_TROUBLE = re.compile(r"abnormalit|corrective|troubleshoot|fault|possible cause|remed|malfunction", re.I)
_PROBLEM = re.compile(
    r"\b(not|no|n't|fail\w*|overheat\w*|hot|heat\w*|noise\w*|noisy|vibrat\w*|trip\w*|stuck|"
    r"leak\w*|smok\w*|burn\w*|stop\w*|problem\w*|fault\w*|abnormal\w*|defect\w*|damag\w*|"
    r"won't|cannot|unable)\b", re.I)
TROUBLE_BOOST = 2.5


def ref(c: dict) -> str:
    """Human-readable page reference for a chunk."""
    p, printed = c["pdf_page"], c.get("printed_page")
    return f"PDF p.{p}" + (f" (printed p.{printed})" if printed and printed != p else "")


def load_chunks() -> list[dict]:
    path = ingest.CHUNKS_PATH
    pdfs = sorted(config.MANUALS_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError("No manual found. Put a text-based PDF in the manuals/ folder.")
    if not path.exists() or max(p.stat().st_mtime for p in pdfs) > path.stat().st_mtime:
        return ingest.ingest_all()[0]
    chunks = json.loads(path.read_text(encoding="utf-8"))
    if {c["source"] for c in chunks} != {p.name for p in pdfs}:
        return ingest.ingest_all()[0]
    return chunks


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
        self._trouble = np.array([bool(_TROUBLE.search(t)) for t in texts])

    def search(self, query: str, k: int = 5, trouble_boost: bool = True) -> list[dict]:
        if not query.strip():
            return []
        sw = (self.wm @ self.wv.transform([query]).T).toarray().ravel()
        sc = (self.cm @ self.cv.transform([query]).T).toarray().ravel()
        score = 0.6 * sw + 0.4 * sc
        score = np.where(sw > 0, score, 0.0)  # must share a real word with the query
        if trouble_boost and _PROBLEM.search(query):
            score = score * np.where(self._trouble, TROUBLE_BOOST, 1.0)
        order = score.argsort()[::-1][:k]
        return [{**self.chunks[i], "score": float(score[i])} for i in order if score[i] > 0]
