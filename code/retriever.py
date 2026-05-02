"""
retriever.py — Corpus loader + TF-IDF retriever
Loads all .md files from data/ and exposes a query interface
that returns the top-k most relevant snippets for a given input.
"""

import os
import re
import glob
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


DATA_ROOT = Path(__file__).parent.parent / "data"

DOMAIN_MAP = {
    "hackerrank": "HackerRank",
    "claude": "Claude",
    "visa": "Visa",
}


def _strip_frontmatter(text: str) -> str:
    """Remove YAML front-matter from markdown."""
    if text.startswith("---"):
        end = text.find("---", 3)
        if end != -1:
            return text[end + 3:].strip()
    return text.strip()


def _clean(text: str) -> str:
    text = _strip_frontmatter(text)
    # collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


class CorpusDocument:
    __slots__ = ("path", "domain", "product_area", "title", "content", "short")

    def __init__(self, path: str, domain: str, product_area: str, content: str):
        self.path = path
        self.domain = domain
        self.product_area = product_area
        self.content = content
        # title = first H1 or filename
        m = re.search(r"^#\s+(.+)$", content, re.MULTILINE)
        self.title = m.group(1).strip() if m else Path(path).stem.replace("-", " ")
        # short snippet for response embedding (first 800 chars of cleaned content)
        self.short = content[:1200]


def load_corpus() -> list[CorpusDocument]:
    docs: list[CorpusDocument] = []
    for domain_key in ("hackerrank", "claude", "visa"):
        domain_dir = DATA_ROOT / domain_key
        if not domain_dir.exists():
            continue
        for md_path in domain_dir.rglob("*.md"):
            rel = md_path.relative_to(domain_dir)
            parts = rel.parts
            product_area = parts[0] if len(parts) > 1 else "general"
            raw = md_path.read_text(encoding="utf-8", errors="replace")
            content = _clean(raw)
            if len(content) < 30:
                continue
            docs.append(CorpusDocument(
                path=str(md_path),
                domain=DOMAIN_MAP[domain_key],
                product_area=product_area,
                content=content,
            ))
    return docs


class Retriever:
    def __init__(self, docs: list[CorpusDocument]):
        self.docs = docs
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_df=0.85,
            min_df=1,
            sublinear_tf=True,
            strip_accents="unicode",
        )
        corpus_texts = [d.content for d in docs]
        self._matrix = self._vectorizer.fit_transform(corpus_texts)

    def query(
        self,
        text: str,
        top_k: int = 5,
        domain_filter: str | None = None,
    ) -> list[tuple[CorpusDocument, float]]:
        """Return top-k (doc, score) pairs, optionally filtered by domain."""
        vec = self._vectorizer.transform([text])
        sims = cosine_similarity(vec, self._matrix).flatten()

        if domain_filter:
            mask = np.array([
                1.0 if d.domain == domain_filter else 0.3
                for d in self.docs
            ])
            sims = sims * mask


        indices = np.argsort(sims)[::-1][:top_k]
        hits = [(self.docs[i], float(sims[i])) for i in indices]

        # 🔥 NEW: filter very weak matches
        if hits and hits[0][1] < 0.03:
            return []

        return hits
