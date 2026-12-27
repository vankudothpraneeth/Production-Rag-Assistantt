"""Hybrid retrieval: BM25 + TF-IDF dense fallback, RRF fusion, reranking.

Light core (no downloads, no API key):
  * BM25 lexical ranking (implemented here, standard Okapi formula)
  * TF-IDF cosine "dense" vectors — clearly labelled as a lexical fallback
Full setup (requirements-ai.txt):
  * sentence-transformers embeddings + cross-encoder reranker, detected at
    runtime; the engine actually used is always reported, never faked.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .chunking import Chunk

TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the is are was were be been to of in on for and or with at by "
           "how what when where who which do does did can i you it this that "
           "from as if then than so such into about".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float
    bm25: float = 0.0
    dense: float = 0.0
    rerank: float = 0.0


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [tokenize(f"{c.title} {c.heading} {c.text}") for c in chunks]
        self.avg_len = sum(len(d) for d in self.docs) / max(1, len(self.docs))
        df: Counter = Counter()
        for doc in self.docs:
            df.update(set(doc))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out = []
        for i, doc in enumerate(self.docs):
            score = 0.0
            dl = len(doc) or 1
            for term in q:
                f = self.tf[i].get(term, 0)
                if not f:
                    continue
                idf = self.idf.get(term, 0.0)
                score += idf * f * (self.k1 + 1) / (
                    f + self.k1 * (1 - self.b + self.b * dl / self.avg_len))
            out.append(score)
        return out


class TfidfDense:
    """TF-IDF cosine vectors — the light-core dense fallback (labelled)."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        docs = [tokenize(f"{c.title} {c.heading} {c.text}") for c in chunks]
        df: Counter = Counter()
        for doc in docs:
            df.update(set(doc))
        n = len(docs)
        self.idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}
        self.vectors = [self._vec(d) for d in docs]

    def _vec(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 0.0)
               for t, c in counts.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def scores(self, query: str) -> list[float]:
        qv = self._vec(tokenize(query))
        return [sum(qv.get(t, 0.0) * v for t, v in vec.items())
                for vec in self.vectors]


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion over lists of document indices (best first)."""
    fused: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            fused[idx] += 1.0 / (k + rank + 1)
    return dict(fused)


def _ranked(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def lexical_rerank(query: str, items: list[ScoredChunk]) -> list[ScoredChunk]:
    """Light-core reranker: exact-phrase, title/heading and coverage boosts.
    In the full setup a cross-encoder replaces this (see requirements-ai)."""
    q_tokens = set(tokenize(query))
    q_phrase = " ".join(tokenize(query))
    for item in items:
        text_tokens = set(tokenize(item.chunk.text))
        heading_tokens = set(tokenize(f"{item.chunk.title} {item.chunk.heading}"))
        coverage = len(q_tokens & text_tokens) / max(1, len(q_tokens))
        heading_hit = len(q_tokens & heading_tokens) / max(1, len(q_tokens))
        phrase = 1.0 if q_phrase and q_phrase in " ".join(
            tokenize(item.chunk.text)) else 0.0
        item.rerank = 2.0 * coverage + 1.0 * heading_hit + 1.5 * phrase
        item.score = item.score + 0.05 * item.rerank
    return sorted(items, key=lambda x: -x.score)


class HybridRetriever:
    """Modes: 'bm25', 'hybrid' (BM25+dense RRF), 'hybrid_rerank'."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25(chunks)
        self.dense = TfidfDense(chunks)
        self.dense_engine = "TF-IDF cosine (light fallback)"
        self._st_model = None
        self._st_vectors = None
        self._cross = None

    # -- optional full-AI engines -------------------------------------------
    def try_enable_embeddings(self, model_name: str = "all-MiniLM-L6-v2") -> str:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._st_model = SentenceTransformer(model_name)
            texts = [f"{c.title} {c.heading} {c.text}" for c in self.chunks]
            self._st_vectors = self._st_model.encode(
                texts, normalize_embeddings=True)
            self.dense_engine = f"sentence-transformers ({model_name})"
        except Exception as exc:  # honest fallback, never faked
            self.dense_engine = f"TF-IDF cosine (light fallback; embeddings unavailable: {type(exc).__name__})"
        return self.dense_engine

    def try_enable_cross_encoder(
            self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> str:
        try:
            from sentence_transformers import CrossEncoder  # type: ignore
            self._cross = CrossEncoder(model_name)
            return f"cross-encoder ({model_name})"
        except Exception as exc:
            return f"lexical reranker (light fallback; cross-encoder unavailable: {type(exc).__name__})"

    def _dense_scores(self, query: str) -> list[float]:
        if self._st_model is not None and self._st_vectors is not None:
            qv = self._st_model.encode([query], normalize_embeddings=True)[0]
            return [float(sum(a * b for a, b in zip(qv, vec)))
                    for vec in self._st_vectors]
        return self.dense.scores(query)

    # -- search --------------------------------------------------------------
    def search(self, query: str, top_k: int = 5,
               mode: str = "hybrid_rerank") -> list[ScoredChunk]:
        bm = self.bm25.scores(query)
        dn = self._dense_scores(query)
        if mode == "bm25":
            fused = {i: s for i, s in enumerate(bm)}
        else:
            fused = rrf_fuse([_ranked(bm), _ranked(dn)])
        order = sorted(fused, key=lambda i: -fused[i])
        pool = order[:max(top_k * 4, top_k)] if mode == "hybrid_rerank" else order[:top_k]
        items = [ScoredChunk(chunk=self.chunks[i], score=fused[i],
                             bm25=bm[i], dense=dn[i]) for i in pool]
        if mode == "hybrid_rerank":
            if self._cross is not None:
                pairs = [(query, it.chunk.text) for it in items]
                for it, s in zip(items, self._cross.predict(pairs)):
                    it.rerank = float(s)
                    it.score = it.score + 0.05 * float(s)
                items.sort(key=lambda x: -x.score)
            else:
                items = lexical_rerank(query, items)
        return items[:top_k]

    def confidence(self, query: str, results: list[ScoredChunk]) -> float:
        """0..1 retrieval confidence from query-term coverage of top chunk."""
        if not results:
            return 0.0
        q = set(tokenize(query))
        if not q:
            return 0.0
        top_tokens = set(tokenize(
            f"{results[0].chunk.title} {results[0].chunk.heading} "
            f"{results[0].chunk.text}"))
        coverage = len(q & top_tokens) / len(q)
        return round(min(1.0, coverage), 3)
