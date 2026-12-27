"""Grounded answering: extractive light core, optional Ollama generation.

Never fakes an answer: low retrieval confidence -> explicit abstention;
Ollama unreachable -> extractive answer with the status stated.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

from .retrieval import HybridRetriever, ScoredChunk, tokenize

ABSTAIN_THRESHOLD = 0.34
ABSTAIN_TEXT = ("I don't know — the indexed documents don't contain enough "
                "information to answer that reliably.")


@dataclass
class Answer:
    text: str
    citations: list[str]
    confidence: float
    abstained: bool
    engine: str
    results: list[ScoredChunk]


def _best_sentences(query: str, results: list[ScoredChunk],
                    max_sentences: int = 3) -> list[tuple[str, ScoredChunk]]:
    q = set(tokenize(query))
    scored: list[tuple[float, str, ScoredChunk]] = []
    for item in results[:3]:
        for sentence in re.split(r"(?<=[.!?])\s+", item.chunk.text):
            sentence = sentence.strip()
            if len(sentence) < 25:
                continue
            overlap = len(q & set(tokenize(sentence)))
            scored.append((overlap + item.score, sentence, item))
    scored.sort(key=lambda x: -x[0])
    picked, seen = [], set()
    for _, sentence, item in scored:
        if sentence in seen:
            continue
        seen.add(sentence)
        picked.append((sentence, item))
        if len(picked) >= max_sentences:
            break
    return picked


def ollama_status(host: str | None = None) -> tuple[bool, str]:
    host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    try:
        import requests
        resp = requests.get(f"{host.rstrip('/')}/api/tags", timeout=2)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            return True, f"Ollama reachable at {host} (models: {', '.join(models) or 'none pulled'})"
        return False, f"Ollama at {host} returned HTTP {resp.status_code}"
    except Exception:
        return False, f"Ollama not reachable at {host} — extractive mode"


def _ollama_generate(query: str, results: list[ScoredChunk]) -> str | None:
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    model = os.environ.get("OLLAMA_MODEL", "llama3.2")
    context = "\n\n".join(
        f"{r.chunk.citation} {r.chunk.text}" for r in results[:4])
    prompt = ("Answer using ONLY the context below. Cite sources like "
              "[Title — Heading]. If the context does not answer the "
              "question, say you don't know.\n\nContext:\n"
              f"{context}\n\nQuestion: {query}\nAnswer:")
    try:
        import requests
        resp = requests.post(f"{host.rstrip('/')}/api/generate",
                             json={"model": model, "prompt": prompt,
                                   "stream": False}, timeout=60)
        if resp.status_code == 200:
            return resp.json().get("response", "").strip() or None
    except Exception:
        return None
    return None


def answer_question(retriever: HybridRetriever, query: str,
                    mode: str = "hybrid_rerank", top_k: int = 5,
                    use_ollama: bool = False) -> Answer:
    results = retriever.search(query, top_k=top_k, mode=mode)
    confidence = retriever.confidence(query, results)
    if confidence < ABSTAIN_THRESHOLD or not results:
        return Answer(ABSTAIN_TEXT, [], confidence, True,
                      "abstention (low retrieval confidence)", results)
    citations = []
    for r in results[:3]:
        if r.chunk.citation not in citations:
            citations.append(r.chunk.citation)
    if use_ollama:
        generated = _ollama_generate(query, results)
        if generated:
            return Answer(generated, citations, confidence, False,
                          f"Ollama ({os.environ.get('OLLAMA_MODEL', 'llama3.2')})",
                          results)
        engine = "extractive (Ollama requested but unreachable — not faked)"
    else:
        engine = "extractive (light core)"
    picked = _best_sentences(query, results)
    parts = []
    for sentence, item in picked:
        sentence = sentence.strip()
        if sentence and sentence[-1] not in ".!?":
            sentence += "."
        parts.append(f"{sentence} {item.chunk.citation}")
    text = " ".join(parts)
    return Answer(text or ABSTAIN_TEXT, citations, confidence,
                  not bool(picked), engine, results)
