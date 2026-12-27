"""Graded evaluation: recall@k, MRR, nDCG, citation accuracy, abstention."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .answering import answer_question
from .retrieval import HybridRetriever

MODES = ["bm25", "hybrid", "hybrid_rerank"]


def recall_at_k(ranked_docs: list[str], expected: str, k: int = 5) -> float:
    return 1.0 if expected in ranked_docs[:k] else 0.0


def reciprocal_rank(ranked_docs: list[str], expected: str) -> float:
    for i, doc in enumerate(ranked_docs, start=1):
        if doc == expected:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked_docs: list[str], expected: str, k: int = 5) -> float:
    dcg = sum(1.0 / math.log2(i + 1)
              for i, doc in enumerate(ranked_docs[:k], start=1)
              if doc == expected)
    return dcg / 1.0  # ideal DCG with one relevant doc at rank 1 is 1.0


def evaluate(retriever: HybridRetriever, questions: list[dict],
             mode: str, top_k: int = 5) -> dict:
    answerable = [q for q in questions if q["answerable"]]
    unanswerable = [q for q in questions if not q["answerable"]]
    recalls, rrs, ndcgs, citation_hits, keyword_hits = [], [], [], [], []
    failures = []
    for q in answerable:
        ans = answer_question(retriever, q["question"], mode=mode, top_k=top_k)
        # Doc-level metrics: dedupe chunks from the same document, keep order.
        ranked_docs = list(dict.fromkeys(r.chunk.doc_id for r in ans.results))
        recalls.append(recall_at_k(ranked_docs, q["expected_doc"], top_k))
        rrs.append(reciprocal_rank(ranked_docs, q["expected_doc"]))
        ndcgs.append(ndcg_at_k(ranked_docs, q["expected_doc"], top_k))
        top_doc = ranked_docs[0] if ranked_docs else None
        citation_hits.append(1.0 if top_doc == q["expected_doc"] else 0.0)
        keyword_hits.append(
            1.0 if q["answer_keyword"].lower() in ans.text.lower() else 0.0)
        if top_doc != q["expected_doc"]:
            failures.append({"question": q["question"],
                             "expected": q["expected_doc"], "got": top_doc,
                             "abstained": ans.abstained})
    abstain_correct = 0
    for q in unanswerable:
        ans = answer_question(retriever, q["question"], mode=mode, top_k=top_k)
        if ans.abstained:
            abstain_correct += 1
        else:
            failures.append({"question": q["question"], "expected": "abstain",
                             "got": ans.results[0].chunk.doc_id if ans.results else None,
                             "abstained": False})
    mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else 0.0
    return {
        "mode": mode,
        "questions": len(questions),
        "answerable": len(answerable),
        "recall@5": mean(recalls),
        "mrr": mean(rrs),
        "ndcg@5": mean(ndcgs),
        "citation_accuracy": mean(citation_hits),
        "answer_keyword_accuracy": mean(keyword_hits),
        "abstention_correctness": round(
            abstain_correct / len(unanswerable), 4) if unanswerable else 0.0,
        "failures": failures,
    }


def run_all(retriever: HybridRetriever, questions: list[dict]) -> dict:
    return {mode: evaluate(retriever, questions, mode) for mode in MODES}


def load_questions(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))
