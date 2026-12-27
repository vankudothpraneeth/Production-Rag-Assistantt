"""Optional FastAPI service: POST /ask, GET /health, GET /eval.

Run: uvicorn api:app --port 8000
"""
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel

from src.answering import answer_question
from src.chunking import load_corpus
from src.evaluation import load_questions, run_all
from src.retrieval import HybridRetriever

ROOT = Path(__file__).parent
retriever = HybridRetriever(load_corpus(ROOT / "data" / "corpus"))
app = FastAPI(title="Production RAG Assistant")


class AskRequest(BaseModel):
    question: str
    mode: str = "hybrid_rerank"
    top_k: int = 5
    use_ollama: bool = False


@app.get("/health")
def health():
    return {"status": "ok", "chunks": len(retriever.chunks),
            "dense_engine": retriever.dense_engine}


@app.post("/ask")
def ask(req: AskRequest):
    ans = answer_question(retriever, req.question, mode=req.mode,
                          top_k=req.top_k, use_ollama=req.use_ollama)
    return {"answer": ans.text, "citations": ans.citations,
            "confidence": ans.confidence, "abstained": ans.abstained,
            "engine": ans.engine}


@app.get("/eval")
def evaluate():
    questions = load_questions(ROOT / "data" / "eval_questions.json")
    results = run_all(retriever, questions)
    return {m: {k: v for k, v in r.items() if k != "failures"}
            for m, r in results.items()}
