"""Run the graded evaluation for all retrieval modes and write results."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chunking import load_corpus
from src.evaluation import load_questions, run_all
from src.retrieval import HybridRetriever


def main():
    chunks = load_corpus(ROOT / "data" / "corpus")
    questions = load_questions(ROOT / "data" / "eval_questions.json")
    retriever = HybridRetriever(chunks)
    results = run_all(retriever, questions)
    out = ROOT / "data" / "eval_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"corpus chunks: {len(chunks)}  questions: {len(questions)}")
    print(f"{'mode':<15}{'recall@5':>10}{'MRR':>8}{'nDCG@5':>9}"
          f"{'citation':>10}{'keyword':>9}{'abstain':>9}")
    for mode, r in results.items():
        print(f"{mode:<15}{r['recall@5']:>10}{r['mrr']:>8}{r['ndcg@5']:>9}"
              f"{r['citation_accuracy']:>10}{r['answer_keyword_accuracy']:>9}"
              f"{r['abstention_correctness']:>9}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
