import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.answering import answer_question
from src.chunking import (chunk_text, file_fingerprint, index_upload,
                          load_corpus, load_text_bytes)
from src.evaluation import (evaluate, load_questions, ndcg_at_k,
                            recall_at_k, reciprocal_rank)
from src.retrieval import HybridRetriever, rrf_fuse, tokenize

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = load_corpus(ROOT / "data" / "corpus")
RETRIEVER = HybridRetriever(CHUNKS)
QUESTIONS = load_questions(ROOT / "data" / "eval_questions.json")


def test_corpus_loads_with_metadata():
    assert len(CHUNKS) == 60
    assert len({c.doc_id for c in CHUNKS}) == 10
    assert all(c.title and c.heading and c.citation for c in CHUNKS)


def test_chunking_overlap_and_sections():
    text = "# Doc\n\n## Alpha\n\n" + " ".join(f"word{i}" for i in range(300))
    chunks = chunk_text(text, "doc", max_words=100, overlap_words=20)
    assert len(chunks) >= 3
    assert all(c.heading == "Alpha" for c in chunks)
    # 20-word overlap: tail of chunk 0 == head of chunk 1
    assert chunks[0].text.split()[-20:] == chunks[1].text.split()[:20]


def test_tokenize_removes_stopwords():
    assert tokenize("What is the battery level?") == ["battery", "level"]


def test_bm25_ranks_relevant_doc_first():
    results = RETRIEVER.search("battery charging dock indicator amber",
                               mode="bm25")
    assert results[0].chunk.doc_id == "battery-guide"


def test_hybrid_rerank_finds_leave_policy():
    results = RETRIEVER.search("annual leave days employees",
                               mode="hybrid_rerank")
    assert results[0].chunk.doc_id == "leave-policy"
    assert results[0].bm25 > 0 and results[0].dense > 0


def test_rrf_fusion_math():
    fused = rrf_fuse([[1, 2, 3], [2, 1, 3]], k=60)
    assert fused[1] == fused[2] > fused[3]


def test_answer_has_citation_and_keyword():
    ans = answer_question(RETRIEVER, "How many days of annual leave?")
    assert not ans.abstained
    assert "24 days" in ans.text
    assert any("Leave Policy" in c for c in ans.citations)


def test_abstains_on_out_of_scope():
    ans = answer_question(RETRIEVER, "Who won the football world cup?")
    assert ans.abstained and ans.citations == []


def test_ollama_unreachable_never_faked(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:9")
    ans = answer_question(RETRIEVER, "How many days of annual leave?",
                          use_ollama=True)
    assert "not faked" in ans.engine
    assert "24 days" in ans.text


def test_metric_math():
    ranked = ["a", "b", "c"]
    assert recall_at_k(ranked, "b", 2) == 1.0
    assert recall_at_k(ranked, "c", 2) == 0.0
    assert reciprocal_rank(ranked, "c") == 1 / 3
    assert ndcg_at_k(ranked, "a") == 1.0
    assert 0 < ndcg_at_k(ranked, "c") < 1.0


def test_eval_set_shape_and_quality_floor():
    assert len(QUESTIONS) == 102
    result = evaluate(RETRIEVER, QUESTIONS, "hybrid_rerank")
    assert result["recall@5"] >= 0.95
    assert result["citation_accuracy"] >= 0.90
    assert result["abstention_correctness"] >= 0.75


def test_load_text_bytes_txt_and_bad_type():
    text, engine = load_text_bytes("note.txt", b"# Hi\n\nhello world")
    assert "hello" in text and engine == "plain text"
    try:
        load_text_bytes("x.docx", b"nope")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_upload_indexed_once_per_file_identity():
    # Streamlit reruns the script while a file sits in the uploader;
    # the same file must not be indexed again on every rerun.
    store = {}
    data = b"# Notes\n\n## Alpha\n\n" + b"word " * 40
    chunks = chunk_text(data.decode(), "notes")
    assert index_upload(store, "notes.md", data, chunks) is True
    assert index_upload(store, "notes.md", data, chunks) is False
    assert index_upload(store, "notes.md", data, chunks) is False
    assert sum(len(v) for v in store.values()) == len(chunks)
    # Same name, changed content -> a different document, indexed too.
    changed = data + b"extra"
    assert file_fingerprint("notes.md", changed) != \
        file_fingerprint("notes.md", data)
    assert index_upload(store, "notes.md", changed, chunks) is True
    assert len(store) == 2
