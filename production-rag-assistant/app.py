"""Production RAG Assistant — chat-first Streamlit UI.

Identity: a calm, paper-and-ink reading room. Conversation in the centre,
proof (citation cards) attached to every answer, and an abstention state
that looks deliberately different from a confident answer.

Light core runs instantly offline: BM25 + TF-IDF hybrid retrieval,
extractive grounded answers with citations, explicit abstention.
Full setup (requirements-ai.txt) adds sentence-transformers embeddings,
a cross-encoder reranker, Docling PDF extraction and Ollama generation —
each engine is labelled in the UI; nothing is faked when unavailable.
"""
import html
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.answering import answer_question, ollama_status
from src.chunking import (chunk_text, file_fingerprint, index_upload,
                          load_corpus, load_text_bytes)
from src.evaluation import load_questions, run_all
from src.retrieval import HybridRetriever

ROOT = Path(__file__).parent
st.set_page_config(page_title="Production RAG Assistant — answers with proof",
                   page_icon="🔎", layout="wide",
                   initial_sidebar_state="collapsed")

# ---------------------------------------------------------------- styling
# Warm paper, deep teal ink, amber for proof. Serif display type so this
# reads like a document tool, not a dashboard.
st.markdown("""
<style>
:root{--paper:#faf7f0;--ink:#173a35;--teal:#0f766e;--amber:#b45309;
--line:#e5ddcb;--card:#fffdf7;--muted:#6b7a72}
.stApp{background:var(--paper);color:var(--ink)}
.block-container{max-width:980px;padding-top:3.6rem}
h1,h2,h3{font-family:Georgia,'Times New Roman',serif!important;color:var(--ink)}
p,li,label,.stCaption{color:var(--ink)}
[data-testid="stSidebar"]{background:#f1ebdb;border-right:1px solid var(--line)}
.eyebrow{letter-spacing:.18em;text-transform:uppercase;font-size:.72rem;
font-weight:700;color:var(--teal)}
.hero h1{font-size:2.7rem;line-height:1.08;margin:.35rem 0 .6rem}
.hero .lede{font-size:1.08rem;color:#33524b;max-width:44rem}
.chips{display:flex;flex-wrap:wrap;gap:.5rem;margin:1rem 0 .4rem}
.chip{background:var(--card);border:1px solid var(--line);border-radius:999px;
padding:.42rem .85rem;font-size:.86rem}
.chip b{color:var(--teal)}
.who{display:flex;gap:1rem;flex-wrap:wrap;margin:.8rem 0 1.2rem}
.who div{flex:1 1 260px;background:var(--card);border:1px solid var(--line);
border-radius:14px;padding:.85rem 1rem;font-size:.92rem}
.who b{display:block;margin-bottom:.25rem}
.askbox{background:var(--card);border:1.5px solid var(--teal);border-radius:18px;
padding:1.1rem 1.2rem .6rem;box-shadow:0 10px 30px rgba(23,58,53,.08)}
.empty{border:1.5px dashed #c9bfa4;border-radius:16px;padding:1.1rem 1.2rem;
color:#33524b;background:#fffdf7;margin-top:1rem}
.qbubble{background:var(--teal);color:#fff;border-radius:16px 16px 4px 16px;
padding:.7rem 1rem;margin:1.4rem 0 .5rem auto;max-width:82%;width:fit-content}
.ans{background:var(--card);border:1px solid var(--line);border-left:5px solid var(--teal);
border-radius:6px 16px 16px 16px;padding:1rem 1.15rem;max-width:94%}
.ans.abstain{border-left-color:var(--amber);border-style:dashed;
background:#fdf6e3}
.badge{display:inline-block;border-radius:999px;padding:.16rem .65rem;
font-size:.76rem;font-weight:700;letter-spacing:.02em}
.badge.high{background:#d9efe6;color:#065f46}
.badge.mid{background:#fdeec9;color:#92400e}
.badge.abstain{background:#fde68a;color:#78350f}
.cite{background:#fff;border:1px solid var(--line);border-top:3px solid var(--amber);
border-radius:10px;padding:.75rem .9rem;height:100%}
.cite .src{font-weight:700;font-size:.88rem}
.cite .snip{font-size:.84rem;color:#45564f;margin-top:.35rem}
.cite .score{font-size:.74rem;color:var(--amber);font-weight:700;
letter-spacing:.06em;text-transform:uppercase}
.stButton>button{border-radius:999px;border:1px solid var(--teal);
color:var(--teal);background:#fff}
.stButton>button:hover,.stButton>button:focus,.stButton>button:active{background:var(--teal);color:#fff!important}
.stButton>button:hover *, .stButton>button:focus *{color:#fff!important}
div[data-testid="stFormSubmitButton"]>button{background:var(--teal);color:#fff!important;
font-weight:700}
div[data-testid="stFormSubmitButton"]>button p{color:#fff!important}
</style>""", unsafe_allow_html=True)


@st.cache_resource
def base_chunks():
    return load_corpus(ROOT / "data" / "corpus")


# Uploaded documents, keyed by file identity (name+size+hash) so a file
# sitting in the uploader is indexed once, not once per Streamlit rerun.
if "uploaded_docs" not in st.session_state:
    st.session_state.uploaded_docs = {}
if "removed_uploads" not in st.session_state:
    # Fingerprints the user explicitly removed while the file is still
    # sitting in the uploader widget — without this, the rerun after
    # removal would simply index it again.
    st.session_state.removed_uploads = set()
if "history" not in st.session_state:
    st.session_state.history = []

chunks = base_chunks() + [c for doc in st.session_state.uploaded_docs.values()
                          for c in doc]


def get_retriever(all_chunks):
    """One retriever per session, rebuilt only when the chunk set changes.

    Persisting it in session state is what makes "Enable embeddings"
    stick: previously a fresh retriever was built on every rerun, so the
    enabled engines were discarded on the next interaction. If the chunk
    set changes (upload/removal) while full-AI engines are on, they are
    re-enabled on the rebuilt retriever so new chunks get embedded too.
    """
    import hashlib
    key = hashlib.sha1(
        "|".join(c.chunk_id for c in all_chunks).encode()).hexdigest()
    if st.session_state.get("retriever_key") != key:
        fresh = HybridRetriever(all_chunks)
        if st.session_state.get("embeddings_enabled"):
            fresh.try_enable_embeddings()
        if st.session_state.get("cross_encoder_enabled"):
            st.session_state.cross_encoder_status = \
                fresh.try_enable_cross_encoder()
        st.session_state.retriever = fresh
        st.session_state.retriever_key = key
    return st.session_state.retriever


retriever = get_retriever(chunks)

# Headline outcome, read from the committed eval — never hard-coded.
_eval_path = ROOT / "data" / "eval_results.json"
_head = (json.loads(_eval_path.read_text())["hybrid_rerank"]
         if _eval_path.exists() else None)

# ---------------------------------------------------------------- hero
st.markdown(f"""
<div class="hero">
<div class="eyebrow">Production RAG Assistant</div>
<h1>Answers from your documents,<br>with proof.</h1>
<p class="lede">Internal docs are where answers go to hide. Ask in plain
words: you get the answer, the exact passages it came from — or an honest
“I don’t know” instead of a confident guess.</p>
</div>
<div class="chips">
<span class="chip"><b>{_head['recall@5']:.3f}</b> recall@5</span>
<span class="chip"><b>{_head['citation_accuracy']:.3f}</b> citation accuracy</span>
<span class="chip"><b>102</b> graded questions</span>
<span class="chip"><b>{len(chunks)}</b> chunks · <b>{len({c.doc_id for c in chunks})}</b> documents indexed</span>
</div>
<div class="who">
<div><b>The problem</b>Keyword search returns documents, not answers.
A bare LLM returns answers, not evidence.</div>
<div><b>Who it’s for</b>Support, ops and engineering teams who need an
answer they can defend — with the source attached.</div>
<div><b>How to judge it</b>Ask below, read the citation cards, then ask
something the documents don't contain and watch it abstain. Full numbers in “Proof”.</div>
</div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Engine room")
    st.caption("Defaults are the honest light core. Everything here is "
               "labelled — an unavailable engine is never faked.")
    mode = st.selectbox(
        "Retrieval mode", ["hybrid_rerank", "hybrid", "bm25"],
        format_func=lambda m: {
            "hybrid_rerank": "Hybrid + rerank (best)",
            "hybrid": "Hybrid (BM25 + dense)",
            "bm25": "BM25 only (baseline)"}[m],
        help="Hybrid fuses BM25 keyword search with dense vectors via "
             "Reciprocal Rank Fusion, then reranks. BM25-only is the "
             "baseline the eval compares against.")
    top_k = st.slider("Passages retrieved (top-k)", 1, 10, 5,
                      help="How many chunks are fetched before answering. "
                           "More context, more noise.")
    st.caption(f"Dense engine: **{retriever.dense_engine}**")
    if st.session_state.get("cross_encoder_status"):
        st.caption(f"Reranker: **{st.session_state.cross_encoder_status}**")
    if st.button("Enable embeddings + cross-encoder (full setup)",
                 help="Needs requirements-ai.txt. Without it, this reports "
                      "what is missing instead of pretending. The choice "
                      "persists for the session."):
        with st.spinner("Loading full-AI engines…"):
            dense_msg = retriever.try_enable_embeddings()
            cross_msg = retriever.try_enable_cross_encoder()
        # Remember only what actually enabled, so a rebuilt retriever
        # (after an upload) re-enables it; failures stay honestly labelled.
        st.session_state.embeddings_enabled = \
            dense_msg.startswith("sentence-transformers")
        st.session_state.cross_encoder_enabled = \
            cross_msg.startswith("cross-encoder")
        st.session_state.cross_encoder_status = cross_msg
        st.info(dense_msg)
        st.info(cross_msg)
    st.divider()
    st.subheader("Generation")
    use_ollama = st.checkbox(
        "Use Ollama for generation", value=False,
        help="Off = extractive answers quoted from retrieved text. "
             "On but unreachable = extractive, labelled.")
    if st.button("Check Ollama connection"):
        ok, msg = ollama_status()
        (st.success if ok else st.warning)(msg)
    st.divider()
    st.metric("Indexed chunks", len(chunks))
    st.metric("Documents", len({c.doc_id for c in chunks}))

# ---------------------------------------------------------------- nav
tab_ask, tab_why, tab_proof, tab_library = st.tabs(
    ["💬 Ask", "🔬 Why this answer?", "📊 Proof (evaluation)",
     "🗂 Library"])

EXAMPLES = [
    "What payload capacity and reach does the Atlas-6 have?",
    "How many days of annual leave do employees get?",
    "What is the company's stock price today?",
    "How often does a robot get serviced?",
]


def render_answer(question, ans):
    st.markdown(f'<div class="qbubble">{html.escape(question)}</div>',
                unsafe_allow_html=True)
    if ans.abstained:
        badge = '<span class="badge abstain">◐ Abstained — not in the documents</span>'
        body = (f"<b>I don’t know — and that’s the point.</b><br>"
                f"{html.escape(ans.text)}<br><small>Retrieval confidence "
                f"{ans.confidence:.2f} was too low to answer responsibly. "
                f"Try rephrasing, or add the missing document in Library."
                f"</small>")
        cls = "ans abstain"
    else:
        level = "high" if ans.confidence >= 0.6 else "mid"
        label = "● Grounded answer" if level == "high" else "◐ Grounded, lower confidence"
        badge = f'<span class="badge {level}">{label} · confidence {ans.confidence:.2f}</span>'
        body = html.escape(ans.text)
        cls = "ans"
    st.markdown(f'<div class="{cls}">{badge}<p style="margin:.6rem 0 0">'
                f'{body}</p><small>Engine: {html.escape(ans.engine)}</small>'
                f'</div>', unsafe_allow_html=True)
    if not ans.abstained and ans.results:
        st.caption("Proof — the passages this answer came from:")
        cols = st.columns(min(3, len(ans.results)))
        for col, r in zip(cols, ans.results[:3]):
            with col:
                st.markdown(
                    f'<div class="cite"><div class="score">Source · '
                    f'score {r.score:.3f}</div>'
                    f'<div class="src">{html.escape(r.chunk.title)}'
                    f'<br><small>{html.escape(r.chunk.heading)}</small></div>'
                    f'<div class="snip">{html.escape(r.chunk.text[:240])}…'
                    f'</div></div>', unsafe_allow_html=True)


with tab_ask:
    st.markdown('<div class="askbox"><b>Ask the documents</b> '
                '<small>— try an example, or type your own. The third '
                'example is a trap: the corpus has no stock price, so a '
                'good system abstains.</small></div>', unsafe_allow_html=True)
    cols = st.columns(2)
    clicked = None
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, width='stretch',
                              key=f"ex{i}"):
            clicked = ex
    with st.form("ask_form", clear_on_submit=True):
        typed = st.text_input(
            "Your question", placeholder="e.g. When does a robot go charge itself?",
            label_visibility="collapsed",
            help="Answered only from the indexed documents, with citations.")
        submitted = st.form_submit_button("Ask with proof →",
                                          width='stretch')
    question = clicked or (typed.strip() if submitted and typed.strip() else None)
    if question:
        with st.spinner("Retrieving passages and checking confidence…"):
            ans = answer_question(retriever, question, mode=mode,
                                  top_k=top_k, use_ollama=use_ollama)
        st.session_state.history.append((question, ans))
    if not st.session_state.history:
        st.markdown(
            '<div class="empty"><b>No questions yet.</b><br>'
            '1 · Pick an example above (start with the Atlas-6 payload).<br>'
            '2 · Read the answer <i>and</i> its citation cards.<br>'
            '3 · Ask the stock-price question — watch the amber abstention state '
            'instead of an invented number.</div>',
            unsafe_allow_html=True)
    for q, ans in reversed(st.session_state.history):
        render_answer(q, ans)
    if st.session_state.history and st.button("Clear conversation"):
        st.session_state.history = []
        st.rerun()

with tab_why:
    st.subheader("Why this answer? Inspect the retrieval")
    st.caption("The same ranking the chat used — scores exposed, nothing "
               "hidden behind the answer.")
    query = st.text_input("Inspect retrieval for query",
                          "battery charging low level behaviour",
                          help="See which chunks rank, and why, before any "
                               "answer is written.")
    if query:
        results = retriever.search(query, top_k=top_k, mode=mode)
        conf = retriever.confidence(query, results)
        c1, c2, c3 = st.columns(3)
        c1.metric("Retrieval confidence", f"{conf:.2f}",
                  help="Below the abstention threshold, the chat says "
                       "“I don’t know” instead of answering.")
        short_engine = ("Embeddings" if retriever.dense_engine.startswith(
            "sentence-transformers") else "TF-IDF cosine")
        c2.metric("Dense engine", short_engine,
                  help=retriever.dense_engine)
        c3.metric("Mode", mode)
        if not results:
            st.info("No passages matched. In the Ask tab this becomes an "
                    "abstention, not a guess.")
        rows = [{"rank": i + 1, "document": r.chunk.title,
                 "heading": r.chunk.heading, "score": round(r.score, 4),
                 "bm25": round(r.bm25, 3), "dense": round(r.dense, 3),
                 "rerank": round(r.rerank, 3),
                 "chunk": r.chunk.text[:220] + "…"}
                for i, r in enumerate(results)]
        st.dataframe(pd.DataFrame(rows), width='stretch')

with tab_proof:
    st.subheader("Proof, not promises")
    st.write("Graded eval set: **102 questions** (84 answerable incl. 24 "
             "paraphrased hard questions, 18 abstention) over the sample "
             "corpus, baseline included. Metrics are doc-level; see "
             "`scripts/run_eval.py`.")
    results_path = ROOT / "data" / "eval_results.json"
    if st.button("Run evaluation now",
                 help="Recomputes every mode live over the sample corpus."
                 ) or not results_path.exists():
        results = run_all(HybridRetriever(base_chunks()),
                          load_questions(ROOT / "data" / "eval_questions.json"))
        results_path.write_text(json.dumps(results, indent=2))
    else:
        results = json.loads(results_path.read_text())
    table = pd.DataFrame([
        {"mode": m, "recall@5": r["recall@5"], "MRR": r["mrr"],
         "nDCG@5": r["ndcg@5"], "citation accuracy": r["citation_accuracy"],
         "answer keyword": r["answer_keyword_accuracy"],
         "abstention": r["abstention_correctness"]}
        for m, r in results.items()])
    st.dataframe(table, width='stretch')
    melted = table.melt(id_vars="mode", var_name="metric", value_name="score")
    fig = px.bar(melted, x="metric", y="score", color="mode",
                 barmode="group", range_y=[0, 1],
                 color_discrete_sequence=["#c9bfa4", "#5aa79c", "#0f766e"])
    fig.update_layout(paper_bgcolor="#faf7f0", plot_bgcolor="#faf7f0",
                      font_color="#173a35")
    st.plotly_chart(fig, width='stretch')
    failures = results["hybrid_rerank"]["failures"]
    st.subheader(f"Failure analysis — hybrid+rerank ({len(failures)} failures)")
    st.caption("Shown, not buried: paraphrase misses and near-miss "
               "abstention failures are exactly what the full-setup "
               "embeddings are meant to fix.")
    st.dataframe(pd.DataFrame(failures), width='stretch')

with tab_library:
    st.subheader("Library — what the assistant can read")
    st.caption("It can only answer from these documents. Add your own and "
               "ask about it immediately.")
    docs = {}
    for c in chunks:
        docs.setdefault(c.doc_id, {"document": c.title, "chunks": 0,
                                   "source": c.source})
        docs[c.doc_id]["chunks"] += 1
    st.dataframe(pd.DataFrame(docs.values()), width='stretch')
    uploaded = st.file_uploader(
        "Add a document (PDF, TXT, MD)", type=["pdf", "txt", "md"],
        help="Chunked and indexed once for this session only — nothing is "
             "uploaded anywhere. Removing it from the uploader keeps it "
             "indexed; use the button below to clear uploads.")
    if uploaded is None:
        # File cleared from the widget: a future upload of the same file
        # is a fresh choice, so forget past removals.
        st.session_state.removed_uploads = set()
    else:
        data = uploaded.getvalue()
        fingerprint = file_fingerprint(uploaded.name, data)
        if (fingerprint not in st.session_state.uploaded_docs
                and fingerprint not in st.session_state.removed_uploads):
            text, engine = load_text_bytes(uploaded.name, data)
            # Unique doc_id per file identity: a same-named file with
            # different content is a separate document, not a merge.
            doc_id = f"{Path(uploaded.name).stem}-{fingerprint.rsplit(':', 1)[-1][:8]}"
            new = chunk_text(text, doc_id=doc_id, source=uploaded.name)
            if index_upload(st.session_state.uploaded_docs,
                            uploaded.name, data, new):
                st.session_state.upload_flash = (
                    f"Indexed {len(new)} chunks from {uploaded.name} "
                    f"using {engine}. Ask about it in the Ask tab.")
                st.rerun()  # rebuild retriever/counts with the new doc
    if st.session_state.get("upload_flash"):
        st.success(st.session_state.pop("upload_flash"))
    if st.session_state.uploaded_docs:
        names = sorted({doc[0].source for doc in
                        st.session_state.uploaded_docs.values() if doc})
        st.caption("Uploaded this session: " + ", ".join(names))
        if st.button("Remove uploaded documents"):
            st.session_state.removed_uploads.update(
                st.session_state.uploaded_docs)
            st.session_state.uploaded_docs = {}
            st.rerun()

st.divider()
st.caption("Honest limits: sample corpus is original synthetic data; "
           "light-core dense retrieval is TF-IDF, not semantic embeddings "
           "(see Proof → failures). Full setup adds embeddings, a "
           "cross-encoder, Docling and Ollama — each labelled when active.")
