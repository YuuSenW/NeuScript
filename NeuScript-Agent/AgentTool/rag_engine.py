"""Retrieve papers with Chroma and BM25, then rerank fused results.

Both indexes persist under PaperReference/. Rebuild them when the corpus
changes. If the cross-encoder is unavailable, retain the fused ranking.
"""

import json
import os
import pickle
import re

from langchain_community.document_loaders import JSONLoader
from langchain_community.vectorstores import Chroma
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

import config


CHROMA_PERSIST_DIR = "PaperReference"
BM25_INDEX_PATH = os.path.join(CHROMA_PERSIST_DIR, "bm25_index.pkl")

_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "of", "at", "by", "for", "with",
    "about", "against", "between", "into", "through", "during", "before", "after",
    "above", "below", "to", "from", "up", "down", "in", "out", "on", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "any", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too",
    "very", "can", "will", "just", "should", "now", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "having", "do", "does", "did",
    "doing", "this", "that", "these", "those", "it", "its", "we", "they", "them",
    "he", "she", "his", "her", "i", "you", "as", "also", "may", "might", "could",
    "would", "shall", "must", "et", "al", "using", "used", "use", "via", "within",
    "without", "among", "since", "thus", "however", "therefore", "although",
    "whereas", "while", "which", "who", "whom", "whose", "what", "their", "upon",
    "study", "studies", "results", "result", "show", "showed", "shows", "found",
    "effect", "effects", "based", "data", "model", "models", "method", "methods",
})


def _tokenize(text: str) -> list:
    """Lowercase English tokens and filter stop words."""
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    return [t for t in tokens if t not in _STOPWORDS]


def _load_raw_docs() -> list:
    """Read title and text pairs, skipping malformed records."""
    loader = JSONLoader(
        file_path=config.RAG_DATA_PATH,
        jq_schema=".[] | {title: .title, text: .text}",
        text_content=False,
    )
    docs = []
    for d in loader.load():
        try:
            item = json.loads(d.page_content)
        except json.JSONDecodeError:
            continue
        if item.get("title") and item.get("text"):
            docs.append({"title": item["title"], "text": item["text"]})
    return docs


def _rrf_fuse(ranked_lists: list) -> list:
    """Fuse ranked lists by title and return documents in descending reciprocal rank score."""
    scores = {}
    docs_by_title = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked):
            title = doc["title"]
            docs_by_title[title] = doc
            scores[title] = scores.get(title, 0.0) + 1.0 / (config.RRF_K + rank + 1)
    fused_titles = sorted(scores, key=lambda t: -scores[t])
    return [docs_by_title[t] for t in fused_titles]


class RAGEngine:
    def __init__(self, embeddings):
        self.embeddings = embeddings
        self.vectorstore = None
        self.bm25 = None
        self.bm25_docs = []
        self.reranker = None

        # Reuse persisted vectors when available.
        if os.path.isfile(os.path.join(CHROMA_PERSIST_DIR, "chroma.sqlite3")):
            print(f"--- [RAG] Loading existing vector store from {CHROMA_PERSIST_DIR} ...")
            self.vectorstore = Chroma(
                persist_directory=CHROMA_PERSIST_DIR,
                embedding_function=embeddings,
            )
        else:
            # Build the initial index from the reference corpus.
            print(f"--- [RAG] Building vector store from {config.RAG_DATA_PATH} ...")
            loader = JSONLoader(
                file_path=config.RAG_DATA_PATH,
                jq_schema=".[] | {title: .title, text: .text}",
                text_content=False,
            )
            documents = loader.load()
            os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
            self.vectorstore = Chroma.from_documents(
                documents, embeddings,
                persist_directory=CHROMA_PERSIST_DIR,
            )

        if config.ABLATION.get("bm25_retrieval", True):
            self._load_bm25()

        if config.ABLATION.get("rerank", True):
            self._load_reranker()

        vec_count = self.vectorstore._collection.count() if self.vectorstore else 0
        bm25_info = f", BM25 index: {len(self.bm25_docs)} docs" if self.bm25 else ", BM25: disabled"
        print(f"--- [RAG] Vector store ready with {vec_count} documents{bm25_info}.")

    def _load_bm25(self):
        """Load the BM25 cache or rebuild it from the corpus if missing or unreadable."""
        if os.path.isfile(BM25_INDEX_PATH):
            print(f"--- [RAG] Loading existing BM25 index from {BM25_INDEX_PATH} ...")
            try:
                with open(BM25_INDEX_PATH, "rb") as f:
                    data = pickle.load(f)
                self.bm25 = data["bm25"]
                self.bm25_docs = data["docs"]
                return
            except Exception as e:
                print(f"--- [RAG] Failed to load BM25 index ({e}), rebuilding ...")

        docs = _load_raw_docs()
        if not docs:
            print("--- [RAG] No documents in RAG.json, BM25 disabled (vector-only).")
            return
        print(f"--- [RAG] Building BM25 index from {len(docs)} documents "
              f"(k1={config.BM25_K1}, b={config.BM25_B}) ...")
        corpus = [_tokenize(d["text"]) for d in docs]
        self.bm25 = BM25Okapi(corpus, k1=config.BM25_K1, b=config.BM25_B)
        self.bm25_docs = docs
        os.makedirs(CHROMA_PERSIST_DIR, exist_ok=True)
        with open(BM25_INDEX_PATH, "wb") as f:
            pickle.dump({"bm25": self.bm25, "docs": docs}, f)

    def _load_reranker(self):
        """Load the optional local cross-encoder."""
        path = config.RERANKER_PATH
        if not path or not os.path.isdir(path):
            print(f"--- [RAG] Reranker model not found at {path!r}; "
                  f"rerank disabled (fallback: fused top-N).")
            return
        try:
            self.reranker = CrossEncoder(path, max_length=512)
            print(f"--- [RAG] Reranker loaded from {path}.")
        except Exception as e:
            print(f"--- [RAG] Reranker load failed ({e}); rerank disabled.")
            self.reranker = None

    def _vector_search(self, query: str, k: int) -> list:
        """Return title and text pairs ordered by vector similarity."""
        docs = self.vectorstore.similarity_search(query, k=k)
        results = []
        for d in docs:
            try:
                item = json.loads(d.page_content)
            except json.JSONDecodeError:
                continue
            if item.get("title") and item.get("text"):
                results.append({"title": item["title"], "text": item["text"]})
        return results

    def _bm25_search(self, query: str, k: int) -> list:
        """Return title and text pairs ordered by BM25 score."""
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(_tokenize(query))
        ranked = sorted(
            ((s, i) for i, s in enumerate(scores) if s > 0),
            key=lambda x: -x[0],
        )[:k]
        return [self.bm25_docs[i] for _, i in ranked]

    def search(self, query: str, k: int = None, max_text_len: int = -1) -> list:
        """Retrieve and fuse candidates. A text limit of -1 uses the configured limit and 0 keeps full text."""
        if k is None:
            k = config.RAG_TOP_K
        if max_text_len == -1:
            max_text_len = config.RAG_MAX_TEXT_LEN

        vector_ranked = self._vector_search(query, k)
        bm25_ranked = self._bm25_search(query, k)

        if bm25_ranked:
            fused = _rrf_fuse([vector_ranked, bm25_ranked])[:k]
            print(f"--- [RAG] Hybrid: vector {len(vector_ranked)} + BM25 {len(bm25_ranked)}"
                  f" → RRF fused {len(fused)}")
        else:
            fused = vector_ranked
            print(f"--- [RAG] Vector-only: {len(fused)} docs (BM25 disabled)")

        results = []
        for item in fused:
            text = item["text"]
            if max_text_len is not None and max_text_len > 0:
                text = text[:max_text_len]
            results.append({"title": item["title"], "text": text})
        return results

    def rerank(self, query: str, docs: list, top_n: int = None) -> list:
        """Rank candidates with the cross-encoder or return the leading fused results."""
        if top_n is None:
            top_n = config.RAG_PROMPT_TOP_K
        if not docs:
            return docs
        if self.reranker is None:
            return docs[:top_n]

        pairs = [(query, d["text"][: config.RERANK_MAX_TEXT_LEN]) for d in docs]
        scores = self.reranker.predict(pairs)
        ranked = sorted(zip(scores, docs), key=lambda x: -x[0])
        top = [d for _, d in ranked[:top_n]]
        print(f"--- [RAG] Reranked {len(docs)} → top {len(top)}: "
              f"{[d['title'][:50] for d in top]}")
        return top
