"""
Part 3 -- RAG: sentence-wise chunking, local embeddings (all-MiniLM-L6-v2),
FAISS vector index, and document-level retrieval evaluation.

REQUIRES: sentence-transformers, faiss-cpu. Not installed in this sandbox
(no network to pip install), so this has not been executed here.
Run: pip install sentence-transformers faiss-cpu
     python3 part3/rag.py
"""
import re
import sys
import json

import numpy as np

sys.path.insert(0, ".")
from knowledge_base.docs import DOCUMENTS

SIMILARITY_THRESHOLD = 0.35  # cosine similarity floor for the groundedness guard (Task 8)


def sentence_chunk(text: str):
    # simple, dependency-free sentence splitter (period/!/? followed by space)
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def build_chunks():
    """Returns a list of {chunk_id, document_id, text} preserving chunk->parent mapping."""
    chunks = []
    for doc in DOCUMENTS:
        for i, sent in enumerate(sentence_chunk(doc["text"])):
            chunks.append({
                "chunk_id": f"{doc['id']}_c{i}",
                "document_id": doc["id"],
                "document_title": doc["title"],
                "text": sent,
            })
    return chunks


class VectorIndex:
    """Thin wrapper: sentence-transformers embeddings + FAISS flat index."""

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        import faiss
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.chunks = build_chunks()
        texts = [c["text"] for c in self.chunks]
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        self.dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)  # inner product on normalized vecs = cosine sim
        self.index.add(np.array(embeddings, dtype="float32"))

    def search(self, query: str, k: int = 3):
        from sentence_transformers import SentenceTransformer  # noqa: reuse self.model
        q_emb = self.model.encode([query], normalize_embeddings=True)
        scores, idxs = self.index.search(np.array(q_emb, dtype="float32"), k)
        results = []
        for score, idx in zip(scores[0], idxs[0]):
            if idx == -1:
                continue
            c = self.chunks[idx]
            results.append({**c, "similarity": float(score)})
        return results


# ---------------------------------------------------------------- retrieval evaluation
# 5 realistic test queries with a document-level relevance answer key (Task 1/10).
TEST_QUERIES = [
    {"query": "How long do I have to return a shirt I bought?",
     "relevant_docs": ["doc_apparel_returns"]},
    {"query": "When will I get my refund if I paid cash on delivery?",
     "relevant_docs": ["doc_cod_refunds"]},
    {"query": "Can I return an opened bottle of shampoo?",
     "relevant_docs": ["doc_beauty_returns"]},
    {"query": "My order arrived broken, what do I do?",
     "relevant_docs": ["doc_damaged_wrong_item"]},
    {"query": "How fast does delivery usually take?",
     "relevant_docs": ["doc_delivery_sla"]},
]


def evaluate_retrieval(index: "VectorIndex"):
    per_query = []
    for tq in TEST_QUERIES:
        results = index.search(tq["query"], k=3)
        retrieved_doc_ids = []
        for r in results:
            if r["document_id"] not in retrieved_doc_ids:
                retrieved_doc_ids.append(r["document_id"])  # dedup at document level
        relevant = set(tq["relevant_docs"])
        retrieved = set(retrieved_doc_ids)
        hits = relevant & retrieved
        precision_at_3 = len(hits) / len(retrieved_doc_ids) if retrieved_doc_ids else 0.0
        recall_at_3 = len(hits) / len(relevant) if relevant else 0.0
        per_query.append({
            "query": tq["query"],
            "relevant_docs": list(relevant),
            "retrieved_docs_deduped": retrieved_doc_ids,
            "hits": list(hits),
            "precision_at_3": round(precision_at_3, 4),
            "recall_at_3": round(recall_at_3, 4),
            "arithmetic": f"{len(hits)} hits / {len(retrieved_doc_ids)} retrieved docs = "
                          f"P@3={precision_at_3:.4f}; {len(hits)} hits / {len(relevant)} relevant docs "
                          f"= R@3={recall_at_3:.4f}",
        })
    avg_p = round(np.mean([q["precision_at_3"] for q in per_query]), 4)
    avg_r = round(np.mean([q["recall_at_3"] for q in per_query]), 4)
    return {"per_query": per_query, "avg_precision_at_3": avg_p, "avg_recall_at_3": avg_r}


if __name__ == "__main__":
    idx = VectorIndex()
    results = evaluate_retrieval(idx)
    print(json.dumps(results, indent=2))
    with open("evaluation/retrieval_eval.json", "w") as f:
        json.dump(results, f, indent=2)
