"""
Vector tool: semantic search over the 20 health documents in ChromaDB.

search_health_docs(query, k=3) -> dict (JSON-ready, never raises)

How a search works:
  1. embed the question ourselves          (src/embeddings.py -> 384 numbers)
  2. ask ChromaDB for the k nearest chunks  (its index finds candidates fast)
  3. compute cosine similarity ourselves    (query vector vs. each chunk vector)
  4. sort by similarity and return text, title, source URL and the score

Quick test from the repo root:   python -m src.vector_tool
"""

import chromadb
import numpy as np

from src.config import CHROMA_PATH, COLLECTION_NAME
from src.embeddings import cosine_similarity, embed_query

MAX_K = 5
_collection = None


def _get_collection():
    global _collection
    if _collection is None:
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _collection = client.get_collection(COLLECTION_NAME)
    return _collection


def search_health_docs(query: str, k: int = 3) -> dict:
    if not query or not query.strip():
        return {"status": "error", "message": "Query is empty"}
    try:
        k = max(1, min(int(k), MAX_K))

        # 1) our own embedding of the question
        query_vector = embed_query(query.strip())

        # 2) nearest chunks from the database, with their stored vectors
        res = _get_collection().query(
            query_embeddings=[query_vector.tolist()],
            n_results=k,
            include=["documents", "metadatas", "embeddings"],
        )
        documents, metadatas = res["documents"][0], res["metadatas"][0]
        if not documents:
            return {"status": "no_results", "message": "No relevant passages found"}

        # 3) our own similarity score for every returned chunk
        chunk_vectors = np.asarray(res["embeddings"][0], dtype=np.float32)
        similarities = cosine_similarity(query_vector, chunk_vectors)

        # 4) most similar first
        results = [
            {
                "text": documents[i],
                "title": metadatas[i]["title"],
                "source_url": metadatas[i]["source_url"],
                "similarity": round(float(similarities[i]), 3),
            }
            for i in np.argsort(-similarities)
        ]
        return {"status": "ok", "query": query, "results": results}
    except Exception as e:
        return {"status": "error", "message": f"Vector search failed: {e}"}


if __name__ == "__main__":
    for q in ["how to prevent prediabetes", "HbA1c test", "symptoms of high blood sugar"]:
        r = search_health_docs(q)
        print(f"\n{q}")
        for x in r.get("results", []):
            print(f"  {x['similarity']:.3f}  {x['title']}")
        if r["status"] != "ok":
            print(" ", r)
