"""
Text embeddings and similarity, written out explicitly.

An embedding turns a piece of text into a list of numbers (a vector) so that
texts with similar meaning get vectors that point in similar directions.

Model: all-MiniLM-L6-v2, a sentence-transformer that gives 384 numbers per text.
It is the same model ChromaDB used automatically before; here we run it ourselves
through ChromaDB's bundled ONNX version (small, CPU only, no PyTorch needed),
so the stored vectors and the search results do not change.

Used by:
  scripts/build_vector_db.py  -> embed every document chunk before storing it
  src/vector_tool.py          -> embed the user's query and score the matches

Quick test from the repo root:   python -m src.embeddings
"""

import numpy as np
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

MODEL_NAME = "all-MiniLM-L6-v2"
DIMENSIONS = 384
BATCH_SIZE = 64

_model = None


def _get_model():
    """Load the embedding model once (downloads about 80 MB on the very first run)."""
    global _model
    if _model is None:
        _model = ONNXMiniLM_L6_V2()
    return _model


def normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale every vector to length 1, so cosine similarity = a plain dot product."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


def embed_texts(texts: list) -> np.ndarray:
    """Turn a list of texts into a matrix: one row (384 numbers) per text."""
    if not texts:
        return np.zeros((0, DIMENSIONS), dtype=np.float32)
    rows = []
    for start in range(0, len(texts), BATCH_SIZE):      # batches keep memory low
        batch = texts[start:start + BATCH_SIZE]
        rows.extend(_get_model()(batch))
    return normalize(np.asarray(rows))


def embed_query(text: str) -> np.ndarray:
    """Embed one question; returns a single 384-number vector."""
    return embed_texts([text])[0]


def cosine_similarity(query_vector: np.ndarray, doc_vectors: np.ndarray) -> np.ndarray:
    """
    Cosine similarity between one query vector and many document vectors.

        similarity = (q . d) / (|q| * |d|)

    1.0 = same meaning, about 0 = unrelated. Because both sides are normalized
    to length 1, this is just the dot product q . d for every document d.
    """
    q = normalize(query_vector)
    d = normalize(doc_vectors)
    return d @ q


if __name__ == "__main__":
    sentences = [
        "How can I prevent type 2 diabetes?",
        "Ways to lower my risk of getting diabetes",
        "What is the capital of France?",
    ]
    vectors = embed_texts(sentences)
    print(f"Model: {MODEL_NAME}, vectors: {vectors.shape} (texts x numbers)")
    print(f"First 5 numbers of sentence 1: {np.round(vectors[0][:5], 3)}")
    scores = cosine_similarity(vectors[0], vectors)
    for sentence, score in zip(sentences, scores):
        print(f"  similarity to sentence 1 = {score:.3f}  |  {sentence}")
