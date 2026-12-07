"""
Build the ChromaDB vector database from the 20 files in docs/.

Run from the repo root:   python -m scripts.build_vector_db

Steps:
  1. read each document (line 1 = title, line 2 = source URL, rest = text)
  2. split the text into chunks of 700 characters with 100 characters of overlap
  3. embed every chunk ourselves (src/embeddings.py, all-MiniLM-L6-v2, 384 numbers)
  4. store chunks + their embeddings + metadata in the collection "diabetes_docs"
     (cosine distance, so the database ranks by the same measure we compute)
  5. self-check: search with a stored chunk's own text, it must come back first

The collection is deleted and rebuilt on every run, so the script is safe to re-run.
"""

import glob
import os

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHROMA_PATH, COLLECTION_NAME, DOCS_DIR
from src.embeddings import DIMENSIONS, MODEL_NAME, cosine_similarity, embed_query, embed_texts

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100


def load_chunks():
    """Read docs/*.txt and split them into chunks with their metadata."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    ids, texts, metas = [], [], []
    for path in sorted(glob.glob(os.path.join(DOCS_DIR, "*.txt"))):
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        title, url, body = lines[0].strip(), lines[1].strip(), "\n".join(lines[2:])
        topic = os.path.splitext(os.path.basename(path))[0]
        for i, chunk in enumerate(splitter.split_text(body)):
            ids.append(f"{topic}-{i}")
            texts.append(chunk)
            metas.append({"title": title, "source_url": url, "topic": topic})
    return ids, texts, metas


def main() -> None:
    ids, texts, metas = load_chunks()
    n_files = len(set(m["topic"] for m in metas))
    print(f"Read {n_files} files -> {len(texts)} chunks "
          f"({CHUNK_SIZE} characters, {CHUNK_OVERLAP} overlap)")

    print(f"Embedding {len(texts)} chunks with {MODEL_NAME} ...")
    vectors = embed_texts(texts)
    print(f"Embeddings: {vectors.shape[0]} vectors x {vectors.shape[1]} numbers")
    assert vectors.shape == (len(texts), DIMENSIONS), "unexpected embedding shape"

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # first run: nothing to delete
    collection = client.create_collection(
        COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "embedding_model": MODEL_NAME},
    )
    # We pass our own embeddings, so ChromaDB stores them as they are
    collection.add(ids=ids, documents=texts, metadatas=metas, embeddings=vectors.tolist())

    # Self-check: a chunk searched by its own text must be the closest match
    probe = len(texts) // 2
    query_vector = embed_query(texts[probe])
    res = collection.query(query_embeddings=[query_vector.tolist()], n_results=1,
                           include=["embeddings"])
    best_id = res["ids"][0][0]
    score = float(cosine_similarity(query_vector, [res["embeddings"][0][0]])[0])
    status = "OK" if best_id == ids[probe] else "WARNING: unexpected top match"
    print(f"Self-check: '{ids[probe]}' -> top match '{best_id}', similarity {score:.3f}  {status}")

    print(f"Database folder: {CHROMA_PATH}")
    print(f"Stored {collection.count()} chunks from {n_files} files")


if __name__ == "__main__":
    main()
