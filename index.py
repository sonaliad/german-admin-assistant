"""Step 2 of the RAG pipeline: embed every chunk and store it in ChromaDB.

Concepts:
- Embedding: a model turns text into a vector (768 numbers for e5-base). Texts
  with similar meaning, even in different languages, get nearby vectors.
- e5 prefixes: documents are embedded as "passage: <text>", questions as
  "query: <text>". The model was trained that way; skipping them hurts quality.
- Normalizing: vectors get length 1, so cosine similarity is a simple comparison.
- Chroma: stores vector + text + metadata and finds the nearest vectors fast.
"""
import json

import chromadb
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-base"
DB_DIR = "./db"
COLLECTION = "german_bureaucracy"


def load_chunks(path="chunks.jsonl"):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks")

    print(f"Loading model {MODEL_NAME} (first run downloads ~1 GB)...")
    model = SentenceTransformer(MODEL_NAME)

    texts = ["passage: " + c["text"] for c in chunks]
    print("Embedding...")
    vectors = model.encode(texts, batch_size=16, normalize_embeddings=True,
                           show_progress_bar=True)

    client = chromadb.PersistentClient(path=DB_DIR)
    # Start fresh so re-running never creates duplicates.
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass
    col = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    col.add(
        ids=[c["id"] for c in chunks],
        embeddings=vectors.tolist(),
        documents=[c["text"] for c in chunks],
        metadatas=[{"url": c["url"], "title": c["title"], "lang": c["lang"]}
                   for c in chunks],
    )
    print(f"Indexed {col.count()} chunks into {DB_DIR}")

    # Sanity check: an English question should surface relevant (often German) chunks.
    q = "How long do I have to register as unemployed?"
    qv = model.encode(["query: " + q], normalize_embeddings=True)
    res = col.query(query_embeddings=qv.tolist(), n_results=3)
    print(f"\nTest query: {q}")
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        print(f"\n[{meta['lang']}] distance={dist:.3f}  {meta['url']}\n{doc[:200]}...")


if __name__ == "__main__":
    main()
