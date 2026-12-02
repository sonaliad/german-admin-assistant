"""Step 3 of the RAG pipeline: retrieve relevant chunks, then generate an answer.

Concepts:
- Retrieval: embed the question (with the "query: " prefix) and ask Chroma for
  the nearest chunk vectors.
- Grounding: the prompt tells the LLM to answer ONLY from the supplied context,
  and to cite sources as [1], [2]. This is what makes RAG answers checkable.
- Temperature 0: we want faithful, repeatable answers, not creative ones.

Usage:
    python ask.py "How do I register as unemployed?"
    python ask.py "How do I register as unemployed?" --show-chunks
"""
import argparse
import os
import sys

# The model is already cached locally, so skip the Hugging Face network check.
# Must be set before sentence_transformers is imported. (Remove this line if
# you ever need to download a different model.)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import chromadb
import requests
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/multilingual-e5-base"
DB_DIR = "./db"
COLLECTION = "german_admin"
OLLAMA_URL = "http://localhost:11434/api/chat"
LLM = "qwen2.5:7b"
TOP_K = 5

SYSTEM_PROMPT = (
    "You are an assistant that answers everyday admin questions about living in Germany (tax, insurance, registration, benefits).\n"
    "Rules:\n"
    "- Answer ONLY using the numbered context passages provided. Do not use outside knowledge.\n"
    "- The passages may be in German or English. Always answer in English.\n"
    "- Put a citation like [1] or [2] at the end of EACH statement or bullet, citing only the passage that supports it.\n"
    "- Write EVERY sentence in English. Translate German text into English; never copy German sentences.\n"
    "- Only for an official German term that has no good English equivalent, write the English translation first, "
    "then the German term in parentheses, e.g. 'landlord confirmation (Wohnungsgeberbestätigung)'.\n"
    "- Only list things the passage actually says you need or must do. Do not list form or service names as requirements.\n"
    "- If the answer is not in the context, say clearly that the provided sources do not contain it."
)


def retrieve(question, model, col, k=TOP_K):
    qv = model.encode(["query: " + question], normalize_embeddings=True)
    res = col.query(query_embeddings=qv.tolist(), n_results=k)
    return [
        {"text": d, "url": m["url"], "title": m["title"], "lang": m["lang"], "distance": dist}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def build_prompt(question, chunks):
    context = "\n\n".join(
        f"[{i}] (source: {c['url']})\n{c['text']}" for i, c in enumerate(chunks, 1)
    )
    return (
        f"Context (may be in German):\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer in ENGLISH ONLY, translating anything from the German passages. "
        "Cite each statement like [1]."
    )


def generate(prompt):
    r = requests.post(
        OLLAMA_URL,
        json={
            "model": LLM,
            "stream": False,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=300,
    )
    r.raise_for_status()
    return r.json()["message"]["content"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--show-chunks", action="store_true", help="print retrieved chunks")
    args = ap.parse_args()

    model = SentenceTransformer(MODEL_NAME)
    col = chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)
    chunks = retrieve(args.question, model, col)

    if args.show_chunks:
        print("=== Retrieved chunks ===")
        for i, c in enumerate(chunks, 1):
            print(f"\n[{i}] {c['lang']} distance={c['distance']:.3f} {c['url']}\n{c['text']}")
        print("\n========================\n")

    try:
        answer = generate(build_prompt(args.question, chunks))
    except requests.exceptions.ConnectionError:
        sys.exit("Cannot reach Ollama at localhost:11434. Start it with `ollama serve` "
                 "(or open the Ollama app).")

    print(answer)
    # Group chunk numbers by URL so the same page isn't listed repeatedly.
    by_url = {}
    for i, c in enumerate(chunks, 1):
        by_url.setdefault(c["url"], {"lang": c["lang"], "nums": []})["nums"].append(i)
    print("\nSources:")
    for url, info in by_url.items():
        nums = ", ".join(f"[{n}]" for n in info["nums"])
        print(f"{nums} ({info['lang']}) {url}")


if __name__ == "__main__":
    main()
