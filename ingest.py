"""Step 1 of the RAG pipeline: fetch pages, extract text, split into chunks.

Concept: chunking. Embedding models and LLM context windows work on limited
text, and retrieval is more precise when each unit covers ONE idea. So we split
pages into ~1200-character chunks along paragraph boundaries (never mid-sentence),
and repeat the last paragraph of each chunk at the start of the next one
("overlap") so an idea that straddles a boundary isn't lost.
"""
import hashlib
import json
import re
import sys

import requests
import trafilatura

CHUNK_SIZE = 1200  # target max characters per chunk
OVERLAP_PARAGRAPHS = 1
MIN_TEXT_CHARS = 300  # pages with less extracted text are treated as blocked/empty
HEADERS = {"User-Agent": "Mozilla/5.0 (learning project; local RAG experiment)"}


def read_sources(path="sources.txt"):
    with open(path, encoding="utf-8") as f:
        lines = [l.strip() for l in f]
    return [l for l in lines if l and not l.startswith("#")]


def fetch(url):
    r = requests.get(url, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.text


def extract(html):
    """trafilatura keeps the main content and drops menus/footers/cookie banners."""
    text = trafilatura.extract(html, include_comments=False, include_tables=True)
    meta = trafilatura.extract_metadata(html)
    title = (meta.title if meta and meta.title else "").strip()
    return text or "", title


def split_paragraphs(text):
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text)]
    return [p for p in paras if p]


def chunk_paragraphs(paras, size=CHUNK_SIZE, overlap=OVERLAP_PARAGRAPHS):
    chunks, current = [], []
    for p in paras:
        cur_len = sum(len(x) + 1 for x in current)
        if current and cur_len + len(p) > size:
            chunks.append("\n".join(current))
            current = current[-overlap:] if overlap else []  # carry overlap forward
        current.append(p)
    # flush the remainder, unless it is only the overlap we already emitted
    if current and (not chunks or "\n".join(current) != chunks[-1]):
        chunks.append("\n".join(current))
    return chunks


def main():
    urls = read_sources()
    n_chunks = 0
    seen = {}  # content hash -> first URL that had it
    with open("chunks.jsonl", "w", encoding="utf-8") as out:
        for url in urls:
            try:
                text, title = extract(fetch(url))
            except Exception as e:
                print(f"[FAIL] {url}: {e}")
                continue
            # Quality gate: blocked/captcha/empty pages yield very little text.
            if len(text) < MIN_TEXT_CHARS:
                print(f"[REJECT] {url}: only {len(text)} chars (< {MIN_TEXT_CHARS}), "
                      f"likely blocked or empty. Preview: {text[:80]!r}")
                continue
            # Skip pages whose text is identical to one we already have.
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if digest in seen:
                print(f"[DUPLICATE] {url}: same content as {seen[digest]}")
                continue
            seen[digest] = url

            lang = "en" if "/en/" in url.lower() else "de"  # bzst.de uses "/EN/"
            chunks = chunk_paragraphs(split_paragraphs(text))
            for i, c in enumerate(chunks):
                rec = {"id": f"{url}#{i}", "url": url, "title": title,
                       "lang": lang, "text": c}
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_chunks += len(chunks)
            print(f"[OK] {url}\n     lang={lang} chars={len(text)} chunks={len(chunks)} title={title!r}")
    print(f"\nWrote {n_chunks} chunks to chunks.jsonl")


if __name__ == "__main__":
    sys.exit(main())
