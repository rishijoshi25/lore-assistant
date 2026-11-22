"""
ingest.py

Pipeline: load lore_docs/*.txt -> clean wikitext -> chunk -> embed via
Gemini (gemini-embedding-001) -> build a FAISS index -> upload index + raw
docs to S3.

Expects each file in lore_docs/ to look like:
    title: Yennefer of Vengerberg
    source_url: https://witcher.fandom.com/wiki/Yennefer_of_Vengerberg
    category: character
    ---
    <article text>

Usage:
    pip install boto3 faiss-cpu numpy python-dotenv google-genai
    python ingest.py
"""

import json
import os
import re
import time
from pathlib import Path

import boto3
import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Must run before reading any environment variables or creating the client.
load_dotenv()

AWS_REGION = os.getenv("AWS_REGION")
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME")
S3_INDEX_KEY = "faiss_index/index.faiss"
S3_METADATA_KEY = "faiss_index/metadata.json"
S3_LORE_DOCS_PREFIX = "lore_docs/"

LORE_DOCS_DIR = Path("lore_docs")
LOCAL_INDEX_DIR = Path("faiss_index")
LOCAL_INDEX_PATH = LOCAL_INDEX_DIR / "index.faiss"
LOCAL_METADATA_PATH = LOCAL_INDEX_DIR / "metadata.json"

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL_NAME")
CHUNK_SIZE_WORDS = 200
CHUNK_OVERLAP_WORDS = 30

EMBED_BATCH_SIZE = 20
# Free tier allows ~100 embedding requests per minute, and each chunk in a
# batch seems to count as one. 20 chunks every 13s is about 90 per minute.
EMBED_BATCH_DELAY_SECONDS = 13.0
EMBED_MAX_RETRIES = 5
RATE_LIMIT_WAIT_SECONDS = 40  # the API asked for ~31s; add a margin


def parse_lore_file(path: Path) -> dict:
    contents = path.read_text(encoding="utf-8")
    header, _, text = contents.partition("\n---\n")

    data = {}

    for line in header.splitlines():
        key, _, value = line.partition(":")
        data[key.strip()] = value.strip()

    data["text"] = text.strip()
    data["filename"] = path.name
    return data


def load_documents(directory: Path) -> list[dict]:
    all_documents = []

    for lore_file in directory.glob("*.txt"):
        data = parse_lore_file(lore_file)

        if not data["text"]:
            print(f"No text found in file {lore_file}. Skipping...")
        else:
            all_documents.append(data)

    return all_documents


def remove_balanced(text: str, open_tok: str, close_tok: str) -> str:
    """Remove balanced/nested {{templates}} or {|tables|} entirely."""
    result = []
    depth = 0
    i, n = 0, len(text)
    ol, cl = len(open_tok), len(close_tok)
    while i < n:
        if text[i:i + ol] == open_tok:
            depth += 1
            i += ol
            continue
        if text[i:i + cl] == close_tok and depth > 0:
            depth -= 1
            i += cl
            continue
        if depth == 0:
            result.append(text[i])
        i += 1
    return "".join(result)


def clean_wikitext(text: str) -> str:
    """Strip MediaWiki markup down to readable plain text (best-effort)."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)          # comments
    text = re.sub(r"<ref[^>]*/>", "", text)                          # <ref/>
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL)  # <ref>...</ref>
    text = remove_balanced(text, "{{", "}}")                         # templates/infoboxes
    text = remove_balanced(text, "{|", "|}")                         # tables
    text = re.sub(r"\[\[(File|Image):[^\]]*\]\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\[Category:[^\]]*\]\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[\[[^\]|]*\|([^\]]*)\]\]", r"\1", text)         # [[link|text]] -> text
    text = re.sub(r"\[\[([^\]]*)\]\]", r"\1", text)                  # [[link]] -> link
    text = re.sub(r"\[https?://\S+\s+([^\]]*)\]", r"\1", text)       # [url text] -> text
    text = re.sub(r"\[https?://\S+\]", "", text)
    text = text.replace("'''", "").replace("''", "")                 # bold/italic
    text = re.sub(r"^=+\s*(.*?)\s*=+$", r"\1", text, flags=re.MULTILINE)  # == Header ==
    text = re.sub(r"<[^>]+>", "", text)                              # stray HTML tags
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> list[str]:
    chunked_text = []

    words = text.split()

    start = 0
    while start < len(words):
        chunk = ""

        if start + chunk_size > len(words):
            chunk = " ".join(words[start : len(words)])
            chunked_text.append(chunk)
            break

        chunk = " ".join(words[start : start + chunk_size])
        start += chunk_size - overlap

        chunked_text.append(chunk)

    return chunked_text


def build_chunk_records(docs: list[dict]) -> list[dict]:
    chunk_records = []

    for doc in docs:
        clean_text = clean_wikitext(doc["text"])
        chunks = chunk_text(clean_text)

        for chunk_index, chunk in enumerate(chunks):
            record = {
                "id": f"{doc['filename']}::chunk{chunk_index}",
                "title": doc['title'],
                "source_url": doc['source_url'],
                "category": doc['category'],
                "chunk_index": chunk_index,
                "text": chunk
            }

            chunk_records.append(record)

    return chunk_records


def get_gemini_client():
    return genai.Client(api_key=os.environ["API_KEY"])


def embed_texts(client, texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts in one API call. Returns one vector per text, in order."""
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT"),
    )

    return [e.values for e in response.embeddings]


def embed_all_chunks(client, records: list[dict]) -> list[dict]:
    successful_records = []
    total = len(records)

    for start in range(0, total, EMBED_BATCH_SIZE):
        batch = records[start : start + EMBED_BATCH_SIZE]
        texts = [r["text"] for r in batch]

        embeddings = None
        for attempt in range(1, EMBED_MAX_RETRIES + 1):
            try:
                embeddings = embed_texts(client, texts)
                if len(embeddings) != len(batch):
                    raise ValueError(
                        f"expected {len(batch)} embeddings, got {len(embeddings)}"
                    )
                break
            except Exception as e:
                embeddings = None
                print(
                    f"Batch at chunk {start + 1} failed "
                    f"(attempt {attempt}/{EMBED_MAX_RETRIES}): {e}"
                )
                if attempt < EMBED_MAX_RETRIES:
                    if "429" in str(e) or "RESOURCE_EXHAUSTED" in str(e):
                        print(f"Rate limit hit, waiting {RATE_LIMIT_WAIT_SECONDS}s...")
                        time.sleep(RATE_LIMIT_WAIT_SECONDS)
                    else:
                        time.sleep(2 ** attempt)  # short backoff for other errors

        if embeddings is None:
            print(f"Giving up on chunks {start + 1}-{start + len(batch)}")
            continue

        for record, embedding in zip(batch, embeddings):
            record["embedding"] = embedding
            successful_records.append(record)

        print(f"[{start + len(batch)}/{total}] embedded")
        time.sleep(EMBED_BATCH_DELAY_SECONDS)

    return successful_records


def build_faiss_index(records: list[dict]):
    embeddings = np.array([r["embedding"] for r in records], dtype="float32")

    # Scale every vector to length 1 so L2 distance ranks results the same way
    # cosine similarity would. The Lambda must do the same to the query vector.
    faiss.normalize_L2(embeddings)

    dim = embeddings.shape[1]
    print(f"Building index with dimension {dim}")

    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    return index


def save_index_locally(index, records: list[dict]) -> None:
    LOCAL_INDEX_DIR.mkdir(exist_ok=True)

    faiss.write_index(index, str(LOCAL_INDEX_PATH))

    metadata = [
        {
            "id": i,
            "title": record.get("title"),
            "source_url": record.get("source_url"),
            "category": record.get("category"),
            "chunk_index": record.get("chunk_index"),
            "text": record.get("text"),
        }
        for i, record in enumerate(records)
    ]

    with open(LOCAL_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)


def upload_to_s3() -> None:
    s3 = boto3.client("s3", region_name=AWS_REGION)

    s3.upload_file(str(LOCAL_INDEX_PATH), S3_BUCKET_NAME, S3_INDEX_KEY)
    print(f"Uploaded {LOCAL_INDEX_PATH} -> s3://{S3_BUCKET_NAME}/{S3_INDEX_KEY}")

    s3.upload_file(str(LOCAL_METADATA_PATH), S3_BUCKET_NAME, S3_METADATA_KEY)
    print(f"Uploaded {LOCAL_METADATA_PATH} -> s3://{S3_BUCKET_NAME}/{S3_METADATA_KEY}")

    for file_path in LORE_DOCS_DIR.glob("*.txt"):
        key = S3_LORE_DOCS_PREFIX + file_path.name
        s3.upload_file(str(file_path), S3_BUCKET_NAME, key)
        print(f"Uploaded {file_path} -> s3://{S3_BUCKET_NAME}/{key}")


def main():
    docs = load_documents(LORE_DOCS_DIR)
    print(f"Loaded {len(docs)} documents")

    chunk_records = build_chunk_records(docs)
    print(f"Built {len(chunk_records)} chunk records")

    gemini_client = get_gemini_client()
    embedded_records = embed_all_chunks(gemini_client, chunk_records)
    print(f"Embedded {len(embedded_records)}/{len(chunk_records)} chunks successfully")

    if not embedded_records:
        print("No chunks embedded successfully, aborting.")
        return

    faiss_index = build_faiss_index(embedded_records)

    save_index_locally(faiss_index, embedded_records)
    print(f"Saved index and metadata locally to {LOCAL_INDEX_DIR}")

    upload_to_s3()
    print(f"Uploaded index, metadata, and raw docs to S3 bucket {S3_BUCKET_NAME}")


if __name__ == "__main__":
    main()