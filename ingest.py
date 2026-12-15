"""
Offline Document Ingestion — Stage 01
Extracts text from documents, splits into overlapping chunks,
generates embeddings via Azure OpenAI, and persists a FAISS index.
"""

import json
import os
import glob
import ssl
import numpy as np
import faiss
import httpx
import truststore
from openai import OpenAI
import config


def extract_text_from_file(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        import fitz
        doc = fitz.open(file_path)
        return "\n".join(page.get_text() for page in doc)
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def split_into_chunks(text: str, source: str) -> list[dict]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + config.CHUNK_SIZE
        chunk_text = text[start:end]
        if chunk_text.strip():
            chunks.append({
                "text": chunk_text.strip(),
                "source": os.path.basename(source),
                "char_start": start,
                "char_end": end,
            })
        start += config.CHUNK_SIZE - config.CHUNK_OVERLAP
    return chunks


def get_embeddings(client: OpenAI, texts: list[str]) -> list[list[float]]:
    batch_size = 16
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = client.embeddings.create(
            model=config.AZURE_OPENAI_EMBEDDING_MODEL,
            input=batch,
        )
        all_embeddings.extend([item.embedding for item in response.data])
    return all_embeddings


def build_vector_store():
    ssl_ctx = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    http_client = httpx.Client(verify=ssl_ctx)
    client = OpenAI(
        base_url=f"{config.AZURE_OPENAI_ENDPOINT}/v1",
        api_key=config.AZURE_OPENAI_API_KEY,
        http_client=http_client,
    )

    all_chunks = []
    patterns = ["*.txt", "*.pdf", "*.md"]
    for pattern in patterns:
        for file_path in glob.glob(os.path.join(config.DOCUMENTS_DIR, pattern)):
            print(f"Processing: {file_path}")
            text = extract_text_from_file(file_path)
            chunks = split_into_chunks(text, file_path)
            all_chunks.extend(chunks)
            print(f"  → {len(chunks)} chunks")

    if not all_chunks:
        print("No documents found. Place files in the documents/ folder.")
        return

    print(f"\nTotal chunks: {len(all_chunks)}")
    print("Generating embeddings...")

    texts = [c["text"] for c in all_chunks]
    embeddings = get_embeddings(client, texts)
    embeddings_np = np.array(embeddings, dtype="float32")

    dimension = embeddings_np.shape[1]
    index = faiss.IndexFlatIP(dimension)
    faiss.normalize_L2(embeddings_np)
    index.add(embeddings_np)

    os.makedirs(config.VECTOR_STORE_DIR, exist_ok=True)
    faiss.write_index(index, os.path.join(config.VECTOR_STORE_DIR, "index.faiss"))

    metadata = []
    for chunk in all_chunks:
        metadata.append({
            "text": chunk["text"],
            "source": chunk["source"],
            "char_start": chunk["char_start"],
            "char_end": chunk["char_end"],
        })
    with open(os.path.join(config.VECTOR_STORE_DIR, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Vector store saved to {config.VECTOR_STORE_DIR}/")
    print(f"  index.faiss  — {index.ntotal} vectors, dimension {dimension}")
    print(f"  metadata.json — {len(metadata)} entries")


if __name__ == "__main__":
    build_vector_store()
