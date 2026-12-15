"""
Vector store retriever — loads the FAISS index and returns
top-K relevant policy chunks for a query embedding.
"""

import json
import os
import numpy as np
import faiss
from openai import OpenAI
import config


class PolicyRetriever:
    def __init__(self, client: OpenAI):
        self.client = client
        index_path = os.path.join(config.VECTOR_STORE_DIR, "index.faiss")
        meta_path = os.path.join(config.VECTOR_STORE_DIR, "metadata.json")

        if not os.path.exists(index_path):
            raise FileNotFoundError(
                "Vector store not found. Run 'python ingest.py' first."
            )

        self.index = faiss.read_index(index_path)
        with open(meta_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

    def retrieve(self, query: str, top_k: int = config.TOP_K) -> list[dict]:
        response = self.client.embeddings.create(
            model=config.AZURE_OPENAI_EMBEDDING_MODEL,
            input=[query],
        )
        query_vec = np.array([response.data[0].embedding], dtype="float32")
        faiss.normalize_L2(query_vec)

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0:
                continue
            entry = self.metadata[idx].copy()
            entry["score"] = float(score)
            entry["rank"] = rank + 1
            results.append(entry)
        return results
