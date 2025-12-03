# vector_store.py
import faiss
import numpy as np
import os
import pickle

class VectorStore:
    def __init__(self, dim, index_path="./storage/faiss_index", metadata_path="./storage/metadata.pkl"):
        self.dim = dim
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.index = None
        self.metadata = []
        self._ensure_folders()

    def _ensure_folders(self):
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        os.makedirs(os.path.dirname(self.metadata_path), exist_ok=True)

    def create_empty(self):
        """Create a new empty FAISS index (IndexFlatIP + normalized vectors)."""
        self.index = faiss.IndexFlatIP(self.dim)
        self.metadata = []

    def add(self, embeddings, metadatas):
        embeddings = embeddings.astype('float32')
        faiss.normalize_L2(embeddings)

        if self.index is None:
            self.create_empty()

        self.index.add(embeddings)
        self.metadata.extend(metadatas)

    def search(self, query_emb, top_k=3):
        """
        Return top_k nearest vectors with metadata.
        If index is empty / not created, return empty results gracefully.
        """
        # ensure numpy float32
        query_emb = query_emb.astype('float32')

        # If index doesn't exist or has zero vectors, return empty per-query lists
        try:
            idx_count = 0 if self.index is None else getattr(self.index, "ntotal", 0)
        except Exception:
            idx_count = 0

        if self.index is None or idx_count == 0:
            # return an empty result-list for each query in batch
            qn = query_emb.shape[0] if hasattr(query_emb, "shape") else 1
            return [[] for _ in range(qn)]

        faiss.normalize_L2(query_emb)
        distances, indices = self.index.search(query_emb, top_k)
        results = []

        for scores, idx_list in zip(distances, indices):
            batch = []
            for score, idx in zip(scores, idx_list):
                if idx < 0 or idx >= len(self.metadata):
                    continue
                batch.append({
                    "score": float(score),
                    "metadata": self.metadata[idx]
                })
            results.append(batch)

        return results

    def save(self):
        if self.index is not None:
            faiss.write_index(self.index, self.index_path)
        with open(self.metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)

    def load(self):
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            try:
                self.index = faiss.read_index(self.index_path)
                with open(self.metadata_path, "rb") as f:
                    self.metadata = pickle.load(f)
                return True
            except Exception:
                # If reading fails, fallback to empty index
                self.index = None
                self.metadata = []
                return False
        return False
