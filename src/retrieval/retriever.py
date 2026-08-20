import faiss
import numpy as np
from src.retrieval.embedder import Embedder


class FAISSRetriever:
    def __init__(self, embedder: Embedder, embedding_dim: int = 384):
        self.embedder = embedder
        self.index = faiss.IndexFlatIP(embedding_dim)
        self.kb_chunks = []

    def build_index(self, kb_chunks: list, embeddings: np.ndarray):
        self.kb_chunks = kb_chunks
        self.index.add(embeddings)
        print(f"FAISS index built with {self.index.ntotal} vectors.")

    def load_index(self, kb_chunks: list, embeddings: np.ndarray):
        self.kb_chunks = kb_chunks
        self.index.add(embeddings)
        print(f"FAISS index loaded with {self.index.ntotal} vectors.")

    def retrieve(self, query: str, top_k: int = 5) -> tuple:
        query_embedding = self.embedder.encode_query(query)
        scores, indices = self.index.search(query_embedding, top_k)
        retrieved_chunks = [self.kb_chunks[i] for i in indices[0]]
        return retrieved_chunks, scores[0]
