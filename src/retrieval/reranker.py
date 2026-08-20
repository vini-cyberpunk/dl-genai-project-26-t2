import numpy as np
from sentence_transformers import CrossEncoder


class Reranker:
    def __init__(self, model_name: str):
        self.model = CrossEncoder(model_name)
        print(f"Reranker model loaded: {model_name}")

    def rerank(self, query: str, chunks: list) -> tuple:
        pairs = [(query, chunk) for chunk in chunks]
        scores = self.model.predict(pairs)
        ranked_indices = np.argsort(scores)[::-1]
        ranked_chunks = [chunks[i] for i in ranked_indices]
        ranked_scores = scores[ranked_indices]
        return ranked_chunks, ranked_scores

    def get_best_context(self, query: str, chunks: list) -> str:
        ranked_chunks, _ = self.rerank(query, chunks)
        return ranked_chunks[0]
