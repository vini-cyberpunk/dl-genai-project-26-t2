import numpy as np
from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)
        print(f"Embedding model loaded: {model_name}")

    def encode(self, texts: list, normalize: bool = True) -> np.ndarray:
        return self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=True,
        )

    def encode_query(self, query: str, normalize: bool = True) -> np.ndarray:
        return self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=normalize,
        )
