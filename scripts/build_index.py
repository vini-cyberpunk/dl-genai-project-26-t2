import numpy as np
import pickle
import yaml

from src.ingestion.loader import (
    load_config,
    load_hf_dataset,
    preprocess_dataset,
    create_kb,
    chunk_kb,
)
from src.retrieval.embedder import Embedder


def main():
    config = load_config()

    print("Loading dataset...")
    dataset = load_hf_dataset(config)
    train = dataset["train"].map(preprocess_dataset)
    test = dataset["test"].map(preprocess_dataset)

    print("Creating knowledge base...")
    kb, _ = create_kb(train, config["wikipedia"])

    with open(config["data"]["knowledge_base_path"], "wb") as f:
        pickle.dump(kb, f)
    print("Knowledge base saved.")

    print("Chunking knowledge base...")
    kb_chunks = chunk_kb(kb, config["retrieval"]["sentences_per_chunk"])

    with open(config["data"]["kb_chunks_path"], "wb") as f:
        pickle.dump(kb_chunks, f)
    print(f"Chunks saved: {len(kb_chunks)}")

    print("Generating embeddings...")
    embedder = Embedder(config["retrieval"]["embedding_model"])
    embeddings = embedder.encode(kb_chunks)

    np.save(config["data"]["embeddings_path"], embeddings)
    print(f"Embeddings saved: {embeddings.shape}")


if __name__ == "__main__":
    main()
