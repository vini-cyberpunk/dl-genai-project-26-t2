import pandas as pd
from src.ingestion.loader import (
    load_config,
    load_hf_dataset,
    load_kb_chunks,
    load_embeddings,
    preprocess_dataset,
)
from src.retrieval.embedder import Embedder
from src.retrieval.retriever import FAISSRetriever
from src.retrieval.reranker import Reranker
from src.chains.rag_chain import RAGChain
from src.graph.mcq_agent import MCQAgent


def main():
    # Load config
    config = load_config()

    # Load data
    dataset = load_hf_dataset(config)
    test = dataset["test"].map(preprocess_dataset)

    # Load KB artifacts
    kb_chunks = load_kb_chunks(config["data"]["kb_chunks_path"])
    embeddings = load_embeddings(config["data"]["embeddings_path"])

    # Setup retrieval
    embedder = Embedder(config["retrieval"]["embedding_model"])
    retriever = FAISSRetriever(embedder)
    retriever.load_index(kb_chunks, embeddings)

    reranker = Reranker(config["retrieval"]["reranker_model"])

    # Setup RAG chain
    rag_chain = RAGChain(retriever, reranker, config["llm"]["model_name"], config)

    # Setup LangGraph agent
    agent = MCQAgent(retriever, reranker, rag_chain, config)

    # Run predictions
    print("Running predictions...")
    predictions = []
    for example in test:
        pred = agent.run(example)
        predictions.append(pred)

    # Save submission
    sample = pd.read_csv(config["data"]["sample_submission_path"])
    sample["Prediction"] = predictions
    sample.to_csv("submission.csv", index=False)
    print("submission.csv saved!")


if __name__ == "__main__":
    main()
