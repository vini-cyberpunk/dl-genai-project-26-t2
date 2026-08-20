from typing import Any


def build_rag_sft_examples(
    dataset: list[dict[str, Any]],
    retriever,
    reranker,
    top_k: int = 5,
) -> list[dict[str, str]]:
    """
    Build RAG-aware supervised fine-tuning examples.

    Each example contains:
        - prompt: MCQ + retrieved context
        - answer: ground-truth option

    The retrieval and reranking pipeline is intentionally kept
    identical to the existing RAG inference pipeline.
    """

    examples = []

    for idx, example in enumerate(dataset):

        # Retrieve candidate knowledge chunks
        retrieved_chunks, _ = retriever.retrieve(
            example["prompt"],
            top_k=top_k,
        )

        # Select the highest-ranked chunk using the existing reranker
        context = reranker.get_best_context(
            example["prompt"],
            retrieved_chunks,
        )

        # Keep the prompt structure consistent with the existing RAGChain
        prompt = f"""You are an expert multiple-choice question answering system.

Use the retrieved context to answer the question.

Context:
{context}

Question:
{example["prompt"]}

Options:
A. {example["A"]}
B. {example["B"]}
C. {example["C"]}
D. {example["D"]}
E. {example["E"]}

Return the THREE most likely options in descending order of confidence.

Rules:
- Return ONLY three letters separated by spaces.
- Example outputs:
C A D
B D A
E C B

Answer:
"""

        examples.append(
            {
                "prompt": prompt,
                "answer": str(example["answer"]).strip().upper(),
            }
        )

        if (idx + 1) % 100 == 0:
            print(f"Processed {idx + 1}/{len(dataset)} examples")

    return examples
