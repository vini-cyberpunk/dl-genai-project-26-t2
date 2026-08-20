from typing import TypedDict, List
from langgraph.graph import StateGraph, END
from src.retrieval.retriever import FAISSRetriever
from src.retrieval.reranker import Reranker
from src.chains.rag_chain import RAGChain


class MCQState(TypedDict):
    example: dict
    retrieved_chunks: List[str]
    context: str
    prediction: str
    confidence: float
    retry_count: int


class MCQAgent:
    def __init__(self, retriever: FAISSRetriever, reranker: Reranker, rag_chain: RAGChain, config: dict):
        self.retriever = retriever
        self.reranker = reranker
        self.rag_chain = rag_chain
        self.config = config
        self.graph = self._build_graph()

    def _retrieve_node(self, state: MCQState) -> MCQState:
        top_k = self.config["retrieval"]["top_k"]
        query = state["example"]["prompt"]
        chunks, _ = self.retriever.retrieve(query, top_k=top_k)
        state["retrieved_chunks"] = chunks
        return state

    def _rerank_node(self, state: MCQState) -> MCQState:
        query = state["example"]["prompt"]
        context = self.reranker.get_best_context(query, state["retrieved_chunks"])
        state["context"] = context
        return state

    def _generate_node(self, state: MCQState) -> MCQState:
        prediction = self.rag_chain.predict(state["example"])
        state["prediction"] = prediction
        # confidence = how many unique letters returned (proxy)
        state["confidence"] = len(set(prediction.split())) / 3.0
        return state

    def _confidence_check(self, state: MCQState) -> str:
        if state["confidence"] < 1.0 and state["retry_count"] < 2:
            state["retry_count"] += 1
            return "retry"
        return "finalize"

    def _finalize_node(self, state: MCQState) -> MCQState:
        print(f"Final prediction: {state['prediction']} | Confidence: {state['confidence']:.2f}")
        return state

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(MCQState)

        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("rerank", self._rerank_node)
        graph.add_node("generate", self._generate_node)
        graph.add_node("finalize", self._finalize_node)

        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "rerank")
        graph.add_edge("rerank", "generate")
        graph.add_conditional_edges(
            "generate",
            self._confidence_check,
            {
                "retry": "retrieve",
                "finalize": "finalize"
            }
        )
        graph.add_edge("finalize", END)

        return graph.compile()

    def run(self, example: dict) -> str:
        initial_state = MCQState(
            example=example,
            retrieved_chunks=[],
            context="",
            prediction="",
            confidence=0.0,
            retry_count=0
        )
        final_state = self.graph.invoke(initial_state)
        return final_state["prediction"]
