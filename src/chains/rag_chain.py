import os
import re
import torch
from groq import Groq                                        # NEW: pip install groq
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.retrieval.retriever import FAISSRetriever
from src.retrieval.reranker import Reranker

class RAGChain:
    def __init__(self, retriever: FAISSRetriever, reranker: Reranker, llm_name: str, config: dict):
        self.retriever = retriever
        self.reranker = reranker
        self.config = config
        self.use_api = config["llm"].get("use_api", False)  # NEW: flag to switch mode

        if self.use_api:
            # --- Groq API mode: no model download, just a client ---
            self.groq_client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
            self.groq_model = config["llm"]["groq_model"]
            print(f"LLM mode: Groq API ({self.groq_model})")
        else:
            # --- Local mode: original Qwen2.5 loading (unchanged) ---
            self.tokenizer = AutoTokenizer.from_pretrained(llm_name)
            self.llm = AutoModelForCausalLM.from_pretrained(
                llm_name,
                torch_dtype=torch.float16,
                device_map="auto"
            )
            self.llm.eval()
            print(f"LLM mode: Local ({llm_name})")

    def build_prompt(self, example: dict, context: str) -> str:
        return f"""You are an expert multiple-choice question answering system.

Use the retrieved context to answer the question.

Context:
{context}

Question:
{example['prompt']}

Options:
A. {example['A']}
B. {example['B']}
C. {example['C']}
D. {example['D']}
E. {example['E']}

Return the THREE most likely options in descending order of confidence.

Rules:
- Return ONLY three letters separated by spaces.
- Example outputs:
C A D
B D A
E C B

Answer:
"""

    def extract_top3(self, text: str) -> str:
        letters = re.findall(r"[ABCDE]", text.upper())
        top3 = []
        for letter in letters:
            if letter not in top3:
                top3.append(letter)
        for letter in ["A", "B", "C", "D", "E"]:
            if len(top3) == 3:
                break
            if letter not in top3:
                top3.append(letter)
        return " ".join(top3[:3])

    def get_best_context(self, query: str, top_k: int = 5) -> str:
        retrieved_chunks, _ = self.retriever.retrieve(query, top_k=top_k)
        return self.reranker.get_best_context(query, retrieved_chunks)

    def predict(self, example: dict) -> str:
        context = self.get_best_context(example["prompt"])
        prompt = self.build_prompt(example, context)

        if self.use_api:
            # --- Groq API generation ---
            response = self.groq_client.chat.completions.create(
                model=self.groq_model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=self.config["llm"]["max_new_tokens"],
                temperature=0,                               # deterministic, same as do_sample=False
            )
            generated = response.choices[0].message.content.strip()
        else:
            # --- Local generation (original code, unchanged) ---
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.llm.device)
            with torch.no_grad():
                outputs = self.llm.generate(
                    **inputs,
                    max_new_tokens=self.config["llm"]["max_new_tokens"],
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            generated = self.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            ).strip()

        return self.extract_top3(generated)

    def predict_batch(self, dataset) -> list:
        predictions = []
        for i, example in enumerate(dataset):
            pred = self.predict(example)
            predictions.append(pred)
            if (i + 1) % 10 == 0:
                print(f"Predicted {i+1}/{len(dataset)}")
        return predictions
