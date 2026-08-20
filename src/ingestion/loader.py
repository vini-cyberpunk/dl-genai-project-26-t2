import pickle
import numpy as np
import pandas as pd
import wikipediaapi
import re
import yaml

from datasets import load_dataset
from src.utils.helpers import clean_text, clean_prompt, wiki_text_clean


def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_csv_data(config: dict) -> tuple:
    train = pd.read_csv(config["data"]["train_path"])
    test = pd.read_csv(config["data"]["test_path"])
    sample = pd.read_csv(config["data"]["sample_submission_path"])
    return train, test, sample


def load_hf_dataset(config: dict):
    dataset = load_dataset(
        "csv",
        data_files={
            "train": config["data"]["train_path"],
            "test": config["data"]["test_path"],
        },
    )
    return dataset


def preprocess_dataset(example: dict) -> dict:
    example["prompt"] = clean_text(clean_prompt(example["prompt"]))
    for option in ["A", "B", "C", "D", "E"]:
        example[option] = clean_text(example[option])
    return example


def load_knowledge_base(kb_path: str) -> list:
    with open(kb_path, "rb") as f:
        kb = pickle.load(f)
    print("Knowledge Base Loaded Successfully!")
    return kb


def load_kb_chunks(chunks_path: str) -> list:
    with open(chunks_path, "rb") as f:
        kb_chunks = pickle.load(f)
    print("Knowledge Base Chunks Loaded Successfully!")
    return kb_chunks


def load_embeddings(embeddings_path: str) -> np.ndarray:
    embeddings = np.load(embeddings_path)
    print("Embeddings Loaded Successfully!")
    return embeddings


def chunk_kb(kb: list, sentences_per_chunk: int = 3) -> list:
    chunks = []
    for article in kb:
        sentences = re.split(r"(?<=[.!?])\s+", article.strip())
        sentences = [s.strip() for s in sentences if s.strip()]
        for i in range(0, len(sentences), sentences_per_chunk):
            chunk = " ".join(sentences[i : i + sentences_per_chunk])
            chunks.append(chunk)
    return chunks


def create_kb(dataset, wiki_config: dict) -> tuple:
    wikipedia = wikipediaapi.Wikipedia(
        language=wiki_config["language"],
        user_agent=wiki_config["user_agent"],
    )

    print("Creating Knowledge Base...")
    found, missed = 0, 0
    missed_queries = []
    kb = {}
    searched_queries = set()

    for row in dataset:
        try:
            query = row["prompt"].strip()
            if query in searched_queries:
                continue
            searched_queries.add(query)

            results = wikipedia.search(query)
            if not results.pages:
                missed += 1
                missed_queries.append(query)
                continue

            found += 1
            top_pages = list(results.pages.values())[:3]
            for page in top_pages:
                if page.title not in kb:
                    kb[page.title] = wiki_text_clean(page.text)

        except Exception:
            missed += 1
            missed_queries.append(query)

    print(f"Knowledge Base Created! ({len(kb)} articles) Found: {found}, Missed: {missed}")
    return list(kb.values()), missed_queries
