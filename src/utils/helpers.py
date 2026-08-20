import re
import numpy as np


def clean_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return " ".join(text.strip().split())


def clean_prompt(text: str) -> str:
    text = text.lower().strip()

    prefixes = [
        r"^choose the correct answer:",
        r"^determine the correct option:",
        r"^identify the correct statement:",
        r"^pick the best possible answer:",
        r"^select the most accurate option:",
    ]
    for prefix in prefixes:
        text = re.sub(prefix, "", text)

    suffixes = [
        r"among the listed options\.$",
        r"based on the given context\.$",
        r"carefully\.$",
        r"from the following choices\.$",
    ]
    for suffix in suffixes:
        text = re.sub(suffix, "", text)

    return " ".join(text.strip().split())


def wiki_text_clean(text: str) -> str:
    text = text.lower()
    text = text.replace("\xa0", " ")
    text = text.replace("\u200b", " ")
    text = re.sub(r"\[\d+\]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return " ".join(text.strip().split())


def get_top3_pred(y_pred: np.ndarray) -> np.ndarray:
    options = np.array(["A", "B", "C", "D", "E"])
    sorted_idx = np.argsort(-y_pred, axis=1, kind="stable")
    return options[sorted_idx][:, :3]


def mAP3(y_true, y_pred) -> float:
    score = 0
    for true, pred in zip(y_true, y_pred):
        if true == pred[0]:
            score += 1 / 1
        elif true == pred[1]:
            score += 1 / 2
        elif true == pred[2]:
            score += 1 / 3
    return score / len(y_true)


def extract_top3(text: str) -> str:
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
