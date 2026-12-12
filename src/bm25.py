from typing import Any
from .models import MinimalSource
from .tokenizing import Tokenizer


class Bm25:
    def __init__(self, index: dict[str, Any]) -> None:
        self.index: dict[str, Any] = index
        self.tokenizer: Tokenizer = Tokenizer()

    def get_scores(self, term: str, k1: float, b: float) -> dict[int, float]:
        all_tf: float = 0
        scores: dict[int, float] = {}  # {chunk id: bm25 for just one term}
        for id, tf in self.index["terms"][term]:
            all_tf = tf * (k1 + 1) / (
                tf + k1 * (
                    1 - b + b * self.index["lengths"][id] / self.index["avgdl"]
                )
            )
            scores[id] = all_tf * self.index["idf"][term]

        return scores

    def get_bm25_scores(
        self, query: str, k1: float = 1.2, b: float = 0.75
    ) -> dict[int, float]:
        terms: list[str] = self.tokenizer.tokenize(query)
        all_scores: dict[int, float] = {}  # {chunk id: bm25 for all the query}
        for term in terms:
            if term not in self.index["terms"]:
                continue
            scores: dict[int, float] = self.get_scores(term, k1, b)
            for id, score in scores.items():
                if id not in all_scores:
                    all_scores[id] = 0
                all_scores[id] += score

        all_scores = dict(
            sorted(all_scores.items(), key=lambda item: item[1], reverse=True)
        )
        return all_scores

    def get_top_k(
        self, k: int, bm25_scores: dict[int, float]
    ) -> list[MinimalSource]:
        if k <= 0:
            raise ValueError("k must be a positive integer")

        top_k: list[MinimalSource] = []
        for id in list(bm25_scores)[:k]:
            chunk_src = self.index["chunks"][id]
            top_k.append(
                MinimalSource(
                    file_path=chunk_src[0],
                    first_character_index=chunk_src[1],
                    last_character_index=chunk_src[2],
                )
            )

        return top_k
