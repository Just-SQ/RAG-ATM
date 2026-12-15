
from typing import Any
from .models import MinimalSource
from .tokenizing import Tokenizer


class Bm25:
    """Rank chunks against a query with BM25.

    Attributes:
        index: The loaded inverted index (see InvertedIndex).
        tokenizer: Tokenizer applied to the query.
    """

    def __init__(self, index: dict[str, Any]) -> None:
        """Initialize the index.

        Args:
            index: The inverted index dictionary.
        """
        self.index: dict[str, Any] = index
        self.tokenizer: Tokenizer = Tokenizer()

    def get_scores(self, term: str, k1: float, b: float) -> dict[int, float]:
        """Compute the BM25 score of one term for every chunk with it.

        Args:
            term: A term present in the index.
            k1: Saturation parameter.
            b: Length normalization strength.

        Returns:
            A mapping from chunk id to the score of this term.
        """
        all_tf: float = 0
        scores: dict[int, float] = {}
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
        """Score every chunk sharing at least one term with the query.

        Args:
            query: The question to search for.
            k1: Saturation parameter.
            b: Length normalization strength.

        Returns:
            A mapping from chunk id to score, sorted best first.
        """
        terms: list[str] = self.tokenizer.tokenize(query)
        all_scores: dict[int, float] = {}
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
        """Return the locations of the k best-scored chunks.

        Args:
            k: Number of results wanted.
            bm25_scores: Scores sorted best first, from get_bm25_scores.

        Returns:
            At most k sources, best first.

        Raises:
            ValueError: If k is not a positive integer.
        """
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
