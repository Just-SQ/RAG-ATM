from typing import Any
import json
from .indexing import InvertedIndex
from .bm25 import Bm25


class Cli:
    def __init__(self) -> None:
        indexes: dict[str, Any] | None = None
        try:
            with open("data/processed/index.json", "r") as f:
                indexes = json.load(f)
        except FileNotFoundError:
            pass
        self.indexes: dict[str, Any] | None = indexes


    def index(self, max_chunk_size: int) -> None:
        idx = InvertedIndex(max_chunk_size)
        idx.build()
        idx.save()
        print("Index [OK]")

    def search(self, query: str, k: int) -> None:
        if not self.indexes:
            print("There is no indexing yet")
            print("Usage: uv run python -m src index -max_chunk_size <int>")
            return
        bm25_calculator = Bm25(self.indexes)
        scores: dict[int, float] = bm25_calculator.get_bm25_scores(query)
        top_k: list[list[str | int]] = bm25_calculator.get_top_k(k, scores)
        for answer in top_k:
            print(f"{answer[0]} [{answer[1]}:{answer[2]}]")
