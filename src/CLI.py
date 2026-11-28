from tokenizer import InvertedIndex
from bm25 import Bm25
import json

chunk_id=tuple[int, int , str]

class Cli:
    def __init__(self):
        pass

    def index(self, max_chunk_size: int):
        idx = InvertedIndex(max_chunk_size)
        idx.build()
        idx.save()
        self.indexing = idx.index
        print("Index [OK]")

    def search(self, query: str, k: int):
        with open("data/processed/index.json", "r") as f:
            indexes = json.load(f)
        bm25_calculator = Bm25(indexes)
        scores = bm25_calculator.get_bm25_scores(query)
        top_k = bm25_calculator.get_top_k(k, scores)
        for answer in top_k:
            print(answer)
