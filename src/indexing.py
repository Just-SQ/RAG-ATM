from collections import Counter
import math
import os
import json
from typing import Any
from tqdm import tqdm
from .models import MinimalSource
from .tokenizing import Tokenizer


# Index: each chunk, the words it contain and how many time
# Inverted Index: each word, which chunk contain it and how many time
# it's better cause if we have the word we don't have to go through each chunk
class InvertedIndex:
    def __init__(self) -> None:
        self.tokenizer: Tokenizer = Tokenizer()
        self.index: dict[str, Any] = {}

    def build(self, chunks: list[MinimalSource]) -> None:
        # list of list[start, end, file_path] (position is chunk id)
        self.index["chunks"] = []
        # list of chunk's number of token (position is chunk id) list[int]
        self.index["lengths"] = []
        # average document length (sum of lengths for each chunk / total chunk)
        self.index["avgdl"] = 0
        # {term: [[chunk id, tf], [chunk id, tf]...]}
        self.index["terms"] = {}
        # {term: idf}
        self.index["idf"] = {}
        id: int = 0
        chunks_tokens_len: int = 0
        for minimal_source in tqdm(chunks, "Indexing"):
            chunk: str = minimal_source.chunk
            chunkID: list[str | int] = [
                minimal_source.file_path,
                minimal_source.first_character_index,
                minimal_source.last_character_index,
            ]
            terms: list[str] = self.tokenizer.tokenize(chunk)
            self.index["chunks"].append(chunkID)
            self.index["lengths"].append(len(terms))
            chunks_tokens_len += len(terms)
            tf_counter: Counter[str] = Counter(terms)
            for term, tf in tf_counter.items():
                element: list[int] = [id, tf]
                if term not in self.index["terms"]:
                    self.index["terms"][term] = []
                self.index["terms"][term].append(element)
            id += 1

        self.index["avgdl"] = chunks_tokens_len / len(chunks)

        for term, term_chunks in tqdm(
            self.index["terms"].items(), "Saving Idf for each Term"
        ):
            df: int = len(term_chunks)
            self.index["idf"][term] = math.log(
                (len(chunks) - df + 0.5) / (df + 0.5) + 1
            )

    def save(self) -> None:
        os.makedirs("data/processed", exist_ok=True)
        with open("data/processed/index.json", "w") as f:
            json.dump(self.index, f, indent=2)

    def load(self) -> None:
        try:
            with open("data/processed/index.json", "r") as f:
                self.index = json.load(f)
        except FileNotFoundError:
            raise ValueError(
                "There is no indexing yet\n"
                "Usage: uv run python -m src index --max_chunk_size <int>"
            )
