import re
from collections import Counter
import math
import os
import json
from typing import Any

chunk_id=tuple[int, int , str]

class Tokenizer:
    def __init__(self):
        self.stopwords: set[str] = self.load_stopwords()

    def load_stopwords(self) -> set[str]:
        with open("src/stopwords.txt") as f:
            stopwords: set[str] = set(f.read().splitlines())
        return stopwords

    def tokenize(self, text: str) -> list[str]:
        words: list[str] = text.lower().split()
        tokens: list[str] = []
        # stemmer = PorterStemmer() maybe later
        for word in words:
            splited_word: list[str] = re.findall("[a-z0-9]+", word)
            for w in splited_word:
                if w not in self.stopwords:
                    tokens.append(w)
        return tokens

# Index: each chunk, the words it contain and how many time
# Inverted Index: each word, which chunk contain it and how many time (it's better cause when we have the word we don't have to go through each chunk)
class InvertedIndex:
    def __init__(self, chunks: dict[chunk_id, str]):
        self.chunks: dict[chunk_id, str] = chunks
        self.tokenizer: Tokenizer = Tokenizer()
        self.index: dict[str, Any] = {}

    def build(self) -> None:
        self.index["chunks"] = []  # list of list[file_path, start, end] (position is chunk id)
        self.index["lengths"] = []  # list of chunk's number of token (position is chunk id) list[int]
        self.index["avgdl"] = 0  # average document length (sum of lengths for each chunk / total chunk)
        self.index["terms"] = {}  # {term: [[chunk id, tf], [chunk id, tf]...]}
        self.index["idf"] = {}  # {term: idf}
        id: int = 0
        chunks_tokens_len: int = 0
        for chunkID, chunk in self.chunks.items():
            terms: list[str] = self.tokenizer.tokenize(chunk)
            self.index["chunks"].append(list(chunkID))
            self.index["lengths"].append(len(terms))
            chunks_tokens_len += len(terms)
            tf_counter: Counter[str] = Counter(terms)
            for term, tf in tf_counter.items():
                element: list[int] = [id, tf]
                if term not in self.index["terms"]:
                    self.index["terms"][term] = []
                self.index["terms"][term].append(element)
            id += 1

        self.index["avgdl"] = chunks_tokens_len / len(self.chunks)
        
        for term, chunks in self.index["terms"].items():
            df: int = len(chunks)
            self.index["idf"][term] = math.log((len(self.chunks) - df + 0.5) / (df + 0.5))

    def save(self):
        os.makedirs("data/processed", exist_ok=True)
        with open("data/processed/index.json", "w") as f:
            json.dump(self.index, f)

    def load(self):
        with open("data/processed/index.json", "r") as f:
            self.index = json.load(f)