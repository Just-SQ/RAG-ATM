import re
from collections import Counter
import math
import os
import json
from typing import Any
from tqdm import tqdm
from chunking import MdChunking, PyChunking
from pathlib import Path

chunk_id=tuple[int, int , str]
EXTENSIONS: set[str] = {".py", ".md", ".txt"}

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
    def __init__(self, max_chunk_size: int):
        self.max_chunk_size: int = max_chunk_size
        self.chunks: dict[chunk_id, str] = self.chunk_data()
        self.tokenizer: Tokenizer = Tokenizer()
        self.index: dict[str, Any] = {}

    def collect_files(self, root: str = "data/raw") -> list[str]:
        """Return the sorted paths of all indexable files under root."""
        files: list[str] = []
        for path in Path(root).rglob("*"):
            hidden: bool = any(part.startswith(".") for part in path.parts)
            if path.is_file() and path.suffix in EXTENSIONS and not hidden:
                files.append(path.as_posix())
        return sorted(files)

    def chunk_data(self):
        files_path: list[str] = self.collect_files()
        py_strat: PyChunking = PyChunking(self.max_chunk_size)
        md_strat: MdChunking = MdChunking(self.max_chunk_size)
        chunks: dict[tuple[int, int, str], str] = {}
        for path in tqdm(files_path):
            if path.endswith(".py"):
                strat = py_strat
            else:
                strat = md_strat
            strat.chunking(path)
        chunks = py_strat.chunks | md_strat.chunks
        return chunks

    def build(self) -> None:
        self.index["chunks"] = []  # list of list[file_path, start, end] (position is chunk id)
        self.index["lengths"] = []  # list of chunk's number of token (position is chunk id) list[int]
        self.index["avgdl"] = 0  # average document length (sum of lengths for each chunk / total chunk)
        self.index["terms"] = {}  # {term: [[chunk id, tf], [chunk id, tf]...]}
        self.index["idf"] = {}  # {term: idf}
        id: int = 0
        chunks_tokens_len: int = 0
        for chunkID, chunk in tqdm(self.chunks.items()):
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
        
        for term, chunks in tqdm(self.index["terms"].items()):
            df: int = len(chunks)
            self.index["idf"][term] = math.log((len(self.chunks) - df + 0.5) / (df + 0.5))

    def save(self):
        os.makedirs("data/processed", exist_ok=True)
        with open("data/processed/index.json", "w") as f:
            json.dump(self.index, f)

    def load(self):
        with open("data/processed/index.json", "r") as f:
            self.index = json.load(f)