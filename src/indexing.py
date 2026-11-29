from collections import Counter
import math
import os
import json
from typing import Any
from tqdm import tqdm
from pathlib import Path
from .chunking import MdChunking, PyChunking
from .models import MinimalSource
from .tokenizing import Tokenizer


# Index: each chunk, the words it contain and how many time
# Inverted Index: each word, which chunk contain it and how many time 
# (it's better cause when we have the word we don't have to go through each chunk)
class InvertedIndex:
    def __init__(self, max_chunk_size: int) -> None:
        self.max_chunk_size: int = max_chunk_size
        self.tokenizer: Tokenizer = Tokenizer()
        self.index: dict[str, Any] = {}

    def collect_files(self, root: str = "data/raw") -> list[str]:
        """Return the sorted paths of all indexable files under root."""
        files: list[str] = []
        EXTENSIONS: set[str] = {".py", ".md", ".txt"}
        for path in Path(root).rglob("*"):
            hidden: bool = any(part.startswith(".") for part in path.parts)
            if path.is_file() and path.suffix in EXTENSIONS and not hidden:
                files.append(path.as_posix())
        return sorted(files)

    def chunk_data(self) -> list[MinimalSource]:
        files_path: list[str] = self.collect_files()
        py_strat: PyChunking = PyChunking(self.max_chunk_size)
        md_strat: MdChunking = MdChunking(self.max_chunk_size)
        for path in tqdm(files_path, "Chunking"):
            if path.endswith(".py"):
                strat = py_strat
            else:
                strat = md_strat
            strat.chunking(path)

        all_chunks: list[MinimalSource] = py_strat.chunks + md_strat.chunks
        return all_chunks

    def build(self) -> None:
        chunks: list[MinimalSource] = self.chunk_data()
        self.index["chunks"] = []  # list of list[start, end, file_path] (position is chunk id)
        self.index["lengths"] = []  # list of chunk's number of token (position is chunk id) list[int]
        self.index["avgdl"] = 0  # average document length (sum of lengths for each chunk / total chunk)
        self.index["terms"] = {}  # {term: [[chunk id, tf], [chunk id, tf]...]}
        self.index["idf"] = {}  # {term: idf}
        id: int = 0
        chunks_tokens_len: int = 0
        for minimal_source in tqdm(chunks, "Indexing"):
            chunk: str | None = minimal_source.chunk
            if not chunk:  # just for basedpyright type checking, remove it later
                return
            chunkID: list[str | int] = [
                minimal_source.file_path,
                minimal_source.first_character_index,
                minimal_source.last_character_index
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
        
        for term, chunks in tqdm(self.index["terms"].items(), "Saving Idf for each Term"):
            df: int = len(chunks)
            self.index["idf"][term] = math.log(1 + (len(chunks) - df + 0.5) / (df + 0.5))

    def save(self) -> None:
        os.makedirs("data/processed", exist_ok=True)
        with open("data/processed/index.json", "w") as f:
            json.dump(self.index, f)

    def load(self) -> None:
        with open("data/processed/index.json", "r") as f:
            self.index = json.load(f)