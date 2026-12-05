from typing import Any
import json
from tqdm import tqdm
import os
from pathlib import Path
from .chunking import PyChunking, MdChunking
from .indexing import InvertedIndex
from .bm25 import Bm25
from .models import (
    MinimalSource,
    RagDataset,
    MinimalSearchResults,
    StudentSearchResults,
    MinimalAnswer,
    StudentSearchResultsAndAnswer,
)
from .text_gen import TextGenerator
from .evaluation import Evaluation


class Cli:
    def __init__(self) -> None:
        self.idx = InvertedIndex()

    def collect_files(self, root: str = "data/raw") -> list[str]:
        """Return the sorted paths of all indexable files under root."""
        files: list[str] = []
        EXTENSIONS: set[str] = {".py", ".md", ".txt"}
        for path in Path(root).rglob("*"):
            hidden: bool = any(part.startswith(".") for part in path.parts)
            if path.is_file() and path.suffix in EXTENSIONS and not hidden:
                files.append(path.as_posix())
        return sorted(files)

    def index(self, max_chunk_size: int = 2000) -> None:
        files_path: list[str] = self.collect_files()
        py_strat: PyChunking = PyChunking(max_chunk_size)
        md_strat: MdChunking = MdChunking(max_chunk_size)

        for path in tqdm(files_path, "Chunking"):
            if path.endswith(".py"):
                strat: PyChunking | MdChunking = py_strat
            else:
                strat = md_strat
            strat.chunking(path)

        all_chunks: list[MinimalSource] = py_strat.chunks + md_strat.chunks
        self.idx.build(all_chunks)
        self.idx.save()
        print("Ingestion complete! Indices saved under data/processed/")

    def search_top_k(
        self, query: str, k: int, bm25_calculator: Bm25
    ) -> list[MinimalSource]:
        scores: dict[int, float] = bm25_calculator.get_bm25_scores(query)
        top_k: list[MinimalSource] = bm25_calculator.get_top_k(k, scores)
        return top_k

    def search(self, query: str, k: int = 10) -> None:
        self.idx.load()
        bm25_calculator = Bm25(self.idx.index)
        top_k: list[MinimalSource] = self.search_top_k(
            query, k, bm25_calculator
        )
        for answer in top_k:
            print(
                f"{answer.file_path} "
                f"[{answer.first_character_index}"
                f":{answer.last_character_index}]"
            )
        if not top_k:
            print("No results found")

    def save_result(
        self, result: dict[str, Any], dataset_path: str, save_directory: str
    ) -> str:
        os.makedirs(save_directory, exist_ok=True)
        file_name: str = dataset_path.split("/")[-1]
        save_path: str = save_directory + "/" + file_name
        with open(save_path, "w") as f:
            json.dump(result, f, indent=2)
        return save_path

    def search_dataset(
        self,
        dataset_path: str,
        k: int = 10,
        save_directory: str = "data/output/search_results"
    ) -> None:
        self.idx.load()
        bm25_calculator = Bm25(self.idx.index)

        with open(dataset_path, "r") as f:
            ragds = RagDataset.model_validate_json(f.read())

        mini_search_res: list[MinimalSearchResults] = []
        for qst in tqdm(ragds.rag_questions, "Top_k for each question"):
            top_k: list[MinimalSource] = self.search_top_k(
                qst.question, k, bm25_calculator
            )

            mini_search_res.append(
                MinimalSearchResults(
                    question_id=qst.question_id,
                    question=qst.question,
                    retrieved_sources=top_k,
                )
            )

        std_srch_res: StudentSearchResults = StudentSearchResults(
            search_results=mini_search_res, k=k
        )

        result: dict[str, Any] = std_srch_res.model_dump(exclude_defaults=True)
        save_path: str = self.save_result(result, dataset_path, save_directory)

        print(f"StudentSearchResults saved at {save_path}")

    def answer(self, query: str, k: int = 10) -> str:
        self.idx.load()
        bm25_calculator = Bm25(self.idx.index)
        top_k: list[MinimalSource] = self.search_top_k(
            query, k, bm25_calculator
        )
        generator = TextGenerator()
        answer: str = generator.generate(top_k, query)
        return answer

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> None:
        with open(student_search_results_path) as f:
            std_res = StudentSearchResults.model_validate_json(f.read())

        res: list[MinimalAnswer] = []
        generator = TextGenerator()
        for srch_res in tqdm(std_res.search_results, "generating answers"):
            qst: str = srch_res.question
            id: str = srch_res.question_id
            top_k: list[MinimalSource] = srch_res.retrieved_sources
            answer: str = generator.generate(top_k, qst)
            res.append(
                MinimalAnswer(
                    question_id=id,
                    question=qst,
                    retrieved_sources=top_k,
                    answer=answer
                )
            )

        std_srch_res_answr = StudentSearchResultsAndAnswer(
            search_results=res, k=std_res.k
        )

        result: dict[str, Any] = std_srch_res_answr.model_dump(
            exclude_defaults=True
        )
        save_path: str = self.save_result(
            result, student_search_results_path, save_directory
        )

        print(f"StudentSearchResultsAndAnswer saved at {save_path}")

    def evaluate(
        self, student_search_results_path: str, dataset_path: str
    ) -> None:
        eval = Evaluation()
        recall_dict: dict[str, float] = eval.get_recall(
            student_search_results_path, dataset_path
        )

        print("Evaluation Results")
        print("===================================")
        for key, value in recall_dict.items():
            print(f"{key}: {value: .3f} ({value * 100: .1f}%)")
