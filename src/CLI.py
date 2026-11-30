from typing import Any
import json
from tqdm import tqdm
import os
from .chunking import PyChunking, MdChunking
from .indexing import InvertedIndex
from .bm25 import Bm25
from .models import MinimalSource, RagDataset, MinimalSearchResults, StudentSearchResults, MinimalAnswer, StudentSearchResultsAndAnswer
from .text_gen import TextGenerator

class Cli:
    def __init__(self) -> None:
        self.idx = InvertedIndex()

    def index(self, max_chunk_size: int) -> None:
        files_path: list[str] = self.idx.collect_files()
        py_strat: PyChunking = PyChunking(max_chunk_size)
        md_strat: MdChunking = MdChunking(max_chunk_size)

        for path in tqdm(files_path, "Chunking"):
            if path.endswith(".py"):
                strat = py_strat
            else:
                strat = md_strat
            strat.chunking(path)

        all_chunks: list[MinimalSource] = py_strat.chunks + md_strat.chunks
        self.idx.build(all_chunks)
        self.idx.save()
        print("Index [OK]")

    def search_top_k(self, query: str, k: int) -> list[MinimalSource]:
        self.idx.load()
        bm25_calculator = Bm25(self.idx.index)
        scores: dict[int, float] = bm25_calculator.get_bm25_scores(query)
        top_k: list[MinimalSource] = bm25_calculator.get_top_k(k, scores)
        return top_k

    def search(self, query: str, k: int) -> None:
        top_k = self.search_top_k(query, k)
        for answer in top_k:
            print(f"{answer.file_path} [{answer.first_character_index}:{answer.last_character_index}]")

    def search_dataset(self, dataset_path: str, k: int,save_directory: str) -> None:

        with open(dataset_path, "r") as f:
            ragds = RagDataset.model_validate_json(f.read())

        mini_search_res: list[MinimalSearchResults] = []
        for qst in tqdm(ragds.rag_questions, "Creating top_k for each question"):
            top_k: list[MinimalSource] = self.search_top_k(qst.question, k)
            if not top_k:
                return
            mini_search_res.append(MinimalSearchResults(
                question_id=qst.question_id,
                question=qst.question,
                retrieved_sources=top_k
            ))

        std_srch_res: StudentSearchResults = StudentSearchResults(
            search_results=mini_search_res,
            k=k
        )

        result: dict[str, Any] = std_srch_res.model_dump(exclude_none=True)

        os.makedirs(save_directory, exist_ok=True)
        file_name: str = dataset_path.split("/")[-1]
        save_path: str = save_directory + "/" + file_name
        with open(save_path, "w") as f:
            json.dump(result, f, indent=2)

        print(f"StudentSearchResults saved at {save_path}")

    def answer(self, query: str, k: int) -> str:
        top_k: list[MinimalSource] = self.search_top_k(query, k)
        generator = TextGenerator(top_k, query)
        answer = generator.generate()
        return answer
            
    def answer_dataset(self, student_search_results_path: str, save_directory: str):
        with open(student_search_results_path) as f:
            std_srch_res = StudentSearchResults.model_validate_json(f.read())

        res: list[MinimalAnswer] = []
        for srch_res in std_srch_res.search_results:
            qst: str = srch_res.question
            id: str = srch_res.question_id
            top_k: list[MinimalSource] = srch_res.retrieved_sources
            k: int = std_srch_res.k
            answer: str = self.answer(qst, k)
            res.append(MinimalAnswer(
                question_id=id,
                question=qst,
                retrieved_sources=top_k,
                answer=answer
            ))

        std_srch_res_answr = StudentSearchResultsAndAnswer(
            search_results=res,
            k=std_srch_res.k
        )

        result: dict[str, Any] = std_srch_res_answr.model_dump(exclude_none=True)

        os.makedirs(save_directory, exist_ok=True)
        file_name: str = student_search_results_path.split("/")[-1]
        save_path: str = save_directory + "/" + file_name
        with open(save_path, "w") as f:
            json.dump(result, f, indent=2)

        print(f"StudentSearchResultsAndAnswer saved at {save_path}")
