from typing import Any
import json
from .indexing import InvertedIndex
from .bm25 import Bm25
from .models import MinimalSource, RagDataset, MinimalSearchResults, StudentSearchResults, UnansweredQuestion, MinimalAnswer, StudentSearchResultsAndAnswer
from tqdm import tqdm
import os
from .text_gen import TextGenerator

class Cli:
    def __init__(self) -> None:
        indexes: dict[str, Any] | None = None
        try:
            with open("data/processed/index.json", "r") as f:
                indexes = json.load(f)
        except FileNotFoundError:
            pass
        self.indexes: dict[str, Any] | None = indexes
        self.is_search_cmd: bool = True  # so i can use search method in search_dataset without printing top_k


    def index(self, max_chunk_size: int) -> None:
        idx = InvertedIndex(max_chunk_size)
        idx.build()
        idx.save()
        print("Index [OK]")

    def search(self, query: str, k: int) -> list[MinimalSource] | None:
        if not self.indexes:
            print("There is no indexing yet")
            print("Usage: uv run python -m src index -max_chunk_size <int>")
            return
        bm25_calculator = Bm25(self.indexes)
        scores: dict[int, float] = bm25_calculator.get_bm25_scores(query)
        top_k: list[MinimalSource] = bm25_calculator.get_top_k(k, scores)
        if self.is_search_cmd:  # if i use search cmd i need to print this and not the object top_k
            for answer in top_k:
                print(f"{answer.file_path} [{answer.first_character_index}:{answer.last_character_index}]")
        else:  # if i use in search_dataset i need that top_k list
            return top_k

    def search_dataset(self, dataset_path: str, k: int,save_directory: str) -> None:
        try:
            with open(dataset_path, "r") as f:
                questions = json.load(f)
        except Exception as e:
            print(e)
            return

        self.is_search_cmd = False

        unanswrd_qst: list[UnansweredQuestion] = [
            UnansweredQuestion(**qst)
            for qst in questions["rag_questions"]
        ]
        ragds = RagDataset(rag_questions=unanswrd_qst)

        mini_search_res: list[MinimalSearchResults] = []
        for qst in tqdm(ragds.rag_questions, "Creating top_k for each question"):
            top_k: list[MinimalSource] | None = self.search(qst.question, k)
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
        self.is_search_cmd = True

    def answer(self, query: str, k: int) -> str | None:
        self.is_search_cmd = False
        top_k: list[MinimalSource] | None = self.search(query, k)
        if not top_k:  # just for basedpyright type checking, remove it later
            return
        generator = TextGenerator(top_k, query)
        answer = generator.generate()
        self.is_search_cmd = True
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
            answer: str | None = self.answer(qst, k)
            if not answer:  # just for basedpyright type checking, remove it later
                return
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
