
from typing import Any
import json
from tqdm import tqdm
import os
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
from .generation import TextGenerator
from .evaluation import Evaluation


class Cli:
    """The RAG commands: index, search, answer and evaluate.

    Attributes:
        idx: The inverted index, built by index or loaded from disk.
    """

    def __init__(self) -> None:
        """Create the CLI with an empty index."""
        self.idx = InvertedIndex()

    def collect_files(self, root: str = "data/raw") -> list[str]:
        """List the .py, .md and .txt files to index, skipping hidden ones.

        Args:
            root: Directory to search recursively.

        Returns:
            The paths of the files to index.
        """

        paths: list[str] = []

        for dir, subdirs, files in os.walk(root):
            subdirs[:] = [d for d in subdirs if not d.startswith(".")]
            files = [f for f in files if not f.startswith(".")]

            for file in files:
                if file.endswith((".py", ".txt", ".md")):
                    paths.append(os.path.join(dir, file))
        return paths

    def index(self, max_chunk_size: int = 2000) -> None:
        """Chunk every file of data/raw and save the index.

        Python files use PyChunking, the other files use MdChunking.

        Args:
            max_chunk_size: Maximum chunk length in characters.
        """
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
        """Retrieve the k most relevant sources for a query.

        Args:
            query: The question to search for.
            k: Number of sources wanted.
            bm25_calculator: Ranker built on the loaded index.

        Returns:
            At most k sources, best first.
        """
        scores: dict[int, float] = bm25_calculator.get_bm25_scores(query)
        top_k: list[MinimalSource] = bm25_calculator.get_top_k(k, scores)
        return top_k

    def search(self, query: str, k: int = 10) -> None:
        """Print the k most relevant sources for a single query.

        Args:
            query: The question to search for.
            k: Number of sources to print.
        """
        if not type(k) is int:
            raise ValueError("k must be an integer")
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
        """Write a result as JSON, named after its input file.

        Args:
            result: The data to write.
            dataset_path: Input file whose name is reused.
            save_directory: Directory to write into, created if needed.

        Returns:
            The path of the written file.
        """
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
        """Search every question of a dataset and save the results.

        Args:
            dataset_path: JSON file following the RagDataset model.
            k: Number of sources per question.
            save_directory: Directory of the StudentSearchResults file.
        """
        if not type(k) is int:
            raise ValueError("k must be an integer")
        self.idx.load()
        bm25_calculator = Bm25(self.idx.index)

        with open(dataset_path, "r") as f:
            ragds: RagDataset = RagDataset.model_validate_json(f.read())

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
        """Answer a single query from its retrieved sources.

        Args:
            query: The question to answer.
            k: Number of sources retrieved as context.

        Returns:
            The generated answer, printed by Fire.
        """
        if not type(k) is int:
            raise ValueError("k must be an integer")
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
        """Generate an answer for every question of a search results file.

        Args:
            student_search_results_path: JSON file following the
                StudentSearchResults model.
            save_directory: Directory of the
                StudentSearchResultsAndAnswer file.
        """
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
        """Print recall@1, 3, 5 and 10 of search results.

        Args:
            student_search_results_path: JSON file following the
                StudentSearchResults model.
            dataset_path: Ground-truth AnsweredQuestions dataset.
        """
        eval = Evaluation()
        recall_dict: dict[str, float] = eval.get_recall(
            student_search_results_path, dataset_path
        )

        print("Evaluation Results")
        print("===================================")
        for key, value in recall_dict.items():
            print(f"{key}: {value: .3f} ({value * 100: .1f}%)")
