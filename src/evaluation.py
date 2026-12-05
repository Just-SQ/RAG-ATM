from pydantic import ValidationError
from typing import Any
from .models import StudentSearchResults, MinimalSearchResults
import json


class Evaluation:

    def load_answers(
        self, student_path: str, answer_path: str
    ) -> tuple[StudentSearchResults, dict[str, Any]]:
        try:
            with open(student_path) as f:
                student = StudentSearchResults.model_validate_json(f.read())
        except ValidationError:
            raise ValueError("Student Data is valid: False")
        with open(answer_path) as f:
            # answers = StudentSearchResults.model_validate_json(f.read())
            answers: dict[str, Any] = json.load(f)

        return (student, answers)

    def get_recall(
        self, student_path: str, answer_path: str
    ) -> dict[str, float]:
        std_answrs, real_answers = self.load_answers(
            student_path, answer_path
        )

        std_srch_res: list[MinimalSearchResults] = std_answrs.search_results
        real_srch_res = real_answers["rag_questions"]
        std_qst_nbr: int = len(std_srch_res)
        real_qst_nbr: int = len(real_srch_res)
        qst_nbr: str = (f"total number of questions: {real_qst_nbr}\n"
                        "total number of questions with student sources: "
                        f"{std_qst_nbr}")
        if std_qst_nbr != real_qst_nbr:
            raise ValueError(qst_nbr)

        print("Student Data is valid: True")
        print(qst_nbr)

        eval_res: dict[str, float] = {
            "recall@1": 0,
            "recall@3": 0,
            "recall@5": 0,
            "recall@10": 0
        }
        for std_answr, real_answr in zip(std_srch_res, real_srch_res):
            real = real_answr["sources"][0]
            for position, std in enumerate(std_answr.retrieved_sources):
                if std.file_path == real["file_path"]:
                    max_first: int = max(
                        std.first_character_index,
                        real["first_character_index"]
                    )
                    min_first: int = min(
                        std.first_character_index,
                        real["first_character_index"]
                    )
                    max_last: int = max(
                        std.last_character_index,
                        real["last_character_index"]
                    )
                    min_last: int = min(
                        std.last_character_index,
                        real["last_character_index"]
                    )
                    intersection: int = min_last - max_first
                    union: int = max_last - min_first
                    IoU: float = intersection / union
                    if IoU >= 0.05:
                        if position < 1:
                            eval_res["recall@1"] += 1
                        if position < 3:
                            eval_res["recall@3"] += 1
                        if position < 5:
                            eval_res["recall@5"] += 1
                        if position < 10:
                            eval_res["recall@10"] += 1
                        break  # if a question hits again

        results: dict[str, float] = {
            key: value / std_qst_nbr
            for key, value in eval_res.items()
        }

        return results
