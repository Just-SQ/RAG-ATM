
from pydantic import ValidationError
from typing import Any
from .models import StudentSearchResults, MinimalSearchResults
import json


class Evaluation:
    """Compute recall@k the same way as the moulinette.

    A question counts as found at rank r when a retrieved source at
    position r is in the same file as the reference source and their
    character ranges have an IoU of at least 0.05.
    """

    def load_answers(
        self, student_path: str, answer_path: str
    ) -> tuple[StudentSearchResults, dict[str, Any]]:
        """Load the search results and the reference dataset.

        Args:
            student_path: JSON file following StudentSearchResults.
            answer_path: Ground-truth AnsweredQuestions dataset.

        Returns:
            The validated search results and the raw reference data.

        Raises:
            ValueError: If the search results do not match the model.
        """
        try:
            with open(student_path) as f:
                student = StudentSearchResults.model_validate_json(f.read())
        except ValidationError:
            raise ValueError("Student Data is valid: False")
        with open(answer_path) as f:
            answers: dict[str, Any] = json.load(f)

        return (student, answers)

    def get_recall(
        self, student_path: str, answer_path: str
    ) -> dict[str, float]:
        """Compute recall@1, 3, 5 and 10.

        Args:
            student_path: JSON file following StudentSearchResults.
            answer_path: Ground-truth AnsweredQuestions dataset.

        Returns:
            A mapping such as {"recall@5": 0.86}, values from 0 to 1.

        Raises:
            ValueError: If both files do not have the same number of
                questions.
        """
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
            if std_answr.question_id != real_answr["question_id"]:
                raise ValueError("The question in the AnsweredQuestions "
                                 "are not the same as StudentAnswers")
            for real in real_answr["sources"]:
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
                        if union <= 0:
                            continue
                        IoU: float = intersection / union
                        if IoU >= 0.05:
                            found_one: float = 1 / len(real_answr["sources"])
                            if position < 1:
                                eval_res["recall@1"] += found_one
                            if position < 3:
                                eval_res["recall@3"] += found_one
                            if position < 5:
                                eval_res["recall@5"] += found_one
                            if position < 10:
                                eval_res["recall@10"] += found_one
                            break

        results: dict[str, float] = {
            key: value / std_qst_nbr
            for key, value in eval_res.items()
        }

        return results
