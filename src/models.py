
from pydantic import BaseModel, Field
import uuid


class MinimalSource(BaseModel):
    """A character range inside one corpus file.

    Attributes:
        file_path: Path of the file, exactly as in the corpus.
        first_character_index: Index of the first character (included).
        last_character_index: Index right after the last character.
        chunk: Text of the range, only used while indexing; it is left
            out of the JSON outputs.
    """

    file_path: str
    first_character_index: int
    last_character_index: int
    chunk: str = ""


class UnansweredQuestion(BaseModel):
    """A question without its expected answer.

    Attributes:
        question_id: Unique identifier, a random UUID by default.
        question: The question text.
    """

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its reference sources and answer.

    Attributes:
        sources: Locations in the corpus that contain the answer.
        answer: The reference answer.
    """

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of questions, answered or not.

    Attributes:
        rag_questions: The questions of the dataset.
    """

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The sources retrieved for one question.

    Attributes:
        question_id: Identifier of the question.
        question: The question text.
        retrieved_sources: Retrieved locations, best match first.
    """

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """The sources retrieved for one question and the generated answer.

    Attributes:
        answer: The answer generated from the retrieved sources.
    """

    answer: str


class StudentSearchResults(BaseModel):
    """Output of search_dataset: search results for a whole dataset.

    Attributes:
        search_results: One entry per question of the dataset.
        k: Number of sources requested per question.
    """

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output of answer_dataset: search results with their answers.

    Attributes:
        search_results: One entry per question, with its answer.
        k: Number of sources requested per question.
    """

    search_results: list[MinimalAnswer]
    k: int
