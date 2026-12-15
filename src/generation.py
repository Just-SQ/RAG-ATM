
from .models import MinimalSource
from transformers import pipeline


class TextGenerator:
    """Generate answers grounded in retrieved sources.

    Attributes:
        generator: Hugging Face text-generation pipeline for
            Qwen/Qwen3-0.6B.
    """

    def __init__(self) -> None:
        """Load the Qwen/Qwen3-0.6B model."""
        self.generator = pipeline(
            "text-generation", model="Qwen/Qwen3-0.6B"
        )

    def load_content(self, start: int, end: int, path: str) -> str:
        """Read the text of a source.

        Args:
            start: Index of the first character.
            end: Index right after the last character.
            path: Path of the file.

        Returns:
            The characters of the file between start and end.
        """
        with open(path) as f:
            content: str = f.read()

        return content[start:end]

    def get_usr_msg(self, top_k: list[MinimalSource], query: str) -> str:
        """Build the prompt: instructions, numbered sources, question.

        Args:
            top_k: Retrieved sources, best first.
            query: The question to answer.

        Returns:
            The full prompt given to the model.
        """
        user_msg: str = (
            "You are an assistant that answers questions about the vLLM "
            "codebase and documentation.\n"
            "Rules:\n"
            "1. Use only the information in the provided context. "
            "Do not use outside knowledge.\n"
            "2. Write a self-contained answer: restate the subject of the "
            "question in your first sentence, so the answer is clear "
            "without reading the question.\n"
            "3. Cite your sources: name the file path of every context "
            "text you use, for example (source: docs/serving/env_vars.md).\n"
            "4. Answer only what is asked, in 2 to 5 sentences. Keep "
            "function, class, file and parameter names exactly as written "
            "in the context.\n"
            "5. If the context does not contain the answer, reply exactly: "
            "\"I don't know based on the provided context.\"\n"
            "Context:\n"
        )
        max_topk_context: int = 10

        for i, minisrc in enumerate(top_k, 1):
            start: int = minisrc.first_character_index
            end: int = minisrc.last_character_index
            path: str = minisrc.file_path
            content: str = self.load_content(start, end, path)
            user_msg += f"Text [{i}] in path {path}:\n{content}\n\n"
            if i >= max_topk_context:
                break
        user_msg += f"Question: {query}\n<think> </think>"
        return user_msg

    def generate(self, top_k: list[MinimalSource], query: str) -> str:
        """Generate an answer to a question from its sources.

        Args:
            top_k: Retrieved sources, best first.
            query: The question to answer.

        Returns:
            The generated answer, or a fixed message if there are no
            sources.
        """
        if not top_k:
            return "There is no sources"

        usr_msg: str = self.get_usr_msg(top_k, query)

        out: list[dict[str, str]] = self.generator(
            usr_msg,
            do_sample=False,
            return_full_text=False
        )

        answer: str = out[0]["generated_text"]
        return answer
