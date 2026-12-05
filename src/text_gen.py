from .models import MinimalSource
from transformers import pipeline


class TextGenerator:
    def __init__(self) -> None:
        self.generator = pipeline("text-generation", model="Qwen/Qwen3-0.6B")

    def load_content(self, start: int, end: int, path: str) -> str:
        with open(path) as f:
            content: str = f.read()

        return content[start:end]

    def get_usr_msg(self, top_k: list[MinimalSource], query: str) -> str:
        user_msg: str = "Context:\n"
        for i, minisrc in enumerate(top_k, 1):
            start: int = minisrc.first_character_index
            end: int = minisrc.last_character_index
            path: str = minisrc.file_path
            content: str = self.load_content(start, end, path)
            user_msg += f"Text [{i}] in path {path}:\n{content}\n\n"
        user_msg += f"Question: {query}\n"
        return user_msg

    def generate(self, top_k: list[MinimalSource], query: str) -> str:
        if not top_k:
            return "There is no sources"
        sys_msg: str = (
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
            "\"I don't know based on the provided context.\""
        )
        usr_msg: str = self.get_usr_msg(top_k, query)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": usr_msg},
        ]

        out = self.generator(
            messages,
            max_new_tokens=256,
            do_sample=False,
            tokenizer_encode_kwargs={"enable_thinking": False},
        )

        answer: str = out[0]["generated_text"][-1]["content"]
        return answer
