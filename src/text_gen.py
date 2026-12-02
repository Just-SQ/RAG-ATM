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
        user_msg: str = f"Question: {query}\nContext:\n"
        for i, minisrc in enumerate(top_k, 1):
            start: int = minisrc.first_character_index
            end: int = minisrc.last_character_index
            path: str = minisrc.file_path
            content: str = self.load_content(start, end, path)
            user_msg += f"Text [{i}] in path {path}:\n{content}\n\n"
        return user_msg

    def generate(self, top_k: list[MinimalSource], query: str) -> str:
        sys_msg: str = ("You are an assistant that answers questions about"
                        "the vLLM codebase and documentation.\n"
                        "Use only the context provided by the user. "
                        "Do not use outside knowledge."
                        "\nIf the context does not contain the answer, "
                        "reply by this exact sentence and don't add anything to it: "
                        "\"I don't know based on the provided context.\"\n"
                        "Answer in 1 to 4 sentences. Keep function, class, file "
                        "and parameter names exactly as written in the context.")
        usr_msg: str = self.get_usr_msg(top_k, query)
        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": usr_msg}
        ]

        out = self.generator(messages, max_new_tokens=256, do_sample=False,
        tokenizer_encode_kwargs={"enable_thinking": False})

        answer = out[0]["generated_text"][-1]["content"]
        return answer
