from typing import Any
from .models import MinimalSource
from transformers import pipeline

class TextGenerator:
    def __init__(self, top_k: list[MinimalSource], query: str) -> None:
        self.top_k: list[MinimalSource] = top_k
        self.query: str = query

    def load_content(self, start: int, end: int, path: str) -> str:
        with open(path) as f:
            content: str = f.read()
        
        return content[start:end]

    def get_usr_msg(self) -> str:
        user_msg: str = ""
        for i, minisrc in enumerate(self.top_k):
            start: int = minisrc.first_character_index
            end: int = minisrc.last_character_index
            path: str = minisrc.file_path
            content: str = self.load_content(start, end, path)
            user_msg += f"Text {i}: {content}\n"

        return user_msg

    def generate(self):
        generator = pipeline("text-generation", model="Qwen/Qwen3-0.6B")

        sys_msg: str = f"i'm gonna give you a question, answer only using the context below. If the answer isn't in it, say you don't know. Be concise.\nThe question: {self.query}\n"
        usr_msg: str = self.get_usr_msg()
        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": usr_msg}
        ]

        out = generator(messages, max_new_tokens=256, do_sample=False,
        tokenizer_encode_kwargs={"enable_thinking": False})

        answer = out[0]["generated_text"][-1]["content"]
        return answer


