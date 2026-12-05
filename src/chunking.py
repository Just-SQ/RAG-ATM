import ast
from abc import ABC, abstractmethod
from .models import MinimalSource


class Chunking(ABC):
    def __init__(self, max_chunk_size: int = 2000) -> None:
        self.chunks: list[MinimalSource] = []
        if not 0 < max_chunk_size <= 2000:
            raise ValueError(
                "max_chunk_size must be a positive integer and less than 2000"
            )
        self.max_chunk_size: int = max_chunk_size

    def load_content(self, path: str) -> str:
        with open(path, "r") as f:
            file_content: str = f.read()
        return file_content

    def add_chunk(self, buff: str, start: int, path: str) -> None:
        if buff.strip():
            self.chunks.append(
                MinimalSource(
                    file_path=path,
                    first_character_index=start,
                    last_character_index=start + len(buff),
                    chunk=buff + f" {path}",
                )
            )

    @abstractmethod
    def chunking(self, path: str) -> None:
        pass


class MdChunking(Chunking):
    def __init__(self, max_chunk_size: int = 2000) -> None:
        super().__init__(max_chunk_size)

    def chunking(self, path: str) -> None:
        buff: str = self.load_content(path)
        start: int = 0
        while start < len(buff):
            if start > self.max_chunk_size * 0.05:
                start -= int(self.max_chunk_size * 0.05)
            chunk: str = buff[start: start + self.max_chunk_size]
            self.add_chunk(chunk, start, path)
            start += len(chunk)


class PyChunking(Chunking):
    def __init__(self, max_chunk_size: int = 2000) -> None:
        super().__init__(max_chunk_size)

    def chunking(self, path: str) -> None:
        file_content: str = self.load_content(path)
        buff: str = ""
        start: int = 0

        tree = ast.parse(file_content)
        lines: list[str] = file_content.splitlines(True)
        prev_end: int | None = 0
        for node in tree.body:
            buff += "".join(lines[prev_end: node.end_lineno])
            prev_end = node.end_lineno
            if isinstance(
                node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
            ):
                if len(buff) <= self.max_chunk_size:
                    self.add_chunk(buff, start, path)
                    start += len(buff)
                    buff = ""

            while len(buff) > self.max_chunk_size:
                rest: str = buff[self.max_chunk_size:]
                buff = buff[: self.max_chunk_size]
                self.add_chunk(buff, start, path)
                start += len(buff)
                buff = rest

        buff += "".join(lines[prev_end:])  # trailing comments case
        self.add_chunk(buff, start, path)
