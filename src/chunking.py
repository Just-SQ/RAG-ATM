from abc import ABC, abstractmethod
from .models import MinimalSource


class Chunking(ABC):
    def __init__(self, max_chunk_size: int = 2000) -> None:
        self.chunks: list[MinimalSource] = []
        if not 200 <= max_chunk_size <= 2000:
            raise ValueError(
                "max_chunk_size must be between 200 and 2000"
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
                    chunk=buff
                )
            )

    @abstractmethod
    def chunking(self, path: str) -> None:
        pass


class MdChunking(Chunking):
    def __init__(self, max_chunk_size: int = 2000) -> None:
        super().__init__(max_chunk_size)

    def chunking(self, path: str) -> None:
        file_content: str = self.load_content(path)
        start: int = 0
        content_length: int = len(file_content)
        overlap: int = int(self.max_chunk_size * 0.2)

        while start < content_length:
            if start > overlap:
                start -= overlap
            buff: str = file_content[start: start + self.max_chunk_size]
            self.add_chunk(buff, start, path)
            start += len(buff)  # - overlap why not


class PyChunking(Chunking):
    def __init__(self, max_chunk_size: int = 2000) -> None:
        super().__init__(max_chunk_size)

    def chunk_line(
        self, line: str,start: int, path: str
    ) -> int:
        while len(line):
            cut: int = max(
                (i for i, char in enumerate(line[:self.max_chunk_size]) if char.isspace())
            )
            buff: str = line[:cut + 1]
            self.add_chunk(buff, start, path)
            start += len(buff)
            line = line[cut + 1:]
        return start

    def chunking(self, path: str) -> None:
        file_content: str = self.load_content(path)
        buff: str = ""
        start: int = 0

        lines: list[str] = file_content.splitlines(True)
        for line in lines:
            if len(line) > self.max_chunk_size:
                if buff:
                    self.add_chunk(buff, start, path)
                    start += len(buff)
                    buff = ""
                start = self.chunk_line(line, start, path)
                continue
            elif len(buff + line) > self.max_chunk_size:
                self.add_chunk(buff, start, path)
                start += len(buff)
                buff = ""
            buff += line

        if buff:
            self.add_chunk(buff, start, path)
