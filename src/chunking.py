import ast
from .models import MinimalSource


class MdChunking:
    def __init__(self, max_chunk_size: int = 2000) -> None:
        self.chunks: list[MinimalSource] = []
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be valid positive integer")
        self.max_chunk_size: int = max_chunk_size

    def chunking(self, path: str) -> None:
        with open(path, "r") as f:
            buff: str = f.read()
        start: int = 0
        chunks: list[MinimalSource] = self.chunks

        def flush():
            nonlocal buff, start, chunks
            if buff.strip():
                chunks.append(MinimalSource(
                    file_path=path,
                    first_character_index=start,
                    last_character_index=start + len(buff),
                    chunk=buff
                ))
            start += len(buff)
            buff = ""
        
        while len(buff):
            rest: str = buff[self.max_chunk_size:]
            buff = buff[:self.max_chunk_size]
            flush()
            buff = rest

class PyChunking:
    def __init__(self, max_chunk_size: int = 2000) -> None:
        self.chunks: list[MinimalSource] = []
        if max_chunk_size <= 0:
            raise ValueError("max_chunk_size must be valid positive integer")
        self.max_chunk_size: int = max_chunk_size

    def chunking(self, path: str) -> None:
        with open(path, "r") as f:
            file_content: str = f.read()
        buff: str = ""
        start: int = 0
        chunks: list[MinimalSource] = self.chunks

        def flush() -> None:
            nonlocal buff, start, chunks
            if buff.strip():
                chunks.append(MinimalSource(
                    file_path=path,
                    first_character_index=start,
                    last_character_index=start + len(buff),
                    chunk=buff
                ))
            start += len(buff)
            buff = ""

        tree = ast.parse(file_content)
        lines: list[str] = file_content.splitlines(True)
        prev_end: int | None = 0
        for node in tree.body:
            buff += "".join(lines[prev_end: node.end_lineno])
            prev_end = node.end_lineno
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if len(buff) <= self.max_chunk_size: # self.min_chunk_size < 
                    flush()

            while len(buff) > self.max_chunk_size:
                rest: str = buff[self.max_chunk_size:]
                buff = buff[:self.max_chunk_size]
                flush()
                buff = rest

        buff += "".join(lines[prev_end:]) # trailing comments case
        flush()
