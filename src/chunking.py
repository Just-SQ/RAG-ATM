
from abc import ABC, abstractmethod
from .models import MinimalSource


class Chunking(ABC):
    """Base class shared by every chunking strategy.

    Attributes:
        chunks: Every chunk produced so far, across all chunked files.
        max_chunk_size: Maximum number of characters in one chunk.
    """

    def __init__(self, max_chunk_size: int = 2000) -> None:
        """Initialize the strategy with an empty chunk list.

        Args:
            max_chunk_size: Maximum chunk length in characters.

        Raises:
            ValueError: If max_chunk_size is not between 200 and 2000.
        """
        self.chunks: list[MinimalSource] = []
        if not 200 <= max_chunk_size <= 2000:
            raise ValueError(
                "max_chunk_size must be between 200 and 2000"
            )
        self.max_chunk_size: int = max_chunk_size

    def load_content(self, path: str) -> str:
        """Read a whole file.

        Args:
            path: Path of the file to read.

        Returns:
            The file content as a single string.
        """
        with open(path, "r") as f:
            file_content: str = f.read()
        return file_content

    def add_chunk(self, buff: str, start: int, path: str) -> None:
        """Store a piece of text as a chunk, skipping blank pieces.

        Args:
            buff: Text of the chunk.
            start: Character index in the file where buff begins.
            path: Path of the file the chunk comes from.
        """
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
        """Split one file into chunks and append them to self.chunks.

        Args:
            path: Path of the file to chunk.
        """
        pass


class MdChunking(Chunking):
    """Chunking strategy for Markdown and plain text files."""

    def __init__(self, max_chunk_size: int = 2000) -> None:
        """Initialize the strategy.

        Args:
            max_chunk_size: Maximum chunk length in characters.
        """
        super().__init__(max_chunk_size)

    def chunking(self, path: str) -> None:
        """Split a text file into overlapping fixed-size windows.

        Args:
            path: Path of the Markdown or text file to chunk.
        """
        file_content: str = self.load_content(path)
        start: int = 0
        content_length: int = len(file_content)
        overlap: int = int(self.max_chunk_size * 0.2)

        while start < content_length:
            if start > overlap:
                start -= overlap
            buff: str = file_content[start: start + self.max_chunk_size]
            self.add_chunk(buff, start, path)
            start += len(buff)


class PyChunking(Chunking):
    """Chunking strategy for Python source files."""

    def __init__(self, max_chunk_size: int = 2000) -> None:
        """Initialize the strategy.

        Args:
            max_chunk_size: Maximum chunk length in characters.
        """
        super().__init__(max_chunk_size)

    def chunk_line(
        self, line: str, start: int, path: str
    ) -> int:
        """Cut a line longer than max_chunk_size into several chunks.

        Args:
            line: The over-long line to cut.
            start: Character index in the file where the line begins.
            path: Path of the file the line comes from.

        Returns:
            The character index right after the line.
        """
        while len(line):
            cut: int = max(
                (
                    i for i, char in enumerate(line[:self.max_chunk_size])
                    if char.isspace()
                ),
                default=self.max_chunk_size - 1
            )
            buff: str = line[:cut + 1]
            self.add_chunk(buff, start, path)
            start += len(buff)
            line = line[cut + 1:]
        return start

    def chunking(self, path: str) -> None:
        """Split a Python file into chunks made of whole lines.

        Args:
            path: Path of the Python file to chunk.
        """
        file_content: str = self.load_content(path)
        buff: str = ""
        start: int = 0

        lines: list[str] = file_content.splitlines(True)
        for line in lines:
            if len(line + buff) > self.max_chunk_size:
                self.add_chunk(buff, start, path)
                start += len(buff)
                buff = ""

            if len(line) > self.max_chunk_size:
                start = self.chunk_line(line, start, path)
            else:
                buff += line

        self.add_chunk(buff, start, path)
