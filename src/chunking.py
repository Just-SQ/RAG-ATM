


class MdChunking:
    def __init__(self, max_chunk_size: int = 2000) -> None:
        # self.path: str = path
        self.file_content: str = ""
        self.chunks: dict[tuple[int, int, str], str] = {}
        self.max_chunk_size: int = max_chunk_size

    # def loading_file(self, path: str):

    def chunking(self, path: str) -> None:
        with open(path, "r") as f:
            self.file_content = f.read()
        # merge_lines: str = ""
        # start: int = 0
        # for line in self.file_content.splitlines():
        #     end: int = self.file_content.index(line) + len(line)
        #     if line.strip().startswith("#"):
        #         start = self.file_content.index(line)
        #         merge_lines = line
        #     elif len(merge_lines + line) <= self.max_chunk_size:
        #         merge_lines += line
        #     else:
        #         self.chunks[(start, end, path)] = merge_lines
        chunks = []
        chunk = self.file_content
        start = 0
        while chunk[start:]:
            i = start + 2000
            chunks.append(chunk[start: start + 2000])
            start += i