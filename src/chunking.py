


class PyChunking:
    def __init__(self, path: str) -> None:
        self.path: str = path
        self.file_content: str | None = None

    def loading_file(self):
        with open(self.path, "r") as f:
            self.file_content = f.read()