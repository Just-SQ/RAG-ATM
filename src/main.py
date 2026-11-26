from pathlib import Path
from chunking import MdChunking, PyChunking
from tokenizer import InvertedIndex
from bm25 import Bm25

EXTENSIONS: set[str] = {".py", ".md", ".txt"}


def collect_files(root: str = "data/raw") -> list[str]:
    """Return the sorted paths of all indexable files under root."""
    files: list[str] = []
    for path in Path(root).rglob("*"):
        hidden: bool = any(part.startswith(".") for part in path.parts)
        if path.is_file() and path.suffix in EXTENSIONS and not hidden:
            files.append(path.as_posix())
    return sorted(files)

def main():
    files_path: list[str] = collect_files()
    py_strat: PyChunking = PyChunking()
    md_strat: MdChunking = MdChunking()
    chunks: dict[tuple[int, int, str], str] = {}
    for path in files_path:
        if path.endswith(".py"):
            strat = py_strat
        else:
            strat = md_strat
        strat.chunking(path)
    chunks = py_strat.chunks | md_strat.chunks
    idx = InvertedIndex(chunks)
    # idx.build()
    # idx.save()
    idx.load()
    bm25_calculator = Bm25(idx.index)
    scores = bm25_calculator.get_bm25_scores("what the fuck is happening??")
    top_k = bm25_calculator.get_top_k(5, scores)
    print(top_k)



if __name__ == "__main__":
    main()
