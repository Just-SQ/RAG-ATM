import fire
from CLI import Cli


def main():
    # files_path: list[str] = collect_files()
    # py_strat: PyChunking = PyChunking()
    # md_strat: MdChunking = MdChunking()
    # chunks: dict[tuple[int, int, str], str] = {}
    # for path in files_path:
    #     if path.endswith(".py"):
    #         strat = py_strat
    #     else:
    #         strat = md_strat
    #     strat.chunking(path)
    # chunks = py_strat.chunks | md_strat.chunks
    # idx = InvertedIndex(chunks)
    # idx.build()
    # idx.save()
    # # idx.load()
    # bm25_calculator = Bm25(idx.index)
    # scores = bm25_calculator.get_bm25_scores("what the fuck is happening??")
    # top_k = bm25_calculator.get_top_k(5, scores)
    # print(top_k)
    cli = Cli()
    fire.Fire(cli)



if __name__ == "__main__":
    main()
