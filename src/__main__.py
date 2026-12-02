import fire
from typing import Callable
from .CLI import Cli


def main() -> None:
    cli = Cli()
    commands: dict[str, Callable] = {
        "index": cli.index,
        "search": cli.search,
        "search_dataset": cli.search_dataset,
        "answer": cli.answer,
        "answer_dataset": cli.answer_dataset,
        "evaluate": cli.evaluate
    }

    fire.Fire(commands)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(e)
    except KeyboardInterrupt:
        exit(1)
