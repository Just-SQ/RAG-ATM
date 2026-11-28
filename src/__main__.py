import fire
from .CLI import Cli


def main() -> None:
    cli = Cli()
    fire.Fire(cli)



if __name__ == "__main__":
    main()
