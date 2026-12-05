import sys

from src.config import load_config, resolve_path
from src.data.download import download_dataset, manual_instructions
from src.data.loader import SOURCE_LABELS, classify_source, read_transactions


def main() -> int:
    destination = resolve_path(load_config()["paths"]["raw_dataset"])
    if not download_dataset(destination):
        print(manual_instructions(destination))
        return 1
    frame = read_transactions(destination)
    print(f"Dataset ready at {destination}")
    print(f"{len(frame)} rows. {SOURCE_LABELS[classify_source(frame)]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
