import argparse

from src.config import load_config, resolve_path
from src.data.eda import run_eda
from src.data.loader import load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Run exploratory data analysis.")
    parser.add_argument("--source", choices=["auto", "real", "synthetic"], default="auto")
    arguments = parser.parse_args()
    config = load_config()
    dataset = load_dataset(config, arguments.source)
    directory = resolve_path(config["paths"]["report_directory"])
    summary = run_eda(dataset, directory)
    print(dataset.description)
    print(
        f"rows={summary['rows']} fraud={summary['fraud']} duplicates={summary['duplicate_rows']} "
        f"missing={summary['total_missing']}"
    )
    print(f"Report written to {directory / 'eda_report.md'}")


if __name__ == "__main__":
    main()
