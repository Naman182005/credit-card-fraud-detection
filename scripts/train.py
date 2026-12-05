import argparse

from src.config import load_config, model_directory, resolve_path
from src.data.eda import run_eda
from src.data.loader import load_dataset
from src.models.train import train_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Train, evaluate and save the fraud detection models.")
    parser.add_argument("--source", choices=["auto", "real", "synthetic"], default="auto")
    parser.add_argument("--models", nargs="*", help="Subset of supervised model keys to train.")
    parser.add_argument("--skip-eda", action="store_true")
    arguments = parser.parse_args()

    config = load_config()
    dataset = load_dataset(config, arguments.source)
    print(f"Data: {dataset.description}")
    reports = resolve_path(config["paths"]["report_directory"])
    if not arguments.skip_eda:
        run_eda(dataset, reports)
    evaluation = train_pipeline(
        dataset,
        config,
        model_directory(config),
        reports,
        resolve_path(config["paths"]["sample_directory"]),
        only=arguments.models,
    )
    for name, reason in evaluation["skipped_models"].items():
        print(f"Skipped {name}: {reason}")
    print(f"Done in {evaluation['training_seconds']:.0f}s. Reports are in {reports}")


if __name__ == "__main__":
    main()
