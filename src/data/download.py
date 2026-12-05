import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

DATASET_SLUG = "mlg-ulb/creditcardfraud"
DATASET_PAGE = f"https://www.kaggle.com/datasets/{DATASET_SLUG}"


def manual_instructions(destination: Path) -> str:
    return "\n".join(
        [
            "Automatic download was not possible. To use the real dataset:",
            f"  1. Sign in to Kaggle and open {DATASET_PAGE}",
            "  2. Download the archive and extract creditcard.csv",
            f"  3. Place the file at {destination}",
            "  4. Run: python -m scripts.train --source real",
            "For automatic download, install the Kaggle CLI (pip install kaggle), create an API",
            "token from your Kaggle account settings, save it as ~/.kaggle/kaggle.json",
            "(on Windows: %USERPROFILE%\\.kaggle\\kaggle.json) and rerun this command.",
        ]
    )


def _extract_dataset(archive: Path, destination: Path) -> bool:
    with zipfile.ZipFile(archive) as bundle:
        if "creditcard.csv" not in bundle.namelist():
            return False
        with bundle.open("creditcard.csv") as source, open(destination, "wb") as target:
            shutil.copyfileobj(source, target)
    return True


def download_with_kaggle_cli(destination: Path) -> bool:
    executable = shutil.which("kaggle")
    if executable is None:
        return False
    with tempfile.TemporaryDirectory() as workspace:
        completed = subprocess.run(
            [executable, "datasets", "download", "-d", DATASET_SLUG, "-p", workspace],
            capture_output=True,
            text=True,
            check=False,
        )
        archives = list(Path(workspace).glob("*.zip"))
        if completed.returncode != 0 or not archives:
            return False
        return _extract_dataset(archives[0], destination)


def download_dataset(destination: Path) -> bool:
    if destination.is_file():
        return True
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        return download_with_kaggle_cli(destination)
    except (OSError, zipfile.BadZipFile):
        return False
