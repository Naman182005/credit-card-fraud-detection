from database.repository import PredictionRepository
from src.config import database_path, load_config


def main() -> None:
    repository = PredictionRepository(database_path(load_config()))
    print(f"Database ready at {repository.path} with {repository.count()} stored predictions.")


if __name__ == "__main__":
    main()
