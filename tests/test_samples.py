from app.components.data import load_examples
from src.config import sample_directory


def test_samples_follow_the_model_data_source(trained, config):
    assert sample_directory(config, "synthetic").name != "local_only"
    assert sample_directory(config, "european").name == "local_only"
    assert load_examples(config, "synthetic")
    assert load_examples(config, "european") == {}
