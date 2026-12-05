import pandas as pd
import streamlit as st

from app.components.data import read_json
from src.config import load_config
from src.models.persistence import ModelNotAvailableError
from src.prediction.service import FraudDetectionService, load_evaluation


@st.cache_resource
def get_service():
    return FraudDetectionService.from_config(load_config())


def require_service() -> FraudDetectionService:
    try:
        return get_service()
    except ModelNotAvailableError as error:
        st.error(str(error))
        st.code("python -m scripts.train")
        st.stop()


def require_evaluation(service: FraudDetectionService) -> dict:
    evaluation = load_evaluation(service.config)
    if evaluation is None:
        st.warning("No evaluation report found. Run the training script.")
        st.stop()
    return evaluation


def dataset_summary(service: FraudDetectionService) -> dict | None:
    return read_json(service.config, "report_directory", "eda_summary.json")


def page_header(title: str, caption: str, service: FraudDetectionService) -> None:
    st.title(title)
    st.caption(caption)
    if service.metadata["data_source"] == "synthetic":
        st.warning(
            "The loaded model was trained on SYNTHETIC demonstration data. "
            "Figures here do not describe real-world performance."
        )


def show_result(result: dict) -> None:
    columns = st.columns(3)
    columns[0].metric("Fraud probability (model score)", f"{result['fraud_probability']:.2%}")
    columns[1].metric("Prediction", result["prediction"])
    columns[2].metric("Risk category", result["risk_level"])
    message = f"Recommended action: {result['recommended_action']}"
    if result["predicted_class"]:
        st.error(message)
    elif result["risk_level"] == "Low Risk":
        st.success(message)
    else:
        st.warning(message)
    if result.get("explanation"):
        show_explanation(result["explanation"])
    st.caption(result["disclaimer"])


def show_explanation(explanation: dict) -> None:
    st.subheader("Why the model scored it this way")
    st.write(explanation["summary"])
    for factor in explanation["factors"]:
        st.markdown(f"- {factor}")
    contributions = pd.DataFrame(explanation["contributions"])
    if not contributions.empty:
        st.bar_chart(contributions, x="feature", y="contribution", horizontal=True)
    st.caption(
        f"Method: {explanation['method']}. Average score on background data: {explanation['base_value']:.2%}. "
        "Contributions describe the model's behaviour, not proven causes of fraud."
    )
