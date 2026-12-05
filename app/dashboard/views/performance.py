import streamlit as st

from app.components import data, ui
from src.config import resolve_path


def render() -> None:
    service = ui.require_service()
    ui.page_header("Model Performance", "Comparison of every trained model", service)
    evaluation = ui.require_evaluation(service)
    split = st.radio("Split", ["test", "validation"], horizontal=True)
    st.dataframe(data.metrics_table(evaluation, split), hide_index=True)
    st.info(evaluation["selection_reason"])
    st.caption(
        f"Approving everything would reach {evaluation['baseline_accuracy']:.4f} test accuracy with zero recall, "
        "which is why precision, recall and PR-AUC lead the comparison."
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**ROC curve (test)**")
        st.line_chart(data.curve_frame(evaluation, "fpr", "tpr"), x="fpr", y="tpr", color="model")
    with right:
        st.markdown("**Precision-recall curve (test)**")
        st.line_chart(data.curve_frame(evaluation, "recall", "precision"), x="recall", y="precision", color="model")

    st.subheader("Confusion matrix")
    key = st.selectbox(
        "Model", list(evaluation["models"]),
        index=list(evaluation["models"]).index(evaluation["selected_model"]),
        format_func=lambda item: evaluation["models"][item]["title"],
    )
    st.dataframe(data.confusion_frame(evaluation["models"][key][split]))

    st.subheader("Downloads")
    directory = resolve_path(service.config["paths"]["report_directory"])
    for name, mime in (
        ("model_evaluation_report.md", "text/markdown"),
        ("model_comparison.csv", "text/csv"),
        ("evaluation.json", "application/json"),
    ):
        path = directory / name
        if path.is_file():
            st.download_button(f"Download {name}", path.read_bytes(), name, mime)
