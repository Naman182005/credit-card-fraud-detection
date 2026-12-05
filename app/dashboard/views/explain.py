import json

import streamlit as st

from app.components import data, ui
from src.config import resolve_path


def render() -> None:
    service = ui.require_service()
    ui.page_header("Explainable AI", "What drives the model, overall and per transaction", service)
    evaluation = ui.require_evaluation(service)

    left, right = st.columns(2)
    with left:
        st.markdown(f"**Mean absolute Shapley value ({evaluation['shapley_rows']} transactions)**")
        st.bar_chart(data.ranked(evaluation["shapley_importance"]), x="feature", y="importance", horizontal=True)
    with right:
        st.markdown("**Permutation importance (drop in validation PR-AUC)**")
        st.bar_chart(data.ranked(evaluation["permutation_importance"]), x="feature", y="importance", horizontal=True)

    figure = resolve_path(service.config["paths"]["report_directory"]) / "threshold_tradeoff.png"
    if figure.is_file():
        st.subheader("Threshold trade-off")
        st.image(str(figure))

    st.subheader("Explain one transaction")
    examples = data.load_examples(service.config, service.metadata["data_source"])
    history = service.repository.frame(50)
    options = dict(examples)
    for _, row in history.iterrows():
        options[f"Prediction #{row['id']} ({row['fraud_probability']:.1%})"] = json.loads(row["features_json"])
    if not options:
        st.info("Make a prediction first.")
        return
    choice = st.selectbox("Transaction", list(options))
    if st.button("Explain"):
        with st.spinner("Estimating contributions"):
            ui.show_explanation(service.explain(options[choice]))
