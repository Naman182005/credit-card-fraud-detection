import streamlit as st

from app.components import data, ui
from src.features.schema import PCA_FEATURES, FeatureValidationError


def render() -> None:
    service = ui.require_service()
    ui.page_header("Transaction Detection", "Score a single simulated transaction", service)
    examples = data.load_examples(service.config, service.metadata["data_source"])

    choice = st.selectbox("Start from", ["Blank transaction", *examples])
    values = examples.get(choice, {})
    with st.form("transaction"):
        columns = st.columns(2)
        amount = columns[0].number_input(
            "Amount", min_value=0.0, value=float(values.get("Amount", 100.0)), step=1.0, key=f"{choice}-Amount"
        )
        time_value = columns[1].number_input(
            "Time (seconds since first transaction)", min_value=0.0,
            value=float(values.get("Time", 43200.0)), step=60.0, key=f"{choice}-Time",
        )
        with st.expander("Anonymised components V1 to V28"):
            grid = st.columns(4)
            components = {
                name: grid[index % 4].number_input(
                    name, value=float(values.get(name, 0.0)), format="%.4f", key=f"{choice}-{name}"
                )
                for index, name in enumerate(PCA_FEATURES)
            }
        threshold = st.slider("Review threshold", 0.001, 0.999, float(min(max(service.threshold, 0.001), 0.999)), 0.001, format="%.3f")
        submitted = st.form_submit_button("Analyse transaction")

    st.caption(
        "A lower threshold catches more fraud and raises more false alerts. "
        "A higher threshold does the reverse. Risk categories are demonstration bands, not bank policy."
    )
    if submitted:
        features = {"Time": time_value, "Amount": amount, **components}
        try:
            with st.spinner("Scoring"):
                result = service.predict_one(features, source="dashboard", threshold=threshold)
        except (FeatureValidationError, ValueError) as error:
            st.error(str(error))
            return
        ui.show_result(result)
