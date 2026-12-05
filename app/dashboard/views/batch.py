import streamlit as st

from app.components import data, ui
from src.config import sample_directory
from src.features.schema import INPUT_FEATURES


def render() -> None:
    service = ui.require_service()
    ui.page_header("Batch Prediction", "Score a CSV file of transactions", service)
    st.write(f"Required columns: {', '.join(INPUT_FEATURES)}. An optional Class column enables performance monitoring.")
    sample = sample_directory(service.config, service.metadata["data_source"]) / "sample_batch.csv"
    if sample.is_file():
        st.download_button("Download sample CSV", sample.read_bytes(), "sample_batch.csv", "text/csv")

    upload = st.file_uploader("CSV file", type=["csv"])
    if upload is None:
        return
    try:
        frame = data.read_upload(upload.getvalue())
    except ValueError as error:
        st.error(str(error))
        return
    st.dataframe(frame.head(10))
    extra = data.ignored_columns(frame)
    if extra:
        st.info(f"{len(extra)} unrecognised column(s) will be ignored and not stored.")
    if st.button("Run predictions"):
        try:
            with st.spinner("Scoring"):
                results = service.predict_batch(frame, source="dashboard-batch")
        except ValueError as error:
            st.error(str(error))
            return
        st.session_state["batch"] = (upload.name, results, data.batch_download(frame, results))

    stored = st.session_state.get("batch")
    if stored and stored[0] == upload.name:
        _, results, payload = stored
        columns = st.columns(3)
        columns[0].metric("Rows scored", f"{len(results):,}")
        columns[1].metric("Suspected fraud", f"{int(results['predicted_class'].sum()):,}")
        columns[2].metric("Critical risk", f"{int((results['risk_level'] == 'Critical Risk').sum()):,}")
        st.dataframe(results.sort_values("fraud_probability", ascending=False))
        st.download_button("Download results", payload, "fraud_predictions.csv", "text/csv")
