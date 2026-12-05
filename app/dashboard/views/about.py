import streamlit as st

from app.components import ui


def render() -> None:
    service = ui.require_service()
    ui.page_header("About Project", "Credit Card Fraud Detection with Explainable AI and Risk Monitoring", service)
    st.write(
        "A local demonstration that trains and compares fraud classifiers, scores transactions, explains each score, "
        "stores predictions in SQLite and watches for drift."
    )
    st.subheader("Technologies")
    st.write("Python, scikit-learn, pandas, NumPy, FastAPI, Pydantic, Streamlit, SQLite, Matplotlib, Seaborn, pytest.")
    st.subheader("Loaded model")
    st.json(service.metadata)
    st.subheader("Dataset")
    st.write(
        "The intended dataset is the European Credit Card Fraud Detection set published on Kaggle by the ULB Machine "
        "Learning Group: 284,807 transactions from two days in September 2013, of which 492 are fraud. "
        "Features V1 to V28 are anonymised principal components."
    )
    st.write(f"This model was trained on: {service.metadata['data_description']}")
    st.subheader("Limitations")
    st.markdown(
        "- Not connected to any payment network or bank.\n"
        "- Anonymised components cannot be explained in business terms.\n"
        "- A stratified random split does not test performance on future periods.\n"
        "- Risk categories and actions are illustrative, not bank policy.\n"
        "- Explanations describe the model, not the cause of a transaction."
    )
