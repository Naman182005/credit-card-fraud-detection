import pandas as pd
import streamlit as st

from app.components import data, ui


def render() -> None:
    service = ui.require_service()
    ui.page_header("Overview", "Dataset, model and activity at a glance", service)
    evaluation = ui.require_evaluation(service)
    summary = ui.dataset_summary(service)
    final = evaluation["models"][evaluation["selected_model"]]
    test = final["test"]

    if summary:
        columns = st.columns(4)
        columns[0].metric("Total transactions", f"{summary['rows']:,}")
        columns[1].metric("Fraudulent", f"{summary['fraud']:,}")
        columns[2].metric("Legitimate", f"{summary['legitimate']:,}")
        columns[3].metric("Fraud share", f"{summary['fraud_percentage']:.3f}%")
        st.caption(f"Training dataset: {summary['data_description']}")

    st.subheader(f"Selected model: {final['title']}")
    columns = st.columns(4)
    columns[0].metric("Fraud detection rate (test recall)", f"{test['recall']:.1%}")
    columns[1].metric("Precision", f"{test['precision']:.1%}")
    columns[2].metric("PR-AUC", f"{test['pr_auc']:.3f}")
    columns[3].metric("False alerts on test", f"{test['false_positives']:,}")

    left, right = st.columns(2)
    table = data.metrics_table(evaluation, "test")
    with left:
        st.markdown("**PR-AUC by model (test)**")
        st.bar_chart(table, x="model", y="pr_auc")
    with right:
        st.markdown("**Recall and precision by model (test)**")
        st.bar_chart(table, x="model", y=["recall", "precision"], stack=False)

    st.subheader("Prediction activity")
    history = service.repository.frame()
    if history.empty:
        st.info("No predictions yet. Use Transaction Detection or Batch Prediction.")
        return
    columns = st.columns(3)
    columns[0].metric("Predictions stored", f"{service.repository.count():,}")
    columns[1].metric("Flagged (latest 5,000)", f"{int(history['predicted_class'].sum()):,}")
    columns[2].metric("Flag rate", f"{history['predicted_class'].mean():.2%}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Risk categories**")
        counts = history["risk_level"].value_counts().rename("transactions")
        st.bar_chart(pd.DataFrame(counts))
    with right:
        st.markdown("**Score distribution**")
        st.bar_chart(data.score_histogram(history["fraud_probability"]))
