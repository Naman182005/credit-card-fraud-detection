import pandas as pd
import streamlit as st

from app.components import data, ui


def render() -> None:
    service = ui.require_service()
    ui.page_header("Monitoring", "Prediction history, trends, drift and live performance", service)
    if st.button("Refresh"):
        st.rerun()
    summary = service.monitoring_summary()
    if not summary["window_rows"]:
        st.info("No predictions recorded yet.")
        return
    history = service.repository.frame()

    columns = st.columns(3)
    columns[0].metric("Total predictions", f"{summary['total_predictions']:,}")
    columns[1].metric("Flagged in window", f"{summary['flagged']:,}")
    columns[2].metric("Drift status", summary["drift"]["status"].replace("_", " ").title())

    volume = pd.DataFrame(summary["daily_volume"])
    left, right = st.columns(2)
    with left:
        st.markdown("**Daily transaction volume and alerts**")
        st.bar_chart(volume, x="date", y=["transactions", "flagged"], stack=False)
    with right:
        st.markdown("**Fraud probability distribution**")
        st.bar_chart(data.score_histogram(history["fraud_probability"]))
    st.markdown("**Mean daily fraud score**")
    st.line_chart(volume, x="date", y="mean_score")

    st.subheader("Data and feature drift")
    drift = summary["drift"]
    st.write(drift["message"])
    if drift["features"]:
        table = pd.DataFrame(drift["features"])
        st.bar_chart(table.head(12), x="feature", y="psi")
        st.dataframe(table, hide_index=True)
        settings = service.config["monitoring"]
        st.caption(
            f"PSI of {settings['psi_warning']} or more is a warning and {settings['psi_alert']} or more an alert. "
            "Small windows and hand-picked uploads can trigger alerts."
        )

    st.subheader("Performance on labelled predictions")
    performance = summary["performance"]
    if performance["status"] == "no_labels":
        st.info("No labels yet. Upload a CSV with a Class column or record an outcome below.")
    else:
        metrics = performance["metrics"]
        columns = st.columns(4)
        columns[0].metric("Labelled rows", f"{performance['labelled_rows']:,}")
        columns[1].metric("Precision", f"{metrics['precision']:.1%}")
        columns[2].metric("Recall", f"{metrics['recall']:.1%}")
        columns[3].metric("F1", f"{metrics['f1']:.3f}")
        if performance["status"] == "single_class":
            st.caption("Only one class is labelled so far, so these figures are not yet meaningful.")

    with st.form("feedback"):
        identifier = st.number_input("Prediction ID", min_value=1, step=1)
        actual = st.selectbox("Actual outcome", [0, 1], format_func=lambda value: "Fraud" if value else "Legitimate")
        if st.form_submit_button("Record outcome"):
            if service.repository.set_actual_class(int(identifier), int(actual)):
                st.success("Outcome recorded.")
            else:
                st.error("Prediction not found.")

    st.subheader("Prediction history")
    visible = history.drop(columns=["features_json"])
    st.dataframe(visible, hide_index=True)
    st.download_button("Download history", visible.to_csv(index=False).encode("utf-8"), "prediction_history.csv", "text/csv")
