import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.dashboard.views import about, batch, detection, explain, monitoring, overview, performance

PAGES = {
    "Overview Dashboard": overview.render,
    "Transaction Detection": detection.render,
    "Batch Prediction": batch.render,
    "Model Performance": performance.render,
    "Explainable AI": explain.render,
    "Monitoring": monitoring.render,
    "About Project": about.render,
}


def main() -> None:
    st.set_page_config(page_title="Fraud Detection Console", layout="wide")
    st.sidebar.title("Fraud Detection Console")
    selected = st.sidebar.radio("Navigation", list(PAGES))
    st.sidebar.caption("Local simulation. No real payment data should be entered.")
    PAGES[selected]()


main()
