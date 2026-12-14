
from pathlib import Path
from io import BytesIO

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

from train_model import FEATURES
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table
from reportlab.lib.styles import getSampleStyleSheet


# ==============================
# APPLICATION CONFIGURATION
# ==============================

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="wide"
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
        }

        [data-testid="stMetric"] {
            background: #162235;
            border: 1px solid #293b51;
            border-radius: 14px;
            padding: 18px;
        }

        h1 {
            letter-spacing: -1px;
        }

        .stButton > button {
            border-radius: 10px;
            font-weight: 600;
        }

        [data-testid="stSidebar"] {
            border-right: 1px solid #293b51;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ==============================
# LOAD TRAINED MODELS
# ==============================

st.sidebar.title("🛡️ FraudShield AI")
st.sidebar.caption("FINANCIAL SECURITY / ML LAB")

path = ROOT / "models/bundle.joblib"

if not path.exists():
    st.error("Trained models not found.")
    st.code("python generate_demo.py\npython train_model.py")
    st.stop()


@st.cache_resource
def load(p, mtime):
    return joblib.load(p)


b = load(str(path), path.stat().st_mtime)


# ==============================
# SIDEBAR NAVIGATION
# ==============================

st.sidebar.caption("Training source: " + b["source"])

page = st.sidebar.radio(
    "Workspace",
    [
        "Overview",
        "Single prediction",
        "Batch scan",
        "Fraud alerts",
        "Model performance",
        "SMOTE analysis",
        "Reports"
    ]
)

name = st.sidebar.selectbox(
    "Detection model",
    list(b["models"])
)

threshold = st.sidebar.number_input(
    "Decision threshold",
    value=float(b["thresholds"][name]),
    format="%.6f",
    key=f"threshold_{name}"
)

st.title("🛡️ FraudShield AI")

st.caption(
    "Intelligent transaction monitoring • Offline research prototype"
)

if b["source"] == "demo.csv":
    st.warning(
        "Synthetic demo data — not validated for real financial decisions."
    )


# ==============================
# PREDICTION FUNCTION
# ==============================

def predict(df):

    missing = [f for f in FEATURES if f not in df.columns]

    if missing:
        raise ValueError(
            "Missing columns: " + ", ".join(missing)
        )

    x = df[FEATURES].apply(
        pd.to_numeric,
        errors="raise"
    )

    if not np.isfinite(x.to_numpy()).all():
        raise ValueError(
            "Missing or non-finite values are not supported."
        )

    model = b["models"][name]

    if name == "Isolation Forest":
        scores = -model.decision_function(x)
    else:
        scores = model.predict_proba(x)[:, 1]

    out = df.copy()

    out["Model"] = name
    out["RiskScore"] = scores
    out["Threshold"] = threshold
    out["Flag"] = (scores >= threshold).astype(int)

    out["Status"] = np.where(
        out["Flag"] == 1,
        "Review required",
        "Not flagged"
    )

    return out


# ==============================
# PAGE 1: OVERVIEW
# ==============================

if page == "Overview":

    st.header("Security Overview")

    c = b["counts"]
    total = sum(c.values())

    cols = st.columns(4)

    labels = [
        "Dataset Transactions",
        "Legitimate",
        "Fraud",
        "Fraud Rate"
    ]

    values = [
        f"{total:,}",
        f"{c.get(0, 0):,}",
        f"{c.get(1, 0):,}",
        f"{c.get(1, 0) / total:.3%}"
    ]

    for col, label, value in zip(cols, labels, values):
        col.metric(label, value)

    st.divider()

    a, z = st.columns(2)

    pie = px.pie(
        names=["Legitimate", "Fraud"],
        values=[c.get(0, 0), c.get(1, 0)],
        hole=0.65,
        title="Original Dataset Distribution",
        color_discrete_sequence=["#22c55e", "#ef4444"]
    )

    a.plotly_chart(
        pie,
        use_container_width=True
    )

    recall_chart = px.bar(
        pd.DataFrame(b["metrics"]),
        x="Model",
        y="Recall",
        title="Held-out Test Recall",
        color="Model"
    )

    z.plotly_chart(
        recall_chart,
        use_container_width=True
    )


# ==============================
# PAGE 2: SINGLE PREDICTION
# ==============================

elif page == "Single prediction":

    st.header("Transaction Risk Analyser")

    st.caption(
        "Select a sample transaction or modify the input features."
    )

    samples = b["samples"].reset_index(drop=True)

    idx = st.selectbox(
        "Load example",
        range(len(samples)),
        format_func=lambda i: (
            f"Example {i + 1} — "
            f"Known class {int(samples.iloc[i].Class)}"
        )
    )

    with st.form(f"prediction_{idx}"):

        vals = {}
        cols = st.columns(3)

        for i, feature in enumerate(FEATURES):

            vals[feature] = cols[i % 3].number_input(
                feature,
                value=float(samples.iloc[idx][feature]),
                format="%.6f"
            )

        submit = st.form_submit_button(
            "Analyse Transaction",
            type="primary"
        )

    if submit:

        try:

            result = predict(pd.DataFrame([vals]))
            row = result.iloc[0]

            st.divider()
            st.subheader("Prediction Result")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Model Score",
                f"{row.RiskScore:.6f}"
            )

            col2.metric(
                "Transaction Amount",
                f"${row.Amount:,.2f}"
            )

            col3.metric(
                "Fraud Flag",
                int(row.Flag)
            )

            if row.Flag == 1:

                st.error(
                    "🚨 Potential fraud — review required"
                )

            else:

                st.success(
                    "✅ Not flagged by selected model"
                )

            st.caption(
                "Score is not a calibrated fraud probability."
            )

            st.session_state["results"] = result

            st.download_button(
                "Download Prediction",
                result.to_csv(index=False),
                "single_prediction.csv",
                "text/csv"
            )

        except Exception as e:
            st.error(str(e))


# ==============================
# PAGE 3: BATCH SCAN
# ==============================

elif page == "Batch scan":

    st.header("Batch Transaction Scanning")

    upload = st.file_uploader(
        "Upload CSV with Time, V1–V28, Amount",
        type=["csv"]
    )

    demo = st.checkbox(
        "Use bundled synthetic sample"
    )

    if st.button(
        "Scan Transactions",
        type="primary"
    ):

        try:

            if upload is not None:
                df = pd.read_csv(upload)

            elif demo:
                df = pd.read_csv(
                    ROOT / "data/sample_transactions.csv"
                )

            else:
                df = None

            if df is None:

                st.error(
                    "Upload a CSV file or select the sample."
                )

            else:

                with st.spinner("Analysing transactions..."):

                    result = predict(df)

                    st.session_state["results"] = result

                st.success("Transaction scan completed.")

        except Exception as e:
            st.error(str(e))

    if "results" in st.session_state:

        r = st.session_state["results"]

        total = len(r)
        flagged = int(r["Flag"].sum())
        legitimate = total - flagged

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Transactions", total)
        col2.metric("Flagged Transactions", flagged)
        col3.metric("Not Flagged", legitimate)

        col4.metric(
            "Flagged Rate",
            f"{flagged / total:.2%}" if total else "0%"
        )

        st.divider()

        chart = px.pie(
            names=["Not Flagged", "Flagged"],
            values=[legitimate, flagged],
            hole=0.6,
            color_discrete_sequence=["#22c55e", "#ef4444"],
            title="Transaction Scan Results"
        )

        st.plotly_chart(
            chart,
            use_container_width=True
        )

        st.dataframe(
            r,
            use_container_width=True
        )

        st.download_button(
            "Download Flagged Dataset",
            r.to_csv(index=False),
            "flagged_transactions.csv",
            "text/csv"
        )


# ==============================
# PAGE 4: FRAUD ALERTS
# ==============================

elif page == "Fraud alerts":

    st.header("🚨 Investigation Queue")

    r = st.session_state.get("results")

    if r is None:

        st.info(
            "Run a prediction or batch scan first."
        )

    else:

        alerts = r[r["Flag"] == 1].sort_values(
            "RiskScore",
            ascending=False
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "Open Review Items",
            len(alerts)
        )

        col2.metric(
            "Total Flagged Amount",
            f"${alerts['Amount'].sum():,.2f}"
        )

        minimum = st.number_input(
            "Minimum Transaction Amount",
            min_value=0.0
        )

        filtered = alerts[
            alerts["Amount"] >= minimum
        ]

        if filtered.empty:

            st.success(
                "No flagged transactions match the filter."
            )

        else:

            st.dataframe(
                filtered,
                use_container_width=True
            )

            st.download_button(
                "Download Fraud Alerts",
                filtered.to_csv(index=False),
                "fraud_alerts.csv",
                "text/csv"
            )


# ==============================
# PAGE 5: MODEL PERFORMANCE
# ==============================

elif page == "Model performance":

    st.header("Held-out Model Evaluation")

    m = pd.DataFrame(b["metrics"])

    formatting = {
        c: "{:.4f}"
        for c in m.columns
        if c != "Model"
    }

    st.dataframe(
        m.style.format(formatting),
        use_container_width=True
    )

    comparison = px.bar(
        m,
        x="Model",
        y=["Precision", "Recall", "F1", "PR-AUC (AP)"],
        barmode="group",
        title="Machine Learning Model Comparison"
    )

    st.plotly_chart(
        comparison,
        use_container_width=True
    )

    col1, col2 = st.columns(2)

    matrix = px.imshow(
        b["matrices"][name],
        text_auto=True,
        x=["Not Flagged", "Flagged"],
        y=["Legitimate", "Fraud"],
        labels={
            "x": "Predicted",
            "y": "Actual"
        },
        title="Confusion Matrix",
        color_continuous_scale="Blues"
    )

    col1.plotly_chart(
        matrix,
        use_container_width=True
    )

    rr, pp = b["curves"][name]

    pr_curve = px.line(
        x=rr,
        y=pp,
        labels={
            "x": "Recall",
            "y": "Precision"
        },
        title="Precision–Recall Curve"
    )

    col2.plotly_chart(
        pr_curve,
        use_container_width=True
    )

    st.caption(
        "Evaluation uses saved validation-selected thresholds, "
        "not the sidebar override."
    )


# ==============================
# PAGE 6: SMOTE ANALYSIS
# ==============================

elif page == "SMOTE analysis":

    st.header("Class Imbalance Laboratory")

    c = b["train_counts"]
    n = max(c.values())

    frame = pd.DataFrame({
        "Class": ["Legitimate", "Fraud"] * 2,
        "Count": [c[0], c[1], n, n],
        "Stage": [
            "Before SMOTE",
            "Before SMOTE",
            "After SMOTE",
            "After SMOTE"
        ]
    })

    col1, col2 = st.columns(2)

    col1.metric(
        "Original Fraud Samples",
        f"{c[1]:,}"
    )

    col2.metric(
        "Fraud Samples After SMOTE",
        f"{n:,}"
    )

    chart = px.bar(
        frame,
        x="Stage",
        y="Count",
        color="Class",
        barmode="group",
        log_y=True,
        color_discrete_map={
            "Legitimate": "#22c55e",
            "Fraud": "#ef4444"
        },
        title="Before and After SMOTE"
    )

    st.plotly_chart(
        chart,
        use_container_width=True
    )

    st.dataframe(
        frame,
        use_container_width=True
    )

    st.info(
        "SMOTE is applied only to supervised training data. "
        "Isolation Forest learns from legitimate training records. "
        "Validation and test sets remain untouched."
    )


# ==============================
# PAGE 7: REPORTS
# ==============================

elif page == "Reports":

    st.header("Export Centre")

    st.caption(
        "Download model evaluation and transaction reports."
    )

    m = pd.DataFrame(b["metrics"])

    st.download_button(
        "Download Model Metrics CSV",
        m.to_csv(index=False),
        "model_metrics.csv",
        "text/csv"
    )

    r = st.session_state.get("results")

    buf = BytesIO()
    styles = getSampleStyleSheet()

    story = [
        Paragraph(
            "FraudShield AI - Evaluation Report",
            styles["Title"]
        ),

        Paragraph(
            "Offline prototype. Source: " + b["source"],
            styles["Normal"]
        ),

        Spacer(1, 12),

        Table(
            [["Model", "Precision", "Recall", "F1", "AP"]]
            +
            [
                [v["Model"]]
                +
                [
                    f"{v[k]:.4f}"
                    for k in [
                        "Precision",
                        "Recall",
                        "F1",
                        "PR-AUC (AP)"
                    ]
                ]
                for v in b["metrics"]
            ]
        )
    ]

    if r is not None:

        story.extend([
            Spacer(1, 12),

            Paragraph(
                f"Latest scan: {len(r)} transactions; "
                f"{int(r.Flag.sum())} flagged.",
                styles["Normal"]
            )
        ])

        st.download_button(
            "Download Latest Scan CSV",
            r.to_csv(index=False),
            "flagged_transactions.csv",
            "text/csv"
        )

    SimpleDocTemplate(buf).build(story)

    st.download_button(
        "Download PDF Report",
        buf.getvalue(),
        "fraud_report.pdf",
        "application/pdf"
    )


# ==============================
# FOOTER
# ==============================

st.sidebar.divider()

st.sidebar.caption(
    "FraudShield AI | Machine Learning Project"
)

st.sidebar.caption(
    "Powered by Python, Scikit-learn & Streamlit"
)
