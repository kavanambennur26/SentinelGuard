
import base64
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="SentinelGuard | Banking Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path("sentinelguard_xgboost_tuned.pkl")
BACKGROUND_PATH = Path("sentinelGuard.png")


# ==========================================================
# PREMIUM DARK THEME
# ==========================================================

if BACKGROUND_PATH.exists():
    encoded_bg = base64.b64encode(
        BACKGROUND_PATH.read_bytes()
    ).decode("utf-8")

    background_css = f"""
        background:
            linear-gradient(
                rgba(5, 15, 38, 0.82),
                rgba(5, 15, 38, 0.91)
            ),
            url("data:image/png;base64,{encoded_bg}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    """
else:
    background_css = """
        background: linear-gradient(
            135deg,
            #071426 0%,
            #102746 55%,
            #071426 100%
        );
    """

st.markdown(
    f"""
    <style>
    .stApp {{ {background_css} }}

    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }}

    h1, h2, h3, h4 {{
        color: #F8FAFC !important;
    }}

    p, li, label, .stMarkdown,
    [data-testid="stWidgetLabel"] {{
        color: #E5EEF9 !important;
    }}

    [data-testid="stMetric"] {{
        background: rgba(15, 35, 61, 0.92);
        border: 1px solid rgba(96, 165, 250, 0.35);
        padding: 14px 16px;
        border-radius: 13px;
    }}

    [data-testid="stMetricLabel"] {{
        color: #C7D9EF !important;
    }}

    [data-testid="stMetricValue"] {{
        color: #7DD3FC !important;
    }}

    [data-testid="stFileUploader"] {{
        background: rgba(255,255,255,0.96);
        border: 2px solid #60A5FA;
        border-radius: 12px;
        padding: 12px;
    }}

    [data-testid="stFileUploader"] p,
    [data-testid="stFileUploader"] span,
    [data-testid="stFileUploader"] small {{
        color: #14213D !important;
    }}

    [data-testid="stFileUploader"] button {{
        background: #2563EB !important;
        color: white !important;
    }}

    [data-testid="stAlert"] {{
        background: rgba(239, 246, 255, 0.97) !important;
        border-radius: 10px;
    }}

    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] div {{
        color: #10213A !important;
    }}

    input, textarea {{
        color: #10213A !important;
    }}

    [data-baseweb="select"] * {{
        color: #10213A !important;
    }}

    .stButton > button,
    .stDownloadButton > button {{
        border-radius: 9px;
        font-weight: 650;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# LOAD TUNED XGBOOST MODEL
# ==========================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH.name} was not found. "
            "Keep it in the same folder as app.py."
        )

    saved = joblib.load(MODEL_PATH)

    required_keys = ["model", "features", "threshold"]

    for key in required_keys:
        if key not in saved:
            raise ValueError(
                f"The saved model file is missing '{key}'. "
                "Please check train_models.py."
            )

    model = saved["model"]
    features = list(saved["features"])
    threshold = float(saved["threshold"])

    metrics = saved.get(
        "evaluation_metrics",
        saved.get("metrics", {})
    )

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The loaded model does not support probability predictions."
        )

    if not 0 < threshold < 1:
        raise ValueError("The saved fraud threshold is invalid.")

    return saved, model, features, threshold, metrics


try:
    (
        saved_artifact,
        model,
        features,
        saved_threshold,
        saved_metrics
    ) = load_model()

except Exception as exc:
    st.error(f"Model loading failed: {exc}")
    st.stop()


# ==========================================================
# SHARED PREPROCESSING AND PREDICTION
# ==========================================================

def prepare_model_input(raw_frame):

    missing = [
        feature for feature in features
        if feature not in raw_frame.columns
    ]

    if missing:
        raise ValueError(
            "Missing required model features: "
            + ", ".join(missing)
        )

    prepared = raw_frame.loc[:, features].copy()

    for column in features:
        prepared[column] = pd.to_numeric(
            prepared[column],
            errors="coerce"
        )

    if prepared.isna().any().any():

        bad_columns = prepared.columns[
            prepared.isna().any()
        ].tolist()

        raise ValueError(
            "Missing or non-numeric values found in: "
            + ", ".join(bad_columns)
        )

    # The saved XGBoost artifact contains a complete pipeline.
    # Scaling is already performed inside that pipeline.
    # Do not scale the input a second time.

    return prepared


def get_fraud_probabilities(prepared_frame):

    probabilities = model.predict_proba(prepared_frame)

    classes = list(
        getattr(model, "classes_", [0, 1])
    )

    if 1 not in classes:
        raise ValueError(
            "The saved model does not contain fraud class 1."
        )

    fraud_column = classes.index(1)

    return np.asarray(
        probabilities[:, fraud_column],
        dtype=float
    )


def get_risk_level(probability, threshold):

    if probability < threshold:
        return "Low Risk"

    elif probability < 0.50:
        return "Medium Risk"

    return "High Risk"


def make_results(raw_frame, active_threshold):

    prepared = prepare_model_input(raw_frame)

    probabilities = get_fraud_probabilities(prepared)

    predictions = (
        probabilities >= active_threshold
    ).astype(int)

    output = raw_frame.copy()

    output.insert(
        0,
        "Transaction ID",
        np.arange(1, len(output) + 1)
    )

    output["Fraud Probability (%)"] = np.round(
        probabilities * 100,
        2
    )

    output["Prediction"] = predictions

    output["Status"] = np.where(
        predictions == 1,
        "Potential Fraud",
        "Legitimate"
    )

    output["Risk Level"] = [
        get_risk_level(probability, active_threshold)
        for probability in probabilities
    ]

    return output


def metric_value(metric_dict, *names):

    for name in names:

        value = metric_dict.get(name)

        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                pass

    return None


# ==========================================================
# HEADER AND SIDEBAR
# ==========================================================

st.title("🛡️ SentinelGuard")

st.subheader("BANKING FRAUD INTELLIGENCE PLATFORM")

st.write(
    "An intelligent machine-learning platform for identifying "
    "suspicious credit-card transactions."
)

st.sidebar.title("🛡️ SentinelGuard")
st.sidebar.caption("BANKING FRAUD INTELLIGENCE")
st.sidebar.markdown("---")

st.sidebar.success("Tuned XGBoost model loaded")

st.sidebar.write(
    f"**Model:** {saved_artifact.get('model_name', type(model).__name__)}"
)

st.sidebar.write(f"**Input features:** {len(features)}")

st.sidebar.write(
    f"**Saved threshold:** {saved_threshold:.4f}"
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "Predictions are decision-support estimates, not proof of fraud."
)


# ==========================================================
# EXPLAINABLE AI
# ==========================================================

st.divider()

st.header("🔍 Explainable AI – Fraud Decision Insights")

st.write(
    "Understand which transaction features influence "
    "fraud predictions using SHAP explainability."
)

st.info(
    "SHAP explanations must be regenerated using the new tuned "
    "XGBoost model. Existing explanation images may belong to "
    "the previous model."
)

shap_summary_path = Path("shap_summary.png")
shap_transaction_path = Path("shap_transaction_explanation.png")

shap_col1, shap_col2 = st.columns(2)

with shap_col1:

    st.subheader("Global Feature Importance")

    if shap_summary_path.exists():

        st.image(
            str(shap_summary_path),
            caption="SHAP Summary – Verify this was generated for the current model",
            use_container_width=True
        )

    else:
        st.warning(
            "SHAP summary image not found. "
            "Regenerate it using explain_model.py."
        )


with shap_col2:

    st.subheader("Individual Transaction Explanation")

    if shap_transaction_path.exists():

        st.image(
            str(shap_transaction_path),
            caption="SHAP Explanation – Verify this was generated for the current model",
            use_container_width=True
        )

    else:
        st.warning(
            "SHAP transaction image not found. "
            "Regenerate it using explain_model.py."
        )


# ==========================================================
# THRESHOLD CONTROL
# ==========================================================

st.header("🎚️ Fraud Detection Controls")

if "active_threshold" not in st.session_state:

    st.session_state.active_threshold = float(
        np.clip(saved_threshold, 0.01, 0.95)
    )


threshold_col, reset_col = st.columns([5, 1])

with threshold_col:

    active_threshold = st.slider(
        "Fraud alert threshold",
        min_value=0.01,
        max_value=0.95,
        step=0.01,
        key="active_threshold",
        help=(
            "Lower thresholds flag more transactions. "
            "Higher thresholds reduce alerts but may miss fraud."
        ),
    )


with reset_col:

    st.write("")
    st.write("")

    if st.button("Reset"):

        st.session_state.active_threshold = float(
            np.clip(saved_threshold, 0.01, 0.95)
        )

        st.rerun()


st.caption(
    f"Current threshold: {active_threshold:.2f}. "
    "A transaction is flagged when its estimated fraud probability "
    "meets or exceeds this value."
)

st.divider()


# ==========================================================
# CSV UPLOAD AND DATASET VALIDATION
# ==========================================================

st.header("📁 Upload Transaction Dataset")

uploaded_file = st.file_uploader(
    "Choose a transaction CSV file",
    type=["csv"],
    help=(
        "The CSV must contain every feature used "
        "when the model was trained."
    ),
)

results = None
raw_input_data = None

if uploaded_file is not None:

    try:

        raw_input_data = pd.read_csv(uploaded_file)

        st.success("Dataset uploaded successfully!")

        info1, info2, info3 = st.columns(3)

        info1.metric(
            "Rows",
            f"{len(raw_input_data):,}"
        )

        info2.metric(
            "Columns",
            f"{raw_input_data.shape[1]:,}"
        )

        info3.metric(
            "File size",
            f"{uploaded_file.size / (1024 * 1024):.1f} MB"
        )

        with st.expander(
            "Preview uploaded transactions",
            expanded=False
        ):

            st.dataframe(
                raw_input_data.head(10),
                use_container_width=True
            )

        missing = [
            col for col in features
            if col not in raw_input_data.columns
        ]

        if missing:

            st.error(
                "This dataset does not match the saved model. "
                "Missing features: " + ", ".join(missing)
            )

        else:

            with st.spinner("Analyzing transactions..."):

                results = make_results(
                    raw_input_data,
                    active_threshold
                )

            st.success("Transaction analysis completed.")

    except Exception as exc:

        st.error(f"Could not process this CSV: {exc}")


# ==========================================================
# DASHBOARD: ALERTS, KPIs AND ANALYTICS
# ==========================================================

if results is not None:

    total = len(results)

    fraud_count = int(
        (results["Prediction"] == 1).sum()
    )

    legitimate_count = total - fraud_count

    fraud_rate = (
        fraud_count / total * 100
        if total else 0.0
    )

    # ------------------------------------------------------
    # FRAUD ALERT CENTER
    # ------------------------------------------------------

    st.header("🚨 Fraud Alert Center")

    if fraud_count:

        st.error(
            f"ALERT: {fraud_count:,} transaction(s) flagged "
            f"as potential fraud at threshold {active_threshold:.2f}."
        )

        alert_preview = results[
            results["Prediction"] == 1
        ].sort_values(
            "Fraud Probability (%)",
            ascending=False
        )

        st.dataframe(
            alert_preview.head(10),
            use_container_width=True,
            hide_index=True
        )

    else:

        st.success(
            "No transactions crossed the current fraud threshold."
        )

    # ------------------------------------------------------
    # TRANSACTION OVERVIEW
    # ------------------------------------------------------

    st.header("📊 Transaction Overview")

    k1, k2, k3, k4 = st.columns(4)

    k1.metric("Total transactions", f"{total:,}")
    k2.metric("Potential fraud", f"{fraud_count:,}")
    k3.metric("Legitimate", f"{legitimate_count:,}")
    k4.metric("Flagged rate", f"{fraud_rate:.2f}%")

    # ------------------------------------------------------
    # ADVANCED ANALYTICS
    # ------------------------------------------------------

    st.subheader("Advanced Analytics")

    chart_left, chart_right = st.columns(2)

    with chart_left:

        st.markdown("**Risk-level distribution**")

        risk_order = [
            "Low Risk",
            "Medium Risk",
            "High Risk"
        ]

        risk_counts = (
            results["Risk Level"]
            .value_counts()
            .reindex(risk_order, fill_value=0)
        )

        st.bar_chart(risk_counts)

    with chart_right:

        st.markdown("**Fraud vs. legitimate transactions**")

        status_counts = pd.Series({
            "Legitimate": legitimate_count,
            "Potential Fraud": fraud_count
        })

        st.bar_chart(status_counts)

    st.markdown("**Fraud probability distribution**")

    probability_histogram = pd.cut(
        results["Fraud Probability (%)"],
        bins=[
            -0.01, 10, 20, 40, 60, 80, 100.01
        ],
        labels=[
            "0–10%",
            "10–20%",
            "20–40%",
            "40–60%",
            "60–80%",
            "80–100%"
        ],
    ).value_counts(sort=False)

    st.bar_chart(probability_histogram)

    st.divider()

    # ------------------------------------------------------
    # TRANSACTION EXPLORER
    # ------------------------------------------------------

    st.header("🔎 Transaction Explorer")

    filter1, filter2, filter3 = st.columns(3)

    with filter1:

        status_filter = st.selectbox(
            "Transaction status",
            ["All", "Potential Fraud", "Legitimate"]
        )

    with filter2:

        risk_filter = st.selectbox(
            "Risk level",
            [
                "All",
                "Low Risk",
                "Medium Risk",
                "High Risk"
            ]
        )

    with filter3:

        min_probability = st.number_input(
            "Minimum fraud probability (%)",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=1.0
        )

    explorer = results.copy()

    if status_filter != "All":

        explorer = explorer[
            explorer["Status"] == status_filter
        ]

    if risk_filter != "All":

        explorer = explorer[
            explorer["Risk Level"] == risk_filter
        ]

    explorer = explorer[
        explorer["Fraud Probability (%)"] >= min_probability
    ]

    st.caption(
        f"Showing {len(explorer):,} matching transaction(s)."
    )

    st.dataframe(
        explorer.sort_values(
            "Fraud Probability (%)",
            ascending=False
        ),
        use_container_width=True,
        height=380,
        hide_index=True
    )

    st.divider()

    # ------------------------------------------------------
    # MODEL PERFORMANCE
    # ------------------------------------------------------

    st.header("🎯 Model Performance")

    st.info(
        "The following metrics were calculated using the "
        "held-out test dataset. They are separate from predictions "
        "on the uploaded CSV."
    )

    accuracy = metric_value(
        saved_metrics,
        "accuracy",
        "Accuracy"
    )

    precision = metric_value(
        saved_metrics,
        "precision",
        "Precision"
    )

    recall = metric_value(
        saved_metrics,
        "recall",
        "Recall"
    )

    f1 = metric_value(
        saved_metrics,
        "f1_score",
        "f1",
        "F1 Score"
    )

    fp_rate = metric_value(
        saved_metrics,
        "false_positive_rate",
        "fpr",
        "False Positive Rate"
    )

    latency = metric_value(
        saved_metrics,
        "inference_latency_ms",
        "latency_ms",
        "Inference Latency (ms)"
    )

    metric_cols = st.columns(4)

    for col, label, value in zip(
        metric_cols,
        ["Accuracy", "Precision", "Recall", "F1 Score"],
        [accuracy, precision, recall, f1]
    ):

        col.metric(
            label,
            f"{value:.4f}" if value is not None else "Not saved"
        )

    target1, target2, target3 = st.columns(3)

    target1.metric(
        "Recall target (≥85%)",
        "Not verified" if recall is None
        else ("Met" if recall >= 0.85 else "Not met")
    )

    target2.metric(
        "False-positive target (<1%)",
        "Not saved" if fp_rate is None
        else ("Met" if fp_rate < 0.01 else "Not met")
    )

    target3.metric(
        "Latency target (<100ms)",
        "Not saved" if latency is None
        else ("Met" if latency < 100 else "Not met")
    )

    validation_ap = saved_artifact.get(
        "validation_average_precision"
    )

    if validation_ap is not None:

        st.metric(
            "Validation Average Precision",
            f"{float(validation_ap):.4f}"
        )

    if accuracy is not None and latency is not None:

        st.success(
            "Model evaluation metrics and measured inference "
            "latency successfully loaded from the saved model artifact."
        )

    st.caption(
        "Evaluation metrics are based on the held-out test dataset. "
        "Inference latency is based on the separate 300-prediction benchmark."
    )

    st.divider()

    # ------------------------------------------------------
    # ANALYSIS REPORT AND DOWNLOADS
    # ------------------------------------------------------

    st.header("📄 Analysis Report")

    report_lines = [
        "SENTINELGUARD - FRAUD ANALYSIS REPORT",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Model: {saved_artifact.get('model_name', 'Tuned XGBoost')}",
        f"Detection threshold: {active_threshold:.4f}",
        f"Total transactions: {total}",
        f"Potential fraud: {fraud_count}",
        f"Legitimate transactions: {legitimate_count}",
        f"Flagged rate: {fraud_rate:.2f}%",
        "",
        "NOTE: Predictions are model estimates and require human review."
    ]

    report_text = "\n".join(report_lines)

    download1, download2 = st.columns(2)

    with download1:

        st.download_button(
            "⬇️ Download full prediction CSV",
            data=results.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="sentinelguard_predictions.csv",
            mime="text/csv",
            use_container_width=True
        )

    with download2:

        st.download_button(
            "⬇️ Download summary report",
            data=report_text.encode("utf-8"),
            file_name="sentinelguard_report.txt",
            mime="text/plain",
            use_container_width=True
        )

    st.warning(
        "SentinelGuard predictions are model estimates, not "
        "confirmed fraud. A qualified analyst should review "
        "flagged transactions before action."
    )


# ==========================================================
# ADVANCED MODEL DRIFT MONITORING
# ==========================================================

st.divider()

st.header("📡 Advanced Model Drift Monitoring")

st.write(
    "Monitor changes in transaction feature distributions "
    "using the Kolmogorov-Smirnov statistical test."
)

if Path("drift_report.csv").exists():

    drift_data = pd.read_csv("drift_report.csv")

    required_drift_columns = [
        "Feature",
        "KS Statistic",
        "Status"
    ]

    if all(
        column in drift_data.columns
        for column in required_drift_columns
    ):

        drift_count = int(
            (drift_data["Status"] == "Drift Detected").sum()
        )

        total_features = len(drift_data)

        stable_count = total_features - drift_count

        drift_col1, drift_col2, drift_col3 = st.columns(3)

        drift_col1.metric(
            "Monitored Features",
            total_features
        )

        drift_col2.metric(
            "Potential Drift",
            drift_count
        )

        drift_col3.metric(
            "No Significant Drift",
            stable_count
        )

        if drift_count > 0:

            st.warning(
                f"Potential distribution drift detected in "
                f"{drift_count} features. Further investigation is recommended."
            )

        else:

            st.success(
                "No significant practical feature drift detected."
            )

        st.subheader("Feature Drift Report")

        st.dataframe(
            drift_data,
            use_container_width=True
        )

        st.subheader("KS Statistic by Feature")

        st.bar_chart(
            drift_data.set_index("Feature")["KS Statistic"]
        )

        st.caption(
            "This report compares historical portions of the dataset. "
            "It is an offline drift analysis, not live production monitoring."
        )

    else:

        st.error(
            "The drift report is missing one or more required columns."
        )

else:

    st.info(
        "Drift report not found. Run python drift_monitor.py "
        "to generate the report."
    )


# ==========================================================
# MANUAL TRANSACTION TESTING
# ==========================================================

st.divider()

st.header("🧪 Manual Transaction Testing")

st.write(
    "Enter the model's required feature values to score "
    "one transaction. For the credit-card dataset, "
    "V1–V28 are transformed input features."
)

with st.form("manual_transaction_form"):

    st.caption(
        "Enter values for all model features. Defaults are zero."
    )

    manual_values = {}

    manual_columns = st.columns(3)

    for index, feature in enumerate(features):

        with manual_columns[index % 3]:

            manual_values[feature] = st.number_input(
                feature,
                value=0.0,
                format="%.6f",
                key=f"manual_{feature}"
            )

    submitted = st.form_submit_button(
        "Analyze manual transaction",
        type="primary",
        use_container_width=True
    )


if submitted:

    try:

        manual_frame = pd.DataFrame(
            [manual_values],
            columns=features
        )

        manual_prepared = prepare_model_input(
            manual_frame
        )

        manual_probability = float(
            get_fraud_probabilities(manual_prepared)[0]
        )

        manual_prediction = int(
            manual_probability >= active_threshold
        )

        manual_risk = get_risk_level(
            manual_probability,
            active_threshold
        )

        result_col1, result_col2, result_col3 = st.columns(3)

        result_col1.metric(
            "Fraud probability",
            f"{manual_probability * 100:.2f}%"
        )

        result_col2.metric(
            "Decision",
            "Potential Fraud" if manual_prediction
            else "Legitimate"
        )

        result_col3.metric(
            "Risk level",
            manual_risk
        )

        if manual_prediction:

            st.error(
                "This transaction crossed the current fraud threshold."
            )

        else:

            st.success(
                "This transaction did not cross the current fraud threshold."
            )

        st.caption(
            "This is a model estimate and must not be treated "
            "as a confirmed outcome."
        )

    except Exception as exc:

        st.error(
            f"Manual transaction analysis failed: {exc}"
        )


# ==========================================================
# EMPTY STATE
# ==========================================================

if uploaded_file is None:

    st.info(
        "Upload a transaction CSV above to activate "
        "the analytics dashboard."
    )

    st.markdown(
        """
        **Available platform features**

        - CSV validation and transaction analysis
        - Adjustable fraud threshold and fraud alerts
        - Risk analytics and transaction explorer
        - Manual transaction scoring
        - Model performance display
        - Downloadable prediction and summary reports
        - SHAP explainability
        - Advanced model drift monitoring
        """
    )


# ==========================================================
# FOOTER
# ==========================================================

st.caption(
    "SentinelGuard | Banking Fraud Intelligence Platform | "
    "Prototype for decision support; not a production banking control system."
)
