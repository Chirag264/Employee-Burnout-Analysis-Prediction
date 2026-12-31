"""Employee Burnout Prediction System — Streamlit Web Application.

Loads the exact trained Scikit-learn pipeline saved by
Employee_Burnout_Analysis.ipynb (burnout_model.joblib).
No retraining and no duplicated preprocessing inside Streamlit.
"""

import json
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

# -----------------------------------------------------------------------------
# Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Employee Burnout Prediction System",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean professional styling (consistent blue/teal theme)
st.markdown(
    """
    <style>
    .app-title {
        font-size: 2.05rem;
        font-weight: 700;
        color: #1A4E8A;
        margin-bottom: 0.15rem;
    }
    .app-subtitle {
        font-size: 1.0rem;
        color: #44546A;
        margin-bottom: 1.1rem;
    }
    .kpi-card {
        background-color: #F4F7FA;
        border: 1px solid #DCE4EE;
        border-top: 4px solid #29A399;
        border-radius: 8px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.75rem;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #1A4E8A;
        margin-top: 0.15rem;
    }
    .disclaimer-box {
        background-color: #FDF4EA;
        border-left: 5px solid #E67E22;
        border-radius: 6px;
        padding: 0.85rem 1.05rem;
        color: #334155;
        font-size: 0.92rem;
        margin-top: 1.0rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Required ethical disclaimer (verbatim)
ETHICAL_DISCLAIMER = (
    "This tool provides an estimated Burn Rate based on historical dataset patterns. "
    "It is not a medical diagnosis and cannot determine an employee's actual mental health condition. "
    "Predictions should only support employee well-being and must never be used to punish, "
    "discriminate against or rank employees."
)

# Project paths (relative to this folder)
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "Workforce_Wellness_Analytics.xlsx"
MODEL_PATH = BASE_DIR / "burnout_model.joblib"
RESULTS_DIR = BASE_DIR / "outputs" / "model_results"
CHARTS_DIR = BASE_DIR / "outputs" / "charts"

METRICS_PATH = RESULTS_DIR / "final_test_metrics.json"
CV_PATH = RESULTS_DIR / "cv_model_comparison.csv"
TUNING_PATH = RESULTS_DIR / "tuning_comparison.csv"
IMP_PATH = RESULTS_DIR / "feature_importance.csv"


# -----------------------------------------------------------------------------
# Cached loaders
# -----------------------------------------------------------------------------
@st.cache_resource
def load_model():
    """Load the saved preprocessing + ML pipeline once."""
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    """Load actual evaluation metrics written by the notebook."""
    if not METRICS_PATH.exists():
        return None
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_dataset():
    """Load the original Excel dataset for the Dataset Overview page."""
    if not DATA_PATH.exists():
        return None
    return pd.read_excel(DATA_PATH)


model = load_model()
metadata = load_metadata()

# -----------------------------------------------------------------------------
# Sidebar Navigation (5 simple pages)
# -----------------------------------------------------------------------------
st.sidebar.markdown("## Employee Burnout System")
page = st.sidebar.radio(
    "Select a page:",
    [
        "Home Dashboard",
        "Predict Burn Rate",
        "Dataset Overview",
        "Model Performance",
        "About Project",
    ],
)

st.sidebar.markdown("---")
st.sidebar.caption("VOIS for Tech – AICTE Internship")
st.sidebar.caption("Edunet Foundation | AI & ML")
if model is not None:
    st.sidebar.success("Saved model loaded: burnout_model.joblib")
else:
    st.sidebar.error("Missing: burnout_model.joblib")


# =============================================================================
# 1. HOME DASHBOARD
# =============================================================================
if page == "Home Dashboard":
    st.markdown(
        '<div class="app-title">Employee Burnout Prediction System</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="app-subtitle">'
        'Employee Burnout Analysis and Prediction Using Machine Learning '
        '| VOIS for Tech – AICTE AI/ML Internship'
        '</div>',
        unsafe_allow_html=True,
    )

    if metadata is None:
        st.warning(
            "Model metadata file (`outputs/model_results/final_test_metrics.json`) was not found. "
            "Run `Employee_Burnout_Analysis.ipynb` from top to bottom to generate it."
        )
    else:
        final_test = metadata["final_test"]

        st.markdown("### Project Snapshot")
        row1_c1, row1_c2, row1_c3, row1_c4 = st.columns(4)
        with row1_c1:
            st.markdown(
                '<div class="kpi-card"><div class="kpi-label">Dataset Records</div>'
                f'<div class="kpi-value">{metadata["raw_rows"]:,}</div></div>',
                unsafe_allow_html=True,
            )
        with row1_c2:
            st.markdown(
                '<div class="kpi-card"><div class="kpi-label">Input Features</div>'
                f'<div class="kpi-value">{metadata["feature_count"]}</div></div>',
                unsafe_allow_html=True,
            )
        with row1_c3:
            st.markdown(
                '<div class="kpi-card"><div class="kpi-label">Target Variable</div>'
                f'<div class="kpi-value" style="font-size:1.3rem;">{metadata["target_name"]}</div></div>',
                unsafe_allow_html=True,
            )
        with row1_c4:
            st.markdown(
                '<div class="kpi-card"><div class="kpi-label">Selected Model</div>'
                f'<div class="kpi-value" style="font-size:1.05rem;">{metadata["model_name"]}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown("### Final Untouched Test Set Performance")
        row2_c1, row2_c2, row2_c3, row2_c4 = st.columns(4)
        with row2_c1:
            st.markdown(
                '<div class="kpi-card"><div class="kpi-label">Final Test MAE</div>'
                f'<div class="kpi-value">{final_test["mae"]:.4f}</div></div>',
                unsafe_allow_html=True,
            )
        with row2_c2:
            st.markdown(
                '<div class="kpi-card"><div class="kpi-label">Final Test RMSE</div>'
                f'<div class="kpi-value">{final_test["rmse"]:.4f}</div></div>',
                unsafe_allow_html=True,
            )
        with row2_c3:
            st.markdown(
                '<div class="kpi-card"><div class="kpi-label">Final Test R²</div>'
                f'<div class="kpi-value">{final_test["r2"]:.4f}</div></div>',
                unsafe_allow_html=True,
            )
        with row2_c4:
            st.markdown(
                '<div class="kpi-card"><div class="kpi-label">Test Rows Evaluated</div>'
                f'<div class="kpi-value">{metadata["test_rows"]:,}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### Application Sections")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("**Predict Burn Rate**\n\nEnter 6 employee inputs and get an instant estimated Burn Rate between 0 and 1.")
    with c2:
        st.info("**Dataset Overview**\n\nInspect the actual Excel dataset size, missing values, and EDA charts.")
    with c3:
        st.info("**Model Performance**\n\nReview cross-validation tables, tuning results, and feature importance.")

    st.markdown(
        f'<div class="disclaimer-box"><strong>Ethical Disclaimer:</strong> {ETHICAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


# =============================================================================
# 2. PREDICT BURN RATE
# =============================================================================
elif page == "Predict Burn Rate":
    st.markdown('<div class="app-title">Predict Burn Rate</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">'
        'Fill in the workplace details below and click <b>PREDICT BURN RATE</b>.'
        '</div>',
        unsafe_allow_html=True,
    )

    if model is None:
        st.error(
            "Saved model file `burnout_model.joblib` was not found. "
            "Please open and run `Employee_Burnout_Analysis.ipynb` from top to bottom first."
        )
        st.stop()

    dataset_mean = 0.452
    if metadata is not None:
        dataset_mean = float(metadata["dataset_mean_burn_rate"])

    # Clean input form — prediction only runs after button click
    with st.form("burn_rate_form"):
        col_left, col_right = st.columns(2)
        with col_left:
            gender = st.selectbox("Gender", ["Female", "Male"])
            company_type = st.selectbox("Company Type", ["Service", "Product"])
            wfh_setup = st.selectbox("WFH Setup Available", ["Yes", "No"])
        with col_right:
            designation = st.slider("Designation (0 = Junior, 5 = Most Senior)", 0, 5, 2, 1)
            resource_allocation = st.slider("Resource Allocation (1 = Light, 10 = Heavy)", 1, 10, 4, 1)
            mental_fatigue = st.slider("Mental Fatigue Score (0.0 = Lowest, 10.0 = Highest)", 0.0, 10.0, 5.5, 0.1)

        submitted = st.form_submit_button("PREDICT BURN RATE", type="primary")

    if submitted:
        # Validate exact dataset bounds
        if not (0 <= designation <= 5 and 1 <= resource_allocation <= 10 and 0.0 <= mental_fatigue <= 10.0):
            st.error("Input values must stay within valid dataset bounds.")
            st.stop()

        # Build DataFrame with exact column names & order used in notebook training
        input_row = pd.DataFrame([
            {
                "Gender": gender,
                "Company Type": company_type,
                "WFH Setup Available": wfh_setup,
                "Designation": int(designation),
                "Resource Allocation": float(resource_allocation),
                "Mental Fatigue Score": float(mental_fatigue),
            }
        ])

        try:
            raw_prediction = float(model.predict(input_row)[0])
            was_clipped = raw_prediction < 0.0 or raw_prediction > 1.0
            predicted_burn_rate = float(np.clip(raw_prediction, 0.0, 1.0))

            # Store optional session-only prediction history (never written to disk)
            if "prediction_history" not in st.session_state:
                st.session_state["prediction_history"] = []
            st.session_state["prediction_history"].append({
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Gender": gender,
                "Company": company_type,
                "WFH": wfh_setup,
                "Designation": int(designation),
                "Resource Alloc.": int(resource_allocation),
                "Mental Fatigue": round(float(mental_fatigue), 1),
                "Estimated Burn Rate": round(predicted_burn_rate, 3),
            })

            st.markdown("---")
            st.markdown("### Estimated Result")

            col_m1, col_m2 = st.columns([1.0, 1.4])
            with col_m1:
                st.metric(
                    label="Estimated Burn Rate (0 to 1)",
                    value=f"{predicted_burn_rate:.3f}",
                    delta=f"{predicted_burn_rate - dataset_mean:+.3f} vs dataset average ({dataset_mean:.3f})",
                    delta_color="inverse",
                )
                if was_clipped:
                    st.caption(
                        f"Note: Raw model output was {raw_prediction:.4f} and was bounded to "
                        "the valid Burn Rate range [0.000, 1.000]."
                    )
                else:
                    st.caption("Position on 0.0 to 1.0 scale (raw output within valid range):")
                st.progress(predicted_burn_rate)

                # Simple, non-medical interpretation (no medical/safety labels)
                if predicted_burn_rate < 0.35:
                    st.write(
                        "**Interpretation:** This estimated score sits in the **lower portion** "
                        "of the historical dataset (below the average). Supporting steady, balanced "
                        "workloads remains good practice."
                    )
                elif predicted_burn_rate < 0.60:
                    st.write(
                        "**Interpretation:** This estimated score sits near the **middle range** "
                        "of the historical dataset. A supportive check-in on workload and recovery "
                        "time may be useful."
                    )
                else:
                    st.write(
                        "**Interpretation:** This estimated score sits in the **upper portion** "
                        "of the historical dataset (above most historical records). Organizations "
                        "may consider supportive steps such as reviewing workload or offering flexible work options."
                    )

            with col_m2:
                fig, ax = plt.subplots(figsize=(6.2, 2.7))
                ax.barh(
                    ["Dataset Average", "Estimated Score"],
                    [dataset_mean, predicted_burn_rate],
                    color=["#94A3B8", "#1A4E8A"],
                    height=0.50,
                )
                ax.set_xlim(0.0, 1.08)
                ax.set_xlabel("Burn Rate Scale (0 to 1)")
                ax.set_title("Estimated Burn Rate Compared With Dataset Average")
                ax.text(dataset_mean + 0.02, 0, f"{dataset_mean:.3f}", va="center", fontweight="bold", color="#334155")
                ax.text(min(predicted_burn_rate + 0.02, 0.94), 1, f"{predicted_burn_rate:.3f}", va="center", fontweight="bold", color="#1A4E8A")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)

            # Clear explanation of key factors for non-technical users
            st.markdown("#### Key Factors Influencing Predictions")
            st.write(
                "- **Mental Fatigue Score** *(strongest factor)*: Higher fatigue scores strongly correspond to higher estimated Burn Rate.\n"
                "- **Resource Allocation** *(second strongest)*: Heavier assigned workloads (levels 7–10) generally align with higher estimates.\n"
                "- **Designation & WFH Setup**: Seniority levels and whether a WFH setup is available add helpful context.\n"
                "- **Gender & Company Type**: Contribute very little directly once workload, fatigue, seniority, and WFH are considered."
            )

            with st.expander("View Submitted Feature Values"):
                st.dataframe(input_row, hide_index=True)

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    # Optional session-based prediction history (kept only in browser session memory)
    history = st.session_state.get("prediction_history", [])
    if history:
        with st.expander(f"Session Prediction History ({len(history)} run(s))"):
            st.dataframe(pd.DataFrame(history), hide_index=True)
            if st.button("Clear Session History"):
                st.session_state["prediction_history"] = []
                st.rerun()

    st.markdown(
        f'<div class="disclaimer-box"><strong>Ethical Disclaimer:</strong> {ETHICAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


# =============================================================================
# 3. DATASET OVERVIEW
# =============================================================================
elif page == "Dataset Overview":
    st.markdown('<div class="app-title">Dataset Overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">Actual data from dataset/Workforce_Wellness_Analytics.xlsx</div>',
        unsafe_allow_html=True,
    )

    df = load_dataset()
    if df is None:
        st.error("Dataset file `dataset/Workforce_Wellness_Analytics.xlsx` was not found.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Rows", f"{len(df):,}")
    c2.metric("Total Columns", f"{df.shape[1]}")
    c3.metric("Duplicate Rows", f"{int(df.duplicated().sum())}")
    c4.metric("Valid Burn Rate Rows", f"{int(df['Burn Rate'].notna().sum()):,}")

    st.markdown("### Sample Records (First 10 Rows)")
    st.dataframe(df.head(10), hide_index=True)

    st.markdown("### Missing Values Summary")
    missing_df = pd.DataFrame({
        "Column": df.columns,
        "Missing Count": df.isnull().sum().values,
        "Missing Percent (%)": (df.isnull().mean() * 100).round(2).values,
    })
    st.dataframe(missing_df, hide_index=True)

    st.markdown("### Exploratory Charts")
    ch1, ch2 = st.columns(2)
    if (CHARTS_DIR / "02_burn_rate_distribution.png").exists():
        with ch1:
            st.image(str(CHARTS_DIR / "02_burn_rate_distribution.png"), caption="Burn Rate Distribution")
    if (CHARTS_DIR / "04_fatigue_vs_burn_rate.png").exists():
        with ch2:
            st.image(str(CHARTS_DIR / "04_fatigue_vs_burn_rate.png"), caption="Mental Fatigue Score vs Burn Rate")

    ch3, ch4 = st.columns(2)
    if (CHARTS_DIR / "05_resource_vs_burn_rate.png").exists():
        with ch3:
            st.image(str(CHARTS_DIR / "05_resource_vs_burn_rate.png"), caption="Resource Allocation vs Burn Rate")
    if (CHARTS_DIR / "06_correlation_heatmap.png").exists():
        with ch4:
            st.image(str(CHARTS_DIR / "06_correlation_heatmap.png"), caption="Correlation Heatmap")


# =============================================================================
# 4. MODEL PERFORMANCE
# =============================================================================
elif page == "Model Performance":
    st.markdown('<div class="app-title">Model Performance</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">Cross-validation, tuning, and untouched test evaluation results</div>',
        unsafe_allow_html=True,
    )

    if metadata is not None:
        ft = metadata["final_test"]
        comp = metadata["complete_inputs_test"]
        imp_sub = metadata["imputed_inputs_test"]

        st.markdown(f"**Selected Final Model:** `{metadata['model_name']}`")
        trained_sk = metadata.get("sklearn_version", "unknown")
        if trained_sk == sklearn.__version__:
            st.caption(f"Preprocessing: {metadata['imputation_method']} | scikit-learn {trained_sk} (matched)")
        else:
            st.warning(
                f"Version note: model was saved with scikit-learn {trained_sk}, "
                f"but runtime has {sklearn.__version__}."
            )

        clip_info = metadata.get("clipping_summary")
        if clip_info:
            st.caption(
                f"Test raw prediction range before clipping: [{clip_info['raw_min']:.4f}, {clip_info['raw_max']:.4f}] "
                f"(below 0: {clip_info['clipped_below_0']}, above 1: {clip_info['clipped_above_1']})."
            )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Final Test MAE", f"{ft['mae']:.4f}")
        c2.metric("Final Test RMSE", f"{ft['rmse']:.4f}")
        c3.metric("Final Test R²", f"{ft['r2']:.4f}")
        c4.metric("Baseline Test RMSE", f"{metadata['baseline_test_rmse']:.4f}")

        st.write(
            f"**Test Subset Breakdown:** Complete inputs (`n={comp['count']:,}`) → "
            f"MAE = `{comp['mae']:.4f}`, R² = `{comp['r2']:.4f}` | "
            f"Imputed inputs (`n={imp_sub['count']:,}`) → "
            f"MAE = `{imp_sub['mae']:.4f}`, R² = `{imp_sub['r2']:.4f}`"
        )

    if CV_PATH.exists():
        st.markdown("### 5-Fold Cross-Validation Comparison (Training Set)")
        st.dataframe(pd.read_csv(CV_PATH).round(4), hide_index=True)

    if TUNING_PATH.exists():
        st.markdown("### Hyperparameter Tuning Results (CV Only)")
        st.dataframe(pd.read_csv(TUNING_PATH).round(4), hide_index=True)

    c1, c2 = st.columns(2)
    if (CHARTS_DIR / "08_actual_vs_predicted.png").exists():
        with c1:
            st.image(str(CHARTS_DIR / "08_actual_vs_predicted.png"), caption="Actual vs Predicted (Test Set)")
    if (CHARTS_DIR / "10_feature_importance.png").exists():
        with c2:
            st.image(str(CHARTS_DIR / "10_feature_importance.png"), caption="Feature Importance")

    if IMP_PATH.exists():
        st.markdown("### Feature Importance Table")
        st.dataframe(pd.read_csv(IMP_PATH).round(4), hide_index=True)


# =============================================================================
# 5. ABOUT PROJECT
# =============================================================================
elif page == "About Project":
    st.markdown('<div class="app-title">About Project</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-subtitle">VOIS for Tech – AICTE Internship | Artificial Intelligence & Machine Learning</div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Student & Internship Details")
    info_df = pd.DataFrame([
        {"Field": "Project Title", "Details": "Employee Burnout Analysis and Prediction Using Machine Learning"},
        {"Field": "Student Name", "Details": "CHIRAGBHAI PRAVINBHAI UNAGAR"},
        {"Field": "Student ID", "Details": "STU57813c5f941fc1793420350"},
        {"Field": "Internship ID", "Details": "INTERNSHIP_17913747656ac635adf3591"},
        {"Field": "College", "Details": "Government Engineering College, Rajkot"},
        {"Field": "Organization", "Details": "Edunet Foundation"},
        {"Field": "Program", "Details": "VOIS for Tech – AICTE Internship (AI & ML)"},
        {"Field": "Duration", "Details": "11 November 2026 – 10 December 2026"},
    ])
    st.dataframe(info_df, hide_index=True)

    st.markdown("### Supportive Recommendations")
    st.markdown(
        "1. **Balance Workloads:** Monitor sustained heavy `Resource Allocation` (levels 7–10) and redistribute tasks fairly.\n"
        "2. **Flexible WFH Options:** Explore hybrid work and home-office support for employees without WFH setups.\n"
        "3. **Voluntary Fatigue Check-Ins:** Offer confidential pulse surveys, counseling (EAP), and recovery days.\n"
        "4. **Senior Role Support:** Provide delegation coaching and protected focus hours for higher designations."
    )

    st.markdown("### Technologies Used")
    st.write("Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Jupyter Notebook, Streamlit, VS Code, GitHub.")

    st.markdown(
        f'<div class="disclaimer-box"><strong>Ethical Disclaimer:</strong> {ETHICAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )
