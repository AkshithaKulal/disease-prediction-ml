"""
app.py - Main Streamlit application for Disease Prediction System.

Sections:
  🏠 Home          — Project overview
  📂 Dataset        — Upload, preview, statistics, missing values
  📊 EDA            — Interactive visualizations
  🤖 Model Training — Train, compare, download models
  🔮 Prediction     — Single patient & batch predictions
  🧠 Explainable AI — SHAP plots
"""

import io
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

warnings.filterwarnings("ignore")

# ── Local modules ────────────────────────────────────────────────────────────
import sys
sys.path.insert(0, str(Path(__file__).parent))

from src.preprocessing import run_preprocessing_pipeline
from src.train import train_all_models, save_best_model, MODEL_CONFIGS
from src.predict import predict_single, predict_batch, load_artefacts
from src.evaluation import build_comparison_table
from src.visualization import (
    plot_missing_values,
    plot_correlation_heatmap,
    plot_class_distribution,
    plot_feature_distributions,
    plot_box_plots,
    plot_outlier_detection,
    plot_confusion_matrix,
    plot_roc_curve,
    plot_model_comparison,
    plot_feature_importance,
)
from src.utils import (
    SUPPORTED_DISEASES,
    DATASET_TARGET_MAP,
    DATASET_LABEL_MAP,
    MODELS_DIR,
    get_risk_level,
    get_logger,
)

logger = get_logger("app")

# ─────────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="Disease Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────

def inject_css() -> None:
    st.markdown(
        """
        <style>
        /* ── General ── */
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

        /* ── Metric cards ── */
        .metric-card {
            background: linear-gradient(135deg, #1e3a5f, #0d6efd);
            border-radius: 12px;
            padding: 1.1rem 1.4rem;
            color: white;
            text-align: center;
            margin-bottom: 0.8rem;
            box-shadow: 0 4px 14px rgba(13,110,253,.35);
        }
        .metric-card h2 { margin: 0; font-size: 2rem; font-weight: 700; }
        .metric-card p  { margin: 0; font-size: 0.85rem; opacity: .85; }

        /* ── Risk badge ── */
        .risk-low    { background:#198754; color:#fff; padding:.35rem .9rem;
                       border-radius:20px; font-weight:700; font-size:.95rem; }
        .risk-medium { background:#ffc107; color:#212529; padding:.35rem .9rem;
                       border-radius:20px; font-weight:700; font-size:.95rem; }
        .risk-high   { background:#dc3545; color:#fff; padding:.35rem .9rem;
                       border-radius:20px; font-weight:700; font-size:.95rem; }

        /* ── Section headers ── */
        .section-header {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0d6efd;
            border-bottom: 2px solid #0d6efd;
            padding-bottom: .4rem;
            margin-bottom: 1rem;
        }

        /* ── Streamlit button ── */
        div.stButton > button {
            border-radius: 8px;
            font-weight: 600;
            padding: .45rem 1.2rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

inject_css()

# ─────────────────────────────────────────────
# Session state helpers
# ─────────────────────────────────────────────

def _init_state() -> None:
    defaults = {
        "pipeline_data": None,
        "training_results": None,
        "disease_name": None,
        "dataset_filename": None,
        "theme": "Light",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────

def render_sidebar() -> str:
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/stethoscope.png", width=72)
        st.title("🩺 Disease Predictor")
        st.caption("ML-powered clinical decision support")
        st.divider()

        page = st.radio(
            "Navigate",
            ["🏠 Home", "📂 Dataset", "📊 EDA",
             "🤖 Model Training", "🔮 Prediction", "🧠 Explainable AI"],
            label_visibility="collapsed",
        )

        st.divider()
        st.session_state["theme"] = st.selectbox(
            "Theme", ["Light", "Dark"], index=0
        )

        st.divider()
        if st.session_state["pipeline_data"]:
            st.success(f"✅ Dataset: {st.session_state['disease_name']}")
        else:
            st.info("No dataset loaded yet.")

        if st.session_state["training_results"]:
            best = st.session_state["training_results"][0]
            st.success(
                f"🏆 Best model: **{best['name']}**\n"
                f"ROC-AUC: `{best['metrics']['roc_auc']:.4f}`"
            )
    return page

# ─────────────────────────────────────────────
# Page: Home
# ─────────────────────────────────────────────

def page_home() -> None:
    st.markdown('<p class="section-header">🏠 Disease Prediction from Medical Data</p>',
                unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])

    with col1:
        st.markdown("""
        ### 🎯 Objective
        An intelligent system that predicts whether a patient is likely to have a disease
        using structured medical data — helping healthcare professionals make faster,
        more accurate preliminary diagnoses.

        ### 🦠 Supported Diseases
        | Disease | Dataset | Algorithm |
        |---------|---------|-----------|
        | ❤️ Heart Disease | UCI Heart Disease | LR · SVM · RF · XGBoost |
        | 🩸 Diabetes | Pima Indians Diabetes | LR · SVM · RF · XGBoost |
        | 🎗️ Breast Cancer | Wisconsin Breast Cancer | LR · SVM · RF · XGBoost |

        ### ⚙️ Workflow
        1. **Upload** your dataset (CSV)
        2. **Explore** data with interactive EDA
        3. **Train** & compare ML models
        4. **Predict** disease for new patients
        5. **Explain** predictions with SHAP
        """)

    with col2:
        st.markdown("""
        ### 📐 Tech Stack
        - **Python 3.11+**
        - **Scikit-learn / XGBoost**
        - **SHAP** for Explainable AI
        - **Streamlit** frontend
        - **Plotly** visualizations

        ### 📏 Evaluation
        - Accuracy · Precision · Recall
        - F1 Score · ROC-AUC
        - Confusion Matrix
        - Cross-Validation
        """)

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    for col, (label, val) in zip(
        [c1, c2, c3, c4],
        [("Diseases", "3"), ("Algorithms", "4"), ("Metrics", "7"), ("SHAP Plots", "4")],
    ):
        with col:
            st.markdown(
                f'<div class="metric-card"><h2>{val}</h2><p>{label}</p></div>',
                unsafe_allow_html=True,
            )

# ─────────────────────────────────────────────
# Page: Dataset
# ─────────────────────────────────────────────

def page_dataset() -> None:
    st.markdown('<p class="section-header">📂 Dataset</p>', unsafe_allow_html=True)

    # ── Disease selector ─────────────────────
    disease = st.selectbox("Select Disease", list(SUPPORTED_DISEASES.keys()))
    filename = SUPPORTED_DISEASES[disease]
    dataset_path = Path("datasets") / filename

    # ── Upload or use bundled ────────────────
    uploaded = st.file_uploader(
        "Upload a custom CSV (or use the bundled dataset below)",
        type=["csv"],
    )

    source = None
    if uploaded is not None:
        source = uploaded
        fname = uploaded.name
    elif dataset_path.exists():
        source = str(dataset_path)
        fname = filename
    else:
        st.warning(
            f"Bundled dataset `{filename}` not found in `datasets/`. "
            "Please upload a CSV file."
        )
        return

    if st.button("⚡ Load & Preprocess Dataset", type="primary"):
        with st.spinner("Loading and preprocessing …"):
            try:
                pipeline = run_preprocessing_pipeline(source, fname)
                st.session_state["pipeline_data"] = pipeline
                st.session_state["disease_name"] = disease
                st.session_state["dataset_filename"] = fname
                st.session_state["training_results"] = None  # reset on new dataset
                st.success("✅ Dataset loaded and preprocessed successfully!")
            except Exception as exc:
                st.error(f"❌ Preprocessing failed: {exc}")
                logger.exception("Preprocessing error")
                return

    # ── Display if loaded ────────────────────
    data = st.session_state.get("pipeline_data")
    if data is None:
        st.info("Load a dataset to see statistics and previews.")
        return

    df_raw = data["df_raw"]
    df_clean = data["df_clean"]

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📋 Preview", "📈 Statistics", "🔍 Missing Values", "ℹ️ Info"]
    )

    with tab1:
        st.write(f"**Shape:** {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")
        st.dataframe(df_raw.head(100), use_container_width=True)

    with tab2:
        st.write("**Statistical Summary (cleaned dataset)**")
        st.dataframe(df_clean.describe().T.round(3), use_container_width=True)

    with tab3:
        missing_counts = df_raw.isnull().sum()
        missing_pct = (missing_counts / len(df_raw) * 100).round(2)
        mv_df = pd.DataFrame({
            "Missing Count": missing_counts,
            "Missing %": missing_pct,
        }).query("`Missing Count` > 0")
        if mv_df.empty:
            st.success("✅ No missing values found in the dataset.")
        else:
            st.dataframe(mv_df, use_container_width=True)
            st.plotly_chart(plot_missing_values(df_raw), use_container_width=True)

    with tab4:
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Rows", df_raw.shape[0])
        col2.metric("Total Columns", df_raw.shape[1])
        col3.metric("Numeric Cols", int(df_raw.select_dtypes(include=np.number).shape[1]))
        st.write("**Column Data Types**")
        dtype_df = pd.DataFrame(df_raw.dtypes, columns=["dtype"]).astype(str)
        st.dataframe(dtype_df, use_container_width=True)

# ─────────────────────────────────────────────
# Page: EDA
# ─────────────────────────────────────────────

def page_eda() -> None:
    st.markdown('<p class="section-header">📊 Exploratory Data Analysis</p>',
                unsafe_allow_html=True)

    data = st.session_state.get("pipeline_data")
    if data is None:
        st.warning("Please load a dataset first (📂 Dataset tab).")
        return

    df = data["df_clean"]
    target_col = data["target_col"]

    tabs = st.tabs([
        "🗺️ Correlation", "📉 Distributions", "📦 Box Plots",
        "🎯 Class Balance", "🔴 Outliers",
    ])

    with tabs[0]:
        st.plotly_chart(plot_correlation_heatmap(df), use_container_width=True)

    with tabs[1]:
        st.plotly_chart(
            plot_feature_distributions(df, target_col), use_container_width=True
        )

    with tabs[2]:
        st.plotly_chart(plot_box_plots(df, target_col), use_container_width=True)

    with tabs[3]:
        col1, col2 = st.columns([1, 2])
        with col1:
            counts = df[target_col].value_counts()
            st.dataframe(counts.rename("Count"), use_container_width=True)
        with col2:
            st.plotly_chart(
                plot_class_distribution(df, target_col), use_container_width=True
            )

    with tabs[4]:
        st.plotly_chart(plot_outlier_detection(df, target_col), use_container_width=True)

# ─────────────────────────────────────────────
# Page: Model Training
# ─────────────────────────────────────────────

def page_training() -> None:
    st.markdown('<p class="section-header">🤖 Model Training</p>',
                unsafe_allow_html=True)

    data = st.session_state.get("pipeline_data")
    if data is None:
        st.warning("Please load a dataset first (📂 Dataset tab).")
        return

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Training Configuration")
        selected_models = st.multiselect(
            "Algorithms to train",
            list(MODEL_CONFIGS.keys()),
            default=list(MODEL_CONFIGS.keys()),
        )
        n_iter = st.slider("RandomizedSearch iterations", 5, 30, 10)
        cv_folds = st.slider("Cross-validation folds", 3, 10, 5)

        train_btn = st.button("🚀 Train Models", type="primary",
                              disabled=not selected_models)

    with col2:
        if train_btn:
            progress_bar = st.progress(0)
            status_text = st.empty()

            def progress_cb(current, total, name):
                if total > 0:
                    progress_bar.progress(int(current / total * 100))
                status_text.text(f"Training: {name} …")

            with st.spinner("Training in progress …"):
                try:
                    results = train_all_models(
                        data["X_train"], data["y_train"],
                        data["X_test"], data["y_test"],
                        selected_models=selected_models,
                        n_iter=n_iter,
                        cv=cv_folds,
                        progress_callback=progress_cb,
                    )
                    st.session_state["training_results"] = results
                    # Auto-save best model
                    save_best_model(
                        results, data["scaler"],
                        st.session_state["disease_name"],
                    )
                    progress_bar.progress(100)
                    status_text.text("✅ Training complete!")
                    st.success(f"🏆 Best model: **{results[0]['name']}** "
                               f"(ROC-AUC: {results[0]['metrics']['roc_auc']:.4f})")
                except Exception as exc:
                    st.error(f"Training failed: {exc}")
                    logger.exception("Training error")

    # ── Results ──────────────────────────────
    results = st.session_state.get("training_results")
    if not results:
        return

    st.divider()
    st.subheader("📊 Comparison Table")
    comp_df = build_comparison_table(results)
    st.dataframe(
        comp_df.style.highlight_max(axis=0, color="#d4edda").format("{:.4f}"),
        use_container_width=True,
    )
    st.plotly_chart(plot_model_comparison(comp_df), use_container_width=True)

    st.subheader("🔍 Per-model Details")
    model_sel = st.selectbox("Select model", [r["name"] for r in results])
    selected = next(r for r in results if r["name"] == model_sel)
    m = selected["metrics"]

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, (label, val) in zip(
        [c1, c2, c3, c4, c5],
        [("Accuracy", m["accuracy"]), ("Precision", m["precision"]),
         ("Recall", m["recall"]), ("F1", m["f1"]), ("ROC-AUC", m["roc_auc"])],
    ):
        with col:
            st.markdown(
                f'<div class="metric-card"><h2>{val:.3f}</h2><p>{label}</p></div>',
                unsafe_allow_html=True,
            )

    col_cm, col_roc = st.columns(2)
    with col_cm:
        st.plotly_chart(
            plot_confusion_matrix(m["confusion_matrix"]),
            use_container_width=True,
        )
    with col_roc:
        st.plotly_chart(
            plot_roc_curve(data["y_test"], m["y_prob"]),
            use_container_width=True,
        )

    st.write("**Classification Report**")
    st.code(m["classification_report"])

    if m["cv_scores"].size:
        st.write(
            f"**Cross-Validation Accuracy:** "
            f"{m['cv_mean']:.4f} ± {m['cv_std']:.4f}"
        )

    # ── Download best model ──────────────────
    st.divider()
    best = results[0]
    best_bytes = pickle.dumps(best["model"])
    st.download_button(
        "⬇️ Download Best Model (.pkl)",
        data=best_bytes,
        file_name=f"{st.session_state['disease_name'].lower().replace(' ', '_')}_model.pkl",
        mime="application/octet-stream",
    )

# ─────────────────────────────────────────────
# Disease-specific input field definitions
# ─────────────────────────────────────────────

DISEASE_INPUT_FIELDS: dict[str, list[dict]] = {
    "Heart Disease": [
        {"key": "age",      "label": "Age",              "min": 1,   "max": 120, "default": 50},
        {"key": "sex",      "label": "Sex (0=F, 1=M)",   "min": 0,   "max": 1,   "default": 1},
        {"key": "cp",       "label": "Chest Pain (0-3)", "min": 0,   "max": 3,   "default": 0},
        {"key": "trestbps", "label": "Resting BP",       "min": 80,  "max": 200, "default": 120},
        {"key": "chol",     "label": "Cholesterol",      "min": 100, "max": 600, "default": 200},
        {"key": "fbs",      "label": "Fasting BS > 120", "min": 0,   "max": 1,   "default": 0},
        {"key": "restecg",  "label": "Rest ECG (0-2)",   "min": 0,   "max": 2,   "default": 0},
        {"key": "thalach",  "label": "Max Heart Rate",   "min": 60,  "max": 220, "default": 150},
        {"key": "exang",    "label": "Exercise Angina",  "min": 0,   "max": 1,   "default": 0},
        {"key": "oldpeak",  "label": "ST Depression",    "min": 0.0, "max": 7.0, "default": 1.0, "float": True},
        {"key": "slope",    "label": "Slope (0-2)",      "min": 0,   "max": 2,   "default": 1},
        {"key": "ca",       "label": "Vessels (0-4)",    "min": 0,   "max": 4,   "default": 0},
        {"key": "thal",     "label": "Thal (0-3)",       "min": 0,   "max": 3,   "default": 2},
    ],
    "Diabetes": [
        {"key": "Pregnancies",              "label": "Pregnancies",         "min": 0,  "max": 20,  "default": 1},
        {"key": "Glucose",                  "label": "Glucose",             "min": 0,  "max": 300, "default": 120},
        {"key": "BloodPressure",            "label": "Blood Pressure",      "min": 0,  "max": 150, "default": 70},
        {"key": "SkinThickness",            "label": "Skin Thickness",      "min": 0,  "max": 100, "default": 20},
        {"key": "Insulin",                  "label": "Insulin",             "min": 0,  "max": 900, "default": 80},
        {"key": "BMI",                      "label": "BMI",                 "min": 0.0,"max": 70.0,"default": 25.0, "float": True},
        {"key": "DiabetesPedigreeFunction", "label": "Diabetes Pedigree",   "min": 0.0,"max": 3.0, "default": 0.5,  "float": True},
        {"key": "Age",                      "label": "Age",                 "min": 1,  "max": 120, "default": 35},
    ],
    "Breast Cancer": [
        {"key": "radius_mean",    "label": "Radius Mean",    "min": 0.0, "max": 30.0, "default": 14.0, "float": True},
        {"key": "texture_mean",   "label": "Texture Mean",   "min": 0.0, "max": 40.0, "default": 19.0, "float": True},
        {"key": "perimeter_mean", "label": "Perimeter Mean", "min": 0.0, "max": 200.0,"default": 92.0, "float": True},
        {"key": "area_mean",      "label": "Area Mean",      "min": 0.0, "max": 2600.0,"default": 655.0,"float": True},
        {"key": "smoothness_mean","label": "Smoothness Mean","min": 0.0, "max": 0.3,  "default": 0.096,"float": True},
        {"key": "compactness_mean","label":"Compactness Mean","min":0.0, "max": 0.4,  "default": 0.10, "float": True},
        {"key": "concavity_mean", "label": "Concavity Mean", "min": 0.0, "max": 0.5,  "default": 0.09, "float": True},
        {"key": "concave points_mean","label":"Concave Pts Mean","min":0.0,"max":0.25,"default":0.048,"float":True},
    ],
}

# ─────────────────────────────────────────────
# Page: Prediction
# ─────────────────────────────────────────────

def page_prediction() -> None:
    st.markdown('<p class="section-header">🔮 Disease Prediction</p>',
                unsafe_allow_html=True)

    data = st.session_state.get("pipeline_data")
    results = st.session_state.get("training_results")
    disease = st.session_state.get("disease_name", "Heart Disease")

    if data is None or results is None:
        st.warning("Please load a dataset and train models first.")
        return

    best_model = results[0]["model"]
    scaler = data["scaler"]
    feature_names = data["feature_names"]
    filename = st.session_state.get("dataset_filename", "")
    label_map = DATASET_LABEL_MAP.get(filename)

    tab_single, tab_batch = st.tabs(["👤 Single Patient", "📋 Batch Prediction"])

    # ── Single patient ───────────────────────
    with tab_single:
        st.subheader("Enter Patient Information")

        fields = DISEASE_INPUT_FIELDS.get(disease, [])
        # Fall back to generic numeric inputs for all feature columns
        if not fields:
            fields = [
                {"key": f, "label": f, "min": -1e9, "max": 1e9,
                 "default": 0.0, "float": True}
                for f in feature_names
            ]

        # Show only fields that match training features
        valid_fields = [f for f in fields if f["key"] in feature_names]
        # For any training feature not in the predefined list, add a generic input
        covered = {f["key"] for f in valid_fields}
        for feat in feature_names:
            if feat not in covered:
                valid_fields.append({
                    "key": feat, "label": feat,
                    "min": -1e9, "max": 1e9, "default": 0.0, "float": True,
                })

        n_cols = 3
        feature_values: dict[str, float] = {}
        cols = st.columns(n_cols)
        for i, field in enumerate(valid_fields):
            with cols[i % n_cols]:
                if field.get("float"):
                    val = st.number_input(
                        field["label"],
                        min_value=float(field["min"]),
                        max_value=float(field["max"]),
                        value=float(field["default"]),
                        step=0.01,
                        key=f"pred_{field['key']}",
                    )
                else:
                    val = st.number_input(
                        field["label"],
                        min_value=int(field["min"]),
                        max_value=int(field["max"]),
                        value=int(field["default"]),
                        step=1,
                        key=f"pred_{field['key']}",
                    )
                feature_values[field["key"]] = float(val)

        if st.button("🔮 Predict", type="primary"):
            try:
                result = predict_single(
                    best_model, scaler, feature_values, feature_names, label_map
                )
                st.divider()
                risk = result["risk_level"]
                risk_cls = f"risk-{risk.lower()}"

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown(
                        f'<div class="metric-card"><h2>{result["predicted_label"]}</h2>'
                        f'<p>Predicted Condition</p></div>',
                        unsafe_allow_html=True,
                    )
                with c2:
                    st.markdown(
                        f'<div class="metric-card"><h2>{result["probability"]:.1%}</h2>'
                        f'<p>Probability</p></div>',
                        unsafe_allow_html=True,
                    )
                with c3:
                    st.markdown(
                        f'<div class="metric-card">'
                        f'<h2><span class="{risk_cls}">{risk}</span></h2>'
                        f'<p>Risk Level</p></div>',
                        unsafe_allow_html=True,
                    )

                # Probability gauge
                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=result["probability"] * 100,
                    title={"text": "Disease Probability (%)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#0d6efd"},
                        "steps": [
                            {"range": [0, 35],  "color": "#d4edda"},
                            {"range": [35, 65], "color": "#fff3cd"},
                            {"range": [65, 100],"color": "#f8d7da"},
                        ],
                    },
                ))
                st.plotly_chart(fig, use_container_width=True)

            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

    # ── Batch prediction ─────────────────────
    with tab_batch:
        st.subheader("Upload CSV for Batch Prediction")
        batch_file = st.file_uploader("Upload CSV", type=["csv"], key="batch_upload")
        if batch_file and st.button("▶️ Run Batch Prediction", type="primary"):
            try:
                df_batch = pd.read_csv(batch_file)
                df_result = predict_batch(
                    best_model, scaler, df_batch, feature_names, label_map
                )
                st.success(f"✅ {len(df_result)} predictions complete.")
                st.dataframe(df_result, use_container_width=True)

                csv_bytes = df_result.to_csv(index=False).encode()
                st.download_button(
                    "⬇️ Download Predictions CSV",
                    data=csv_bytes,
                    file_name="batch_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Batch prediction failed: {exc}")

# ─────────────────────────────────────────────
# Page: Explainable AI (SHAP)
# ─────────────────────────────────────────────

def page_explainability() -> None:
    st.markdown('<p class="section-header">🧠 Explainable AI — SHAP</p>',
                unsafe_allow_html=True)

    data = st.session_state.get("pipeline_data")
    results = st.session_state.get("training_results")

    if data is None or results is None:
        st.warning("Please load a dataset and train models first.")
        return

    try:
        import shap
        import matplotlib.pyplot as plt
    except ImportError:
        st.error("SHAP is not installed. Run: pip install shap")
        return

    model_name = st.selectbox("Select Model for SHAP", [r["name"] for r in results])
    selected = next(r for r in results if r["name"] == model_name)
    model = selected["model"]

    X_test = data["X_test"]
    feature_names = data["feature_names"]

    # Sample to keep computation fast
    max_samples = min(100, len(X_test))
    X_sample = X_test[:max_samples]

    if st.button("🔍 Generate SHAP Explanations", type="primary"):
        with st.spinner("Computing SHAP values …"):
            try:
                # Choose appropriate explainer
                if hasattr(model, "predict_proba") and hasattr(model, "feature_importances_"):
                    explainer = shap.TreeExplainer(model)
                    shap_values = explainer.shap_values(X_sample)
                    # For binary classification tree models shap_values is a list
                    if isinstance(shap_values, list):
                        sv = shap_values[1]
                    else:
                        sv = shap_values
                else:
                    explainer = shap.KernelExplainer(
                        model.predict_proba if hasattr(model, "predict_proba")
                        else model.predict,
                        shap.sample(X_sample, 30),
                    )
                    shap_values_obj = explainer.shap_values(X_sample[:30])
                    if isinstance(shap_values_obj, list):
                        sv = shap_values_obj[1]
                        X_sample = X_sample[:30]
                    else:
                        sv = shap_values_obj
                        X_sample = X_sample[:30]

                tab1, tab2, tab3 = st.tabs(
                    ["📊 Summary Plot", "💧 Waterfall", "🏋️ Feature Importance"]
                )

                with tab1:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    shap.summary_plot(sv, X_sample,
                                      feature_names=feature_names,
                                      show=False)
                    st.pyplot(fig)
                    plt.clf()

                with tab2:
                    idx = st.slider("Sample index", 0, len(X_sample) - 1, 0)
                    fig2, ax2 = plt.subplots(figsize=(10, 5))
                    shap.waterfall_plot(
                        shap.Explanation(
                            values=sv[idx],
                            base_values=explainer.expected_value
                                if not isinstance(explainer.expected_value, list)
                                else explainer.expected_value[1],
                            data=X_sample[idx],
                            feature_names=feature_names,
                        ),
                        show=False,
                    )
                    st.pyplot(fig2)
                    plt.clf()

                with tab3:
                    fig3, ax3 = plt.subplots(figsize=(10, 6))
                    shap.summary_plot(sv, X_sample,
                                      feature_names=feature_names,
                                      plot_type="bar",
                                      show=False)
                    st.pyplot(fig3)
                    plt.clf()

            except Exception as exc:
                st.error(f"SHAP computation failed: {exc}")
                logger.exception("SHAP error")

# ─────────────────────────────────────────────
# Router
# ─────────────────────────────────────────────

def main() -> None:
    page = render_sidebar()

    if page == "🏠 Home":
        page_home()
    elif page == "📂 Dataset":
        page_dataset()
    elif page == "📊 EDA":
        page_eda()
    elif page == "🤖 Model Training":
        page_training()
    elif page == "🔮 Prediction":
        page_prediction()
    elif page == "🧠 Explainable AI":
        page_explainability()


if __name__ == "__main__":
    main()
