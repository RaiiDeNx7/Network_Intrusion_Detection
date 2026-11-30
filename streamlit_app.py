"""Interactive CIC-IDS2017 network intrusion detection dashboard.

Place this file next to network_ids.joblib and (optionally) sample_flows.csv.
Run with: streamlit run streamlit_app_redesigned.py

Only load trusted joblib artifacts: joblib/pickle deserialization can execute code.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "network_ids.joblib"
SAMPLE_PATH = ROOT / "sample_flows.csv"

st.set_page_config(
    page_title="Sentinel | Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      :root { color-scheme: dark; }
      .stApp { background: #080e19; color: #e5eef9; }
      [data-testid="stSidebar"] { background: #0d1727; border-right: 1px solid #1c3049; }
      [data-testid="stHeader"] { background: rgba(8,14,25,0.8); }
      [data-testid="stMetric"] { background: #101e31; border: 1px solid #20364e;
          border-radius: 14px; padding: 16px 18px; }
      [data-testid="stMetricLabel"] { color: #9bb1c9; }
      div[data-testid="stMetricValue"] { color: #f2f7ff; }
      .block-container { max-width: 1480px; padding-top: 1.8rem; }
      h1, h2, h3 { letter-spacing: -0.025em; }
      h1 { font-size: 2.25rem !important; }
      .eyebrow { color: #4ddad3; font-size: .78rem; text-transform: uppercase;
                 font-weight: 800; letter-spacing: .18em; }
      .hero { border: 1px solid #25405b; border-radius: 20px;
              background: linear-gradient(112deg,#102943 0%,#0d1b30 60%,#111a32 100%);
              padding: 28px 32px; margin-bottom: 22px; }
      .hero h1 { margin: 7px 0 8px; }
      .hero p { color: #b4c7dd; font-size: 1rem; margin: 0; max-width: 800px; }
      .panel { background: #101e31; border: 1px solid #223850;
               border-radius: 15px; padding: 18px 22px; margin: 8px 0 18px; }
      .muted { color: #97abc3; font-size: .9rem; }
      .pill { display: inline-block; border: 1px solid #2d716d; color: #71e3d6;
              background: #113a40; border-radius: 99px; padding: 4px 10px;
              font-size: .78rem; font-weight: 750; }
      [data-testid="stFileUploader"] { border-radius: 12px; }
      .stButton button[kind="primary"] { background: #0b9eaa; border-color: #0b9eaa; }
      .stButton button[kind="primary"]:hover { background: #0e8997; border-color: #0e8997; }
      [data-testid="stTabs"] button { font-weight: 650; }
      hr { border-color: #21364e !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained model…")
def load_model(path: str, modified_ns: int):
    # Cache key changes if the artifact is replaced. Only load trusted files.
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def parse_csv(data: bytes) -> pd.DataFrame:
    return pd.read_csv(BytesIO(data), low_memory=False)


def build_inputs(rows: pd.DataFrame, required: list[str]) -> pd.DataFrame:
    if rows.empty:
        raise ValueError("The CSV contains no flow rows.")
    if rows.columns.duplicated().any():
        raise ValueError("The CSV contains duplicate column names.")
    missing = [c for c in required if c not in rows.columns]
    if missing:
        display = ", ".join(missing[:10])
        extra = f" (and {len(missing) - 10} more)" if len(missing) > 10 else ""
        raise ValueError(f"Missing {len(missing)} required feature(s): {display}{extra}")
    # Match the original Colab app: ordered numeric float32 features, +/-inf -> NaN.
    try:
        numeric = rows.loc[:, required].apply(pd.to_numeric, errors="raise")
        numeric = numeric.astype("float32").replace([np.inf, -np.inf], np.nan)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"At least one feature is not a valid numeric value: {exc}") from exc
    return numeric


def run_inference(pipeline, inputs: pd.DataFrame) -> pd.DataFrame:
    prediction = np.asarray(pipeline.predict(inputs))
    if prediction.ndim != 1 or len(prediction) != len(inputs):
        raise ValueError("The model returned predictions in an unexpected shape.")
    if not np.isin(prediction, [0, 1]).all():
        raise ValueError("The model must return 0 (Benign) or 1 (Suspicious).")
    out = pd.DataFrame({
        "Flow row": np.arange(1, len(inputs) + 1),
        "Prediction": np.where(prediction == 1, "Suspicious", "Benign"),
    })
    # Optional risk probability: ONLY if the fitted pipeline supports predict_proba.
    if hasattr(pipeline, "predict_proba"):
        try:
            probabilities = np.asarray(pipeline.predict_proba(inputs))
            classes = getattr(pipeline, "classes_", None)
            if classes is not None and probabilities.ndim == 2:
                matches = np.flatnonzero(np.asarray(classes) == 1)
                if len(matches) == 1 and probabilities.shape[0] == len(inputs):
                    scores = probabilities[:, int(matches[0])]
                    if np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all():
                        out["Suspicious probability"] = np.round(scores * 100, 2)
        except (AttributeError, NotImplementedError):
            pass
    return out


st.markdown(
    '<div class="hero"><span class="eyebrow">Sentinel / Security analytics</span>'
    '<h1>🛡️ Network Intrusion Detection</h1>'
    '<p>Analyze network-flow records with your trained CIC-IDS2017 classifier. '
    'Spot suspicious predictions, explore individual flows, and export the results for review.</p>'
    '</div>',
    unsafe_allow_html=True,
)

if not MODEL_PATH.is_file():
    st.error("Model not found: place **network_ids.joblib** in the same folder as this app.")
    st.code("streamlit run streamlit_app_redesigned.py", language="bash")
    st.stop()

try:
    artifact = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    if not isinstance(artifact, dict):
        raise ValueError("Expected a dictionary model artifact.")
    pipeline = artifact["pipeline"]
    required = list(artifact["feature_columns"])
    model_name = str(artifact.get("model_name", "Trained classifier"))
    if not required or not all(isinstance(c, str) for c in required):
        raise ValueError("Invalid feature_columns in model artifact.")
except Exception as exc:
    st.error(f"Unable to load model artifact: {exc}")
    st.stop()

with st.sidebar:
    st.markdown("### ⚡ Control center")
    st.markdown('<span class="pill">● MODEL READY</span>', unsafe_allow_html=True)
    st.caption(f"Classifier: {model_name}")
    st.caption(f"Expected numeric features: {len(required)}")
    st.divider()
    st.markdown("#### 1 · Select data")
    source_mode = st.radio("Input source", ["Upload CSV", "Sample flows"], label_visibility="collapsed")
    uploaded = None
    raw_bytes = None
    source_label = ""
    if source_mode == "Upload CSV":
        uploaded = st.file_uploader("Network flow CSV", type=["csv"], help="CSV headers must match the model's training features.")
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            source_label = uploaded.name
    else:
        if SAMPLE_PATH.is_file():
            raw_bytes = SAMPLE_PATH.read_bytes()
            source_label = SAMPLE_PATH.name
            st.success("Sample file loaded")
        else:
            st.warning("sample_flows.csv is not in the app folder.")
    if SAMPLE_PATH.is_file():
        st.download_button("↓ Download example CSV", SAMPLE_PATH.read_bytes(),
                           file_name="sample_flows.csv", mime="text/csv", use_container_width=True)
    st.divider()
    st.markdown("#### 2 · Run analysis")
    analyze = st.button("▶ Analyze network flows", type="primary", use_container_width=True,
                        disabled=raw_bytes is None)
    st.caption("Predictions are for triage, not proof of an attack.")

# Capture a snapshot of user inputs when Analyze is clicked; avoid clearing results on filter changes.
if analyze and raw_bytes is not None:
    st.session_state["pending_analysis"] = (raw_bytes, source_label, model_name)

if "pending_analysis" not in st.session_state:
    left, right = st.columns([1.45, 1])
    with left:
        st.markdown("### Start a new investigation")
        st.markdown(
            '<div class="panel">Choose <b>Upload CSV</b> for your own network-flow data, '
            'or <b>Sample flows</b> to try the dashboard. Then select '
            '<b>Analyze network flows</b> in the sidebar.</div>', unsafe_allow_html=True
        )
        st.info("The CSV must contain the numeric feature columns used when the model was trained.")
    with right:
        st.markdown("### What you can explore")
        st.markdown("**01** · Threat overview and distribution  \n"
                    "**02** · Filterable flow investigations  \n"
                    "**03** · Feature-level inspection  \n"
                    "**04** · Downloadable predictions")
    with st.expander(f"Show {len(required)} required CSV headers"):
        st.code(", ".join(required), language="text")
    st.stop()

raw_bytes, active_source, saved_model_name = st.session_state["pending_analysis"]
try:
    with st.spinner("Reading flows and running model inference…"):
        rows = parse_csv(raw_bytes)
        inputs = build_inputs(rows, required)
        results = run_inference(pipeline, inputs)
except (ValueError, UnicodeError, pd.errors.ParserError, MemoryError) as exc:
    st.error(f"Analysis could not be completed: {exc}")
    st.info("Check that your CSV has the expected column headers and numeric values.")
    with st.expander("Expected feature names"):
        st.code(", ".join(required), language="text")
    st.stop()
except Exception as exc:
    st.error(f"Model prediction failed: {exc}")
    st.stop()

# Join original fields only for download; preserve the model's row-based output.
export = rows.reset_index(drop=True).copy()
export.insert(0, "Flow row", results["Flow row"].to_numpy())
export["Prediction"] = results["Prediction"].to_numpy()
score_available = "Suspicious probability" in results.columns
if score_available:
    export["Suspicious probability (%)"] = results["Suspicious probability"].to_numpy()

count = len(results)
suspicious = int((results["Prediction"] == "Suspicious").sum())
benign = count - suspicious
suspicious_pct = 100.0 * suspicious / count

st.markdown(f"<p class='muted'>Data source: <b>{active_source}</b> &nbsp;•&nbsp; Model: <b>{model_name}</b></p>",
            unsafe_allow_html=True)
metric_cols = st.columns(4)
metric_cols[0].metric("Total flows analyzed", f"{count:,}")
metric_cols[1].metric("Suspicious flows", f"{suspicious:,}")
metric_cols[2].metric("Benign flows", f"{benign:,}")
metric_cols[3].metric("Flagged rate", f"{suspicious_pct:.1f}%")

if suspicious:
    st.warning(f"{suspicious:,} of {count:,} flows were flagged for further investigation. These are model predictions, not confirmed intrusions.")
else:
    st.success("No flows were flagged as suspicious by this model. This does not guarantee the traffic is safe.")

overview, explorer, details = st.tabs(["📊 Overview", "🔎 Flow explorer", "⚙️ Model & data"])

with overview:
    chart_col, info_col = st.columns([1.35, 1])
    with chart_col:
        st.subheader("Prediction distribution")
        distribution = pd.DataFrame({"Flows": [benign, suspicious]}, index=["Benign", "Suspicious"])
        st.bar_chart(distribution, color="#21c8bd", horizontal=True, height=265)
        st.caption("Counts are predictions, not verified ground-truth labels.")
    with info_col:
        st.subheader("Investigation snapshot")
        st.progress(suspicious_pct / 100, text=f"{suspicious_pct:.1f}% of analyzed flows flagged")
        st.markdown("**Input file**")
        st.write(active_source)
        st.markdown("**Feature coverage**")
        st.write(f"{len(required)} required model features present")
        nan_rows = int(inputs.isna().any(axis=1).sum())
        st.markdown("**Rows with missing / non-finite features**")
        st.write(f"{nan_rows:,}")
        if nan_rows:
            st.caption("Missing values were passed to the trained pipeline for its configured handling.")

    if score_available:
        st.subheader("Suspicious probability by flow")
        chart_df = results[["Flow row", "Suspicious probability"]].copy()
        if len(chart_df) > 1500:
            chart_df = chart_df.iloc[np.linspace(0, len(chart_df) - 1, 1500, dtype=int)]
            st.caption("Chart displays up to 1,500 sampled rows for responsiveness; summary metrics use all rows.")
        st.line_chart(chart_df.set_index("Flow row"), color="#21c8bd", height=260)
        st.caption("Model-estimated probability; do not interpret as a calibrated real-world attack likelihood unless calibration was validated.")

with explorer:
    st.subheader("Investigate individual predictions")
    a, b, c = st.columns([1.15, 1.1, 1])
    with a:
        filter_choice = st.selectbox("Classification", ["All flows", "Suspicious only", "Benign only"])
    with b:
        query = st.text_input("Find flow row", placeholder="e.g. 42")
    with c:
        sort_choice = st.selectbox("Sort", ["Original order", "Suspicious first", "Benign first"]
                                   + (["Highest risk score"] if score_available else []))
    visible = results.copy()
    if filter_choice == "Suspicious only":
        visible = visible[visible["Prediction"] == "Suspicious"]
    elif filter_choice == "Benign only":
        visible = visible[visible["Prediction"] == "Benign"]
    if query.strip():
        if query.strip().isdigit():
            visible = visible[visible["Flow row"] == int(query.strip())]
        else:
            st.info("Enter a numeric row number to search.")
    if sort_choice == "Suspicious first":
        visible = visible.sort_values("Prediction", ascending=False, kind="stable")
    elif sort_choice == "Benign first":
        visible = visible.sort_values("Prediction", ascending=True, kind="stable")
    elif sort_choice == "Highest risk score":
        visible = visible.sort_values("Suspicious probability", ascending=False, kind="stable")

    st.caption(f"Showing {len(visible):,} of {count:,} flows")
    config = {"Flow row": st.column_config.NumberColumn("Flow #", format="%d"),
              "Prediction": st.column_config.TextColumn("Classification")}
    if score_available:
        config["Suspicious probability"] = st.column_config.ProgressColumn(
            "Suspicious probability (%)", min_value=0, max_value=100, format="%.1f%%")
    st.dataframe(visible, hide_index=True, use_container_width=True, height=370, column_config=config)

    dl1, dl2 = st.columns(2)
    with dl1:
        filtered_rows = rows.iloc[visible["Flow row"].to_numpy() - 1].reset_index(drop=True)
        filtered_export = filtered_rows.copy()
        filtered_export.insert(0, "Flow row", visible["Flow row"].to_numpy())
        filtered_export["Prediction"] = visible["Prediction"].to_numpy()
        if score_available:
            filtered_export["Suspicious probability (%)"] = visible["Suspicious probability"].to_numpy()
        st.download_button("↓ Download filtered results", filtered_export.to_csv(index=False).encode("utf-8"),
                           file_name="filtered_predictions.csv", mime="text/csv", use_container_width=True)
    with dl2:
        st.download_button("↓ Download all predictions", export.to_csv(index=False).encode("utf-8"),
                           file_name="network_flow_predictions.csv", mime="text/csv", use_container_width=True)

    st.divider()
    st.subheader("Flow detail inspector")
    selected_row = st.number_input("Select flow row", min_value=1, max_value=count, value=1, step=1)
    selected = results.iloc[int(selected_row) - 1]
    st.markdown(f"**Flow #{int(selected_row)}:** {selected['Prediction']}")
    if score_available:
        st.caption(f"Model-estimated suspicious probability: {selected['Suspicious probability']:.2f}%")
    inspection = pd.DataFrame({
        "Feature": required,
        "Value": [inputs.iloc[int(selected_row) - 1][name] for name in required],
    })
    st.dataframe(inspection, hide_index=True, use_container_width=True, height=280)
    st.caption("Displayed feature values are inputs; this is not a feature-attribution explanation.")

with details:
    st.subheader("Model details")
    st.markdown(f"**Model:** {model_name}")
    st.markdown("**Dataset used in project:** CIC-IDS2017")
    st.markdown("**Class labels:** 0 = Benign · 1 = Suspicious")
    st.markdown(f"**Expected numeric features:** {len(required)}")
    st.markdown(f"**Probability output:** {'Available' if score_available else 'Not exposed by this pipeline'}")
    st.caption("The dashboard loads the model artifact and does not retrain or modify its pipeline.")
    with st.expander("Required feature columns"):
        st.dataframe(pd.DataFrame({"Column name": required}), hide_index=True, use_container_width=True)
    with st.expander("Preview input data"):
        st.dataframe(rows.head(50), hide_index=True, use_container_width=True)
        st.caption("Showing the first 50 rows only.")
    st.info("Model predictions should be validated by a security analyst. Performance metrics cannot be calculated for unlabeled uploads.")
