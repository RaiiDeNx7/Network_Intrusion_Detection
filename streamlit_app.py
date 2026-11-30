"""Sentinel: batch-based CICIDS2017 CSV / Parquet inference dashboard.

Run: streamlit run streamlit_app_parquet.py
Dependencies: streamlit pandas numpy scikit-learn joblib pyarrow
Only load network_ids.joblib artifacts from trusted sources.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import tempfile
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "network_ids.joblib"
SAMPLE_PATH = ROOT / "sample_flows.csv"
PREVIEW_LIMIT = 20_000
BATCH_DEFAULT = 10_000

st.set_page_config(page_title="Sentinel | Network Intrusion Detection", page_icon="🛡️", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
.stApp { background: #080e19; color: #e5eef9; }
[data-testid="stSidebar"] { background: #0d1727; border-right: 1px solid #1c3049; }
[data-testid="stHeader"] { background: rgba(8,14,25,.8); }
[data-testid="stMetric"] { background: #101e31; border: 1px solid #20364e; border-radius: 14px; padding: 15px 18px; }
.block-container { max-width: 1450px; padding-top: 1.8rem; }
h1,h2,h3 { letter-spacing: -.025em; }
.eyebrow { color: #4ddad3; font-size: .76rem; font-weight: 800; letter-spacing: .16em; text-transform: uppercase; }
.hero { border: 1px solid #25405b; border-radius: 20px; background: linear-gradient(115deg,#102943,#0d1b30 65%,#111a32); padding: 27px 32px; margin-bottom: 22px; }
.hero h1 { margin: 5px 0; }
.hero p { color: #b4c7dd; margin: 0; }
.panel { background: #101e31; border: 1px solid #223850; border-radius: 15px; padding: 18px 22px; }
.pill { display: inline-block; border: 1px solid #2d716d; color: #71e3d6; background: #113a40; border-radius: 30px; padding: 4px 10px; font-size: .77rem; font-weight: 750; }
.stButton button[kind="primary"] { background: #0b9eaa; border-color: #0b9eaa; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the trained classifier…")
def load_model(path: str, modified_ns: int):
    return joblib.load(path)


def chunks_from_file(raw: bytes, filename: str, batch_size: int):
    """Yield batches without loading the decompressed Parquet dataset into RAM."""
    buffer = BytesIO(raw)
    if filename.lower().endswith(".parquet"):
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ValueError("Parquet support requires pyarrow. Run: pip install pyarrow") from exc
        reader = pq.ParquetFile(buffer)
        for batch in reader.iter_batches(batch_size=batch_size):
            yield batch.to_pandas()
    elif filename.lower().endswith(".csv"):
        yield from pd.read_csv(buffer, chunksize=batch_size, low_memory=False)
    else:
        raise ValueError("Only .csv and .parquet files are supported.")


def validate_inputs(rows: pd.DataFrame, required: list[str]) -> pd.DataFrame:
    if rows.columns.duplicated().any():
        raise ValueError("Duplicate column names found in the uploaded file.")
    missing = [name for name in required if name not in rows.columns]
    if missing:
        first = ", ".join(missing[:8])
        suffix = f" and {len(missing) - 8} more" if len(missing) > 8 else ""
        raise ValueError(f"Missing {len(missing)} model features: {first}{suffix}. Ensure you uploaded the same CICIDS2017 feature format used for training.")
    try:
        x = rows.loc[:, required].apply(pd.to_numeric, errors="raise").astype("float32")
        return x.replace([np.inf, -np.inf], np.nan)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"Feature conversion failed: {exc}") from exc


def classify(pipeline, inputs: pd.DataFrame):
    labels = np.asarray(pipeline.predict(inputs))
    if labels.shape != (len(inputs),) or not np.isin(labels, [0, 1]).all():
        raise ValueError("Model output must be a 1-D array of 0 (Benign) and 1 (Suspicious).")
    probability = None
    if hasattr(pipeline, "predict_proba"):
        try:
            classes = np.asarray(getattr(pipeline, "classes_", []))
            index = np.flatnonzero(classes == 1)
            if len(index) == 1:
                proba = np.asarray(pipeline.predict_proba(inputs))
                if proba.shape == (len(inputs), len(classes)):
                    score = proba[:, int(index[0])]
                    if np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all():
                        probability = np.round(score * 100, 2)
        except (AttributeError, NotImplementedError):
            pass
    return labels, probability


def analyze_files(sources: list[tuple[str, bytes]], pipeline, required, batch_size, progress, status):
    """Stream predictions to a temporary CSV; retain only a bounded UI preview."""
    fd, output_path = tempfile.mkstemp(prefix="sentinel_predictions_", suffix=".csv")
    os.close(fd)
    totals = {"count": 0, "suspicious": 0, "benign": 0, "missing_rows": 0}
    file_stats = []
    previews = []
    feature_previews = []
    saved_rows = 0
    probability_seen = False
    total_files = len(sources)
    wrote_header = False
    try:
        for file_no, (filename, raw) in enumerate(sources):
            current_count = current_flagged = 0
            for part_no, rows in enumerate(chunks_from_file(raw, filename, batch_size)):
                if rows.empty:
                    continue
                x = validate_inputs(rows, required)
                labels, prob = classify(pipeline, x)
                n = len(rows)
                suspicious = int((labels == 1).sum())
                totals["count"] += n
                totals["suspicious"] += suspicious
                totals["benign"] += n - suspicious
                totals["missing_rows"] += int(x.isna().any(axis=1).sum())
                current_count += n
                current_flagged += suspicious
                probability_seen = probability_seen or prob is not None
                out = pd.DataFrame({
                    "Source file": filename,
                    "Flow row": np.arange(current_count - n + 1, current_count + 1),
                    "Prediction": np.where(labels == 1, "Suspicious", "Benign"),
                })
                if prob is not None:
                    out["Suspicious probability (%)"] = prob
                else:
                    out["Suspicious probability (%)"] = np.nan
                out.to_csv(output_path, mode="a", index=False, header=not wrote_header)
                wrote_header = True
                if saved_rows < PREVIEW_LIMIT:
                    take = min(n, PREVIEW_LIMIT - saved_rows)
                    previews.append(out.iloc[:take].copy())
                    inspection = x.iloc[:take].copy()
                    inspection.insert(0, "Flow row", out["Flow row"].iloc[:take].to_numpy())
                    inspection.insert(0, "Source file", filename)
                    feature_previews.append(inspection)
                    saved_rows += take
                status.write(f"Analyzing **{filename}** · {current_count:,} flows processed")
            file_stats.append({"File": filename, "Total flows": current_count, "Suspicious": current_flagged, "Benign": current_count - current_flagged, "Flagged (%)": round(100 * current_flagged / current_count, 2) if current_count else 0})
            progress.progress((file_no + 1) / total_files, text=f"Completed {file_no + 1} of {total_files} files")
        if not totals["count"]:
            raise ValueError("The selected files contained no network-flow records.")
        return {
            "totals": totals, "files": pd.DataFrame(file_stats),
            "preview": pd.concat(previews, ignore_index=True) if previews else pd.DataFrame(),
            "inputs": pd.concat(feature_previews, ignore_index=True) if feature_previews else pd.DataFrame(),
            "output_path": output_path, "probability": probability_seen,
            "preview_limit": PREVIEW_LIMIT,
        }
    except Exception:
        Path(output_path).unlink(missing_ok=True)
        raise


st.markdown('<div class="hero"><span class="eyebrow">Sentinel / Security analytics</span><h1>🛡️ Network Intrusion Detection</h1><p>Analyze CICIDS2017 Parquet and CSV files directly. Process large datasets in batches, explore flagged flows, and export predictions.</p></div>', unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error("Model not found. Put **network_ids.joblib** beside this app.")
    st.code("streamlit run streamlit_app_parquet.py", language="bash")
    st.stop()
try:
    artifact = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    pipeline = artifact["pipeline"]
    required = list(artifact["feature_columns"])
    model_name = str(artifact.get("model_name", "Trained classifier"))
    if not required or not all(isinstance(col, str) for col in required):
        raise ValueError("Invalid feature list in model artifact.")
except Exception as exc:
    st.error(f"Could not load the model: {exc}")
    st.stop()

with st.sidebar:
    st.markdown("### ⚡ Control center")
    st.markdown('<span class="pill">● MODEL READY</span>', unsafe_allow_html=True)
    st.caption(f"Classifier: {model_name}")
    st.caption(f"Required features: {len(required)}")
    st.divider()
    mode = st.radio("Source", ["Upload files", "Sample flows"], label_visibility="collapsed")
    sources = []
    if mode == "Upload files":
        uploads = st.file_uploader("Upload CSV or Parquet files", type=["csv", "parquet"], accept_multiple_files=True, help="Upload one or several files from the CICIDS2017 dataset.")
        sources = [(f.name, f.getvalue()) for f in uploads]
        if sources:
            st.caption(f"{len(sources)} file(s) selected · {sum(len(raw) for _,raw in sources) / 1024**2:,.1f} MB compressed/uploaded")
    else:
        if SAMPLE_PATH.exists():
            sources = [(SAMPLE_PATH.name, SAMPLE_PATH.read_bytes())]
            st.success("Sample file ready")
        else:
            st.warning("sample_flows.csv was not found.")
    batch_size = st.select_slider("Processing batch size", options=[1000, 2500, 5000, 10000, 20000, 50000], value=BATCH_DEFAULT)
    st.caption("Smaller batches use less memory. Uploaded file bytes still occupy memory during upload.")
    run = st.button("▶ Analyze network flows", type="primary", use_container_width=True, disabled=not sources)
    if SAMPLE_PATH.exists():
        st.download_button("↓ Download example CSV", SAMPLE_PATH.read_bytes(), file_name="sample_flows.csv", mime="text/csv", use_container_width=True)
    st.divider()
    st.caption("Suspicious predictions are not confirmed attacks.")

if run:
    old = st.session_state.pop("sentinel_analysis", None)
    if old:
        Path(old["output_path"]).unlink(missing_ok=True)
    progress = st.progress(0, text="Starting inference…")
    status = st.empty()
    try:
        with st.spinner("Processing network traffic…"):
            result = analyze_files(sources, pipeline, required, batch_size, progress, status)
        st.session_state["sentinel_analysis"] = result
        status.empty()
        progress.empty()
    except Exception as exc:
        status.empty()
        progress.empty()
        st.error(f"Analysis failed: {exc}")
        st.info("Verify that the file columns match those used to train the model. Parquet needs the `pyarrow` package.")

if "sentinel_analysis" not in st.session_state:
    st.markdown("### Start a network investigation")
    st.markdown('<div class="panel">Upload one or more <b>.parquet</b> or <b>.csv</b> files from CICIDS2017, then click <b>Analyze network flows</b>. Or choose <b>Sample flows</b> for a quick demo.</div>', unsafe_allow_html=True)
    with st.expander("Show required feature names"):
        st.dataframe(pd.DataFrame({"Required feature": required}), hide_index=True)
    st.stop()

result = st.session_state["sentinel_analysis"]
totals = result["totals"]
count = totals["count"]
suspicious = totals["suspicious"]
benign = totals["benign"]
rate = 100 * suspicious / count
metrics = st.columns(4)
metrics[0].metric("Flows analyzed", f"{count:,}")
metrics[1].metric("Suspicious flows", f"{suspicious:,}")
metrics[2].metric("Benign flows", f"{benign:,}")
metrics[3].metric("Flagged rate", f"{rate:.1f}%")
if suspicious:
    st.warning(f"{suspicious:,} of {count:,} flows were flagged for review. Predictions do not establish confirmed attacks.")
else:
    st.success("No flows flagged. This does not prove the traffic is safe.")

summary, explorer, model_tab = st.tabs(["📊 Overview", "🔎 Flow explorer", "⚙️ Model & data"])
with summary:
    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Classification distribution")
        st.bar_chart(pd.DataFrame({"Flows": [benign, suspicious]}, index=["Benign", "Suspicious"]), color="#21c8bd", horizontal=True, height=270)
    with right:
        st.subheader("Investigation summary")
        st.progress(rate / 100, text=f"{rate:.1f}% of flows flagged")
        st.write(f"**Files analyzed:** {len(result['files']):,}")
        st.write(f"**Rows with missing or non-finite model features:** {totals['missing_rows']:,}")
        st.write(f"**Model:** {model_name}")
    st.subheader("Results by file")
    st.dataframe(result["files"], hide_index=True, use_container_width=True)
    if result["probability"]:
        st.subheader("Suspicious probability (preview)")
        chart = result["preview"].dropna(subset=["Suspicious probability (%)"])
        if len(chart):
            chart = chart.iloc[np.linspace(0, len(chart) - 1, min(len(chart), 1000), dtype=int)]
            st.line_chart(chart["Suspicious probability (%)"].reset_index(drop=True), color="#21c8bd")
            st.caption("This graph uses sampled preview rows; totals include every processed flow. Probabilities may not be calibrated.")

with explorer:
    st.subheader("Flow investigation")
    preview = result["preview"]
    st.caption(f"Showing up to {len(preview):,} preview rows from the beginning of the files; metrics and exports cover all {count:,} flows.")
    filter_val = st.selectbox("Classification", ["All", "Suspicious only", "Benign only"])
    show = preview
    if filter_val != "All":
        show = show.loc[show["Prediction"] == ("Suspicious" if filter_val == "Suspicious only" else "Benign")]
    st.dataframe(show, hide_index=True, use_container_width=True, height=420)
    st.subheader("Inspect preview flow")
    if not show.empty:
        idx = st.number_input("Preview row number (1-based)", min_value=1, max_value=len(preview), value=1)
        record = preview.iloc[int(idx) - 1]
        st.write(f"**{record['Source file']} · Flow {record['Flow row']:,} · {record['Prediction']}**")
        values = result["inputs"].iloc[int(idx) - 1]
        st.dataframe(pd.DataFrame({"Feature": required, "Value": [values[col] for col in required]}), hide_index=True, use_container_width=True, height=300)
        st.caption("Input features are not feature attributions.")
    else:
        st.info("No preview flows match this filter.")
    st.subheader("Download full predictions")
    output = Path(result["output_path"])
    if output.exists():
        output_size = output.stat().st_size
        st.caption(f"Prediction CSV saved on the Streamlit server · {output_size / 1024**2:.1f} MB · one row per flow")
        if output_size <= 100 * 1024**2:
            st.download_button("↓ Download all predictions", output.read_bytes(), file_name="network_flow_predictions.csv", mime="text/csv", use_container_width=True)
        else:
            st.info(f"The predictions CSV exceeds 100 MB. Find the complete output on the server at: `{output}`. To download in-app, analyze fewer files at a time.")

with model_tab:
    st.subheader("Model information")
    st.write(f"**Trained classifier:** {model_name}")
    st.write("**Project dataset:** CICIDS2017")
    st.write("**Labels:** 0 = Benign · 1 = Suspicious")
    st.write(f"**Required numeric features:** {len(required)}")
    st.write(f"**Probability output:** {'Available' if result['probability'] else 'Not available'}")
    st.caption("The model is loaded from network_ids.joblib and is not retrained during analysis.")
    with st.expander("Feature columns"):
        st.dataframe(pd.DataFrame({"Required feature": required}), hide_index=True)
    st.info("This app scores supplied flow records, not live network traffic. Accuracy and confusion matrices require ground-truth labels.")
