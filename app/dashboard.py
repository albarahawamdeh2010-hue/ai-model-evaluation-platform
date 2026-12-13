from pathlib import Path
import os
import sys

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.evaluator import (  # noqa: E402
    DemoModel, OpenAICompatibleModel, TestCase, load_dataset,
    load_runs, run_evaluation, save_run, summarize,
)

load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Model Evaluation Lab", page_icon="🧪", layout="wide")
st.title("🧪 AI Model Evaluation & Benchmarking Platform")
st.caption("Run the same test cases against multiple models, score their responses, and compare results.")

with st.sidebar:
    st.header("Evaluation setup")
    dataset_file = st.file_uploader("Upload dataset (JSON or CSV)", type=["json", "csv"])
    dataset_name = st.text_input("Dataset name", "Starter benchmark")
    version = st.text_input("Dataset/version label", "v1.0")
    use_demo = st.toggle("Use built-in demo models", value=True)
    st.divider()
    st.subheader("Optional API model")
    api_name = st.text_input("Display name", "My API model")
    api_model = st.text_input("Model ID", os.getenv("MODEL_ID", ""))
    base_url = st.text_input("API base URL", os.getenv("MODEL_BASE_URL", "https://api.openai.com/v1"))
    api_key = st.text_input("API key", os.getenv("MODEL_API_KEY", ""), type="password")
    add_api = st.checkbox("Include API model", value=False)
    st.caption("Your API key is used locally and is not saved in evaluation results.")

try:
    cases = load_dataset(dataset_file) if dataset_file else load_dataset(type("Upload", (), {"name": "starter.json", "getvalue": lambda self: (ROOT / "data" / "starter_dataset.json").read_bytes()})())
except Exception as exc:
    st.error(f"Could not load dataset: {exc}")
    st.stop()

left, right = st.columns([2, 1])
with left:
    st.subheader("Dataset preview")
    st.write(f"**{len(cases)} test cases** · Categories: {', '.join(sorted({c.category for c in cases}))}")
    st.dataframe(pd.DataFrame([{"ID": c.id, "Category": c.category, "Difficulty": c.difficulty, "Prompt": c.prompt, "Expected answer": c.expected_answer, "Evaluation": c.evaluation_type} for c in cases]), use_container_width=True, hide_index=True)
with right:
    st.subheader("How scoring works")
    st.markdown("- **Exact match:** response must equal the expected answer.\n- **Contains:** response must include the expected answer.\n- **Rubric:** percentage of required keywords found; 70% passes.\n- **Latency:** elapsed request time.\n- **Failure rate:** requests that raised an error.")

if st.button("▶ Run evaluation", type="primary", use_container_width=True):
    models = []
    if use_demo:
        models.extend([DemoModel("Demo-Accurate"), DemoModel("Demo-Verbose"), DemoModel("Demo-Uncertain")])
    if add_api:
        if not api_key or not api_model:
            st.error("Enter both an API key and model ID, or turn off Include API model.")
            st.stop()
        models.append(OpenAICompatibleModel(api_name, api_model, base_url, api_key))
    if not models:
        st.warning("Choose the demo models or configure an API model first.")
        st.stop()
    with st.spinner("Running test cases against selected models..."):
        new_results = run_evaluation(cases, models, dataset_name, version)
        save_run(new_results)
    st.success(f"Finished {len(new_results)} model/test evaluations.")

runs = load_runs()
if runs:
    st.divider()
    st.header("Results & analytics")
    df = pd.DataFrame(runs)
    summaries = pd.DataFrame(summarize(runs)).sort_values("Accuracy (%)", ascending=False)
    a, b, c = st.columns(3)
    a.metric("Evaluations saved", len(df))
    b.metric("Models tested", df["model"].nunique())
    c.metric("Datasets / versions", df[["dataset", "dataset_version"]].drop_duplicates().shape[0])
    st.subheader("Model leaderboard")
    st.dataframe(summaries, use_container_width=True, hide_index=True)
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.subheader("Accuracy by model")
        st.bar_chart(summaries.set_index("Model")[["Accuracy (%)"]])
    with chart_right:
        st.subheader("Average latency by model")
        st.bar_chart(summaries.set_index("Model")[["Avg latency (ms)"]])
    st.subheader("Performance by category")
    category = df.groupby(["category", "model"], as_index=False).agg(accuracy=("score", "mean"))
    category["Accuracy (%)"] = (category["accuracy"] * 100).round(1)
    st.bar_chart(category.pivot(index="category", columns="model", values="Accuracy (%)").fillna(0))
    st.subheader("Compare dataset versions")
    version_summary = df.groupby(["dataset", "dataset_version", "model"], as_index=False).agg(accuracy=("score", "mean"), avg_latency_ms=("latency_ms", "mean"))
    version_summary["Accuracy (%)"] = (version_summary["accuracy"] * 100).round(1)
    st.dataframe(version_summary[["dataset", "dataset_version", "model", "Accuracy (%)", "avg_latency_ms"]], use_container_width=True, hide_index=True)
    st.subheader("Individual responses")
    st.dataframe(df[["timestamp", "model", "case_id", "category", "answer", "passed", "score", "latency_ms", "error"]].sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
    st.download_button("Download all results as CSV", df.to_csv(index=False).encode("utf-8"), "evaluation_results.csv", "text/csv")
else:
    st.info("No runs yet. Click **Run evaluation** to generate your first benchmark results.")

st.caption("Portfolio project note: demo models are deterministic placeholders. Use a real model endpoint for meaningful model-quality comparisons.")
