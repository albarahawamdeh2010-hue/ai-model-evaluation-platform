from pathlib import Path
import os
import json
import sys

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.evaluator import (  # noqa: E402
    DemoModel, OpenAICompatibleModel, load_dataset, load_runs, run_evaluation, save_run, summarize,
)

load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Model Evaluation Lab", page_icon="🧪", layout="wide")
st.title("🧪 AI Model Evaluation & Benchmarking Platform")
st.caption("A reproducible workspace for comparing model quality, latency, and reliability.")

with st.sidebar:
    st.header("Benchmark configuration")
    uploaded = st.file_uploader("Upload JSON or CSV dataset", type=["json", "csv"])
    if uploaded:
        try:
            cases = load_dataset(uploaded)
            st.success(f"Loaded {len(cases)} test cases from {uploaded.name}")
        except Exception as exc:
            st.error(f"Dataset error: {exc}")
            cases = []
    else:
        cases = load_dataset(type("LocalUpload", (), {
            "name": "starter_dataset.json",
            "getvalue": lambda self: (ROOT / "data" / "starter_dataset.json").read_bytes()
        })())

    st.divider()
    st.subheader("Models to evaluate")
    model_options = ["Demo-Accurate", "Demo-Verbose", "Demo-Uncertain"]
    selected_demos = st.multiselect("Demo models", model_options, default=["Demo-Accurate", "Demo-Verbose", "Demo-Uncertain"])

    st.divider()
    st.subheader("Live AI model connections")
    st.caption("Connect models through OpenAI-compatible chat-completions APIs. Provider API usage may incur separate charges.")
    live_models = []
    for index in range(1, 4):
        default_name = os.getenv("MODEL_NAME", "OpenAI model") if index == 1 else f"Live model {index}"
        default_id = os.getenv("MODEL_ID", "") if index == 1 else ""
        default_url = os.getenv("MODEL_BASE_URL", "https://api.openai.com/v1") if index == 1 else "https://api.openai.com/v1"
        default_key = os.getenv("MODEL_API_KEY", "") if index == 1 else ""
        with st.expander(f"Live model connection {index}", expanded=(index == 1)):
            enabled = st.checkbox("Enable this live model", key=f"live_enabled_{index}")
            display_name = st.text_input("Display name", value=default_name, key=f"live_name_{index}")
            model_id = st.text_input("Provider model ID", value=default_id, key=f"live_id_{index}")
            base_url = st.text_input("API base URL", value=default_url, key=f"live_url_{index}")
            api_key = st.text_input("API key", value=default_key, type="password", key=f"live_key_{index}")
            if enabled:
                if not model_id.strip() or not base_url.strip() or not api_key.strip():
                    st.warning("Enter a model ID, API base URL, and API key to enable this connection.")
                else:
                    live_models.append(OpenAICompatibleModel(
                        display_name.strip() or f"Live model {index}",
                        model_id.strip(), base_url.strip(), api_key.strip()
                    ))

    st.divider()
    dataset_name = st.text_input("Dataset name", value=uploaded.name if uploaded else "Starter benchmark")
    dataset_version = st.text_input("Dataset version", value="v1.0")
    st.caption("Never commit API keys. Use a local .env file or enter credentials only in this password field. Review provider pricing and account access with a parent/guardian before using paid APIs.")
    run_clicked = st.button("▶ Run evaluation", type="primary", use_container_width=True)

models = [DemoModel(name) for name in selected_demos] + live_models

if run_clicked:
    if not cases:
        st.error("No valid test cases are available.")
    elif not models:
        st.warning("Select at least one demo or enabled live model.")
    else:
        with st.spinner("Running benchmark..."):
            results = run_evaluation(cases, models, dataset_name, dataset_version)
            save_run(results)
        st.success(f"Completed {len(results)} evaluations across {len(models)} model(s).")
        st.rerun()

st.divider()
st.header("Benchmark results")
runs = load_runs()
if runs:
    df = pd.DataFrame(runs)
    # Backward compatibility with result files from earlier project versions.
    for column, default in [("run_id", "legacy"), ("model_version", "unspecified"), ("error", ""), ("evaluation_note", "")]:
        if column not in df.columns:
            df[column] = default
    f1, f2, f3 = st.columns(3)
    datasets = sorted(df["dataset"].dropna().unique().tolist())
    selected_dataset = f1.selectbox("Dataset", ["All datasets"] + datasets)
    if selected_dataset != "All datasets":
        df = df[df["dataset"] == selected_dataset]
    versions = sorted(df["dataset_version"].dropna().unique().tolist())
    selected_version = f2.selectbox("Dataset version", ["All versions"] + versions)
    if selected_version != "All versions":
        df = df[df["dataset_version"] == selected_version]
    run_ids = sorted(df["run_id"].dropna().unique().tolist(), reverse=True)
    selected_run = f3.selectbox("Benchmark run", ["All runs"] + run_ids, format_func=lambda x: x if x == "All runs" else x[:8])
    if selected_run != "All runs":
        df = df[df["run_id"] == selected_run]

    summaries = pd.DataFrame(summarize(df.to_dict("records")))
    if df.empty or summaries.empty:
        st.info("No results match these filters.")
    else:
        summaries = summaries.sort_values(["Pass rate (%)", "Mean score (%)", "Failure rate (%)"], ascending=[False, False, True])
        a, b, c, d = st.columns(4)
        a.metric("Evaluations", len(df))
        b.metric("Models", df["model"].nunique())
        c.metric("Mean score", f"{df['score'].mean() * 100:.1f}%")
        d.metric("Pass rate", f"{df['passed'].fillna(False).astype(bool).mean() * 100:.1f}%")
        st.subheader("Model leaderboard")
        st.dataframe(summaries, use_container_width=True, hide_index=True)
        chart_left, chart_right = st.columns(2)
        # Use a single, explicit categorical index. A MultiIndex can trigger
        # Streamlit's internal "--index--streamlit-generated" KeyError.
        chart_data = summaries.copy()
        chart_data["Model / version"] = (
            chart_data["Model"].astype(str) + " (" + chart_data["Version"].astype(str) + ")"
        )
        with chart_left:
            st.subheader("Pass rate by model and version")
            st.bar_chart(chart_data.set_index("Model / version")[["Pass rate (%)"]])
        with chart_right:
            st.subheader("Average latency (ms)")
            st.bar_chart(chart_data.set_index("Model / version")[["Avg latency (ms)"]])
        st.subheader("Performance by category")
        category = df.groupby(["category", "model"], as_index=False).agg(accuracy=("score", "mean"))
        category["Mean score (%)"] = (category["accuracy"] * 100).round(1)
        st.bar_chart(category.pivot(index="category", columns="model", values="Mean score (%)").fillna(0))
        st.subheader("Dataset-version comparison")
        version_summary = df.groupby(["dataset", "dataset_version", "model", "model_version"], as_index=False).agg(
            mean_score=("score", "mean"), pass_rate=("passed", "mean"), avg_latency_ms=("latency_ms", "mean"), tests=("score", "size"))
        version_summary["Mean score (%)"] = (version_summary["mean_score"] * 100).round(1)
        version_summary["Pass rate (%)"] = (version_summary["pass_rate"] * 100).round(1)
        st.dataframe(version_summary[["dataset", "dataset_version", "model", "model_version", "Mean score (%)", "Pass rate (%)", "avg_latency_ms", "tests"]], use_container_width=True, hide_index=True)
        st.subheader("Individual responses")
        visible = [c for c in ["timestamp", "run_id", "model", "model_version", "case_id", "category", "evaluation_note", "answer", "passed", "score", "latency_ms", "error"] if c in df.columns]
        st.dataframe(df[visible].sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
        download_csv, download_json = st.columns(2)
        download_csv.download_button("Download filtered results as CSV", df.to_csv(index=False).encode("utf-8"), "evaluation_results.csv", "text/csv")
        report = {
            "report_version": "1.0",
            "filters": {"dataset": selected_dataset, "dataset_version": selected_version, "run_id": selected_run},
            "summary": summaries.to_dict("records"),
            "results": df.to_dict("records"),
            "interpretation": "Mean score includes partial scores. Pass rate counts only cases meeting the evaluator's pass threshold. Demo models are deterministic fixtures, not real model measurements."
        }
        download_json.download_button("Download reproducible report (JSON)", json.dumps(report, indent=2, default=str).encode("utf-8"), "benchmark_report.json", "application/json")
else:
    st.info("No runs yet. Click **Run evaluation** to generate your first benchmark.")

st.caption("Demo models are deterministic placeholders, not evidence of real-world model quality. Connected models make live provider API requests. Python code checks are static and do not execute submitted code.")
