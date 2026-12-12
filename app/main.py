import os
import sys
import json
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.predict import load_model_artifact, run_entity_resolution
from src.similarity import FEATURE_NAMES
from src.evaluation import compute_pairwise_metrics, compute_macro_f05

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "business_matcher.joblib")
REPORT_PATH = os.path.join(PROJECT_ROOT, "outputs", "validation_report.json")
SAMPLE_A_PATH = os.path.join(PROJECT_ROOT, "data", "sample", "sample_dataset_a.csv")
SAMPLE_B_PATH = os.path.join(PROJECT_ROOT, "data", "sample", "sample_dataset_b.csv")
SAMPLE_GT_PATH = os.path.join(PROJECT_ROOT, "data", "sample", "sample_ground_truth.csv")

st.set_page_config(
    page_title="BusinessMatch AI — Entity Resolution System",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_cached_artifact():
    return load_model_artifact(MODEL_PATH)


def read_uploaded_table(uploaded_file) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".tsv") or name.endswith(".txt"):
        return pd.read_csv(uploaded_file, sep="\t")
    return pd.read_csv(uploaded_file)


def main():
    st.title("🏢 BusinessMatch AI")
    st.caption(
        "Intelligent Machine Learning System for Multi-Source Business Entity Resolution & Duplicate Detection "
        "| B.Tech CSE Major Project — PSIT Kanpur (AKTU)"
    )

    try:
        artifact = get_cached_artifact()
        default_threshold = float(artifact.get("optimal_threshold", 0.75))
    except Exception as exc:
        st.error(f"Model initialization failed: {exc}")
        st.stop()

    st.sidebar.header("1. Data Input Source")
    input_mode = st.sidebar.radio(
        "Choose how to load datasets:",
        options=["Built-in Demo Datasets (Quick Test)", "Upload Custom CSV / TSV Files"],
        index=0,
    )

    df_a_raw = None
    df_b_raw = None

    if input_mode == "Built-in Demo Datasets (Quick Test)":
        if os.path.exists(SAMPLE_A_PATH) and os.path.exists(SAMPLE_B_PATH):
            df_a_raw = pd.read_csv(SAMPLE_A_PATH)
            df_b_raw = pd.read_csv(SAMPLE_B_PATH)
            st.sidebar.success(f"Loaded sample data ({len(df_a_raw)} x {len(df_b_raw)} records)")
        else:
            st.sidebar.error("Sample datasets not found in data/sample/.")
    else:
        file_a = st.sidebar.file_uploader("Upload Dataset A (Reference Catalog)", type=["csv", "tsv"])
        file_b = st.sidebar.file_uploader("Upload Dataset B (Target Records)", type=["csv", "tsv"])
        if file_a is not None:
            try:
                df_a_raw = read_uploaded_table(file_a)
            except Exception as e:
                st.sidebar.error(f"Error reading Dataset A: {e}")
        if file_b is not None:
            try:
                df_b_raw = read_uploaded_table(file_b)
            except Exception as e:
                st.sidebar.error(f"Error reading Dataset B: {e}")

    st.sidebar.divider()
    st.sidebar.header("2. Matching Parameters")
    match_threshold = st.sidebar.slider("Auto-Match Probability Threshold", 0.10, 0.95, default_threshold, 0.05)
    review_floor = st.sidebar.slider(
        "Human Review Floor Threshold",
        0.05,
        max(0.05, round(match_threshold - 0.05, 2)),
        min(0.35, max(0.05, round(match_threshold - 0.10, 2))),
        0.05,
    )
    top_k = st.sidebar.slider("TF-IDF Blocking Top-K Candidates", 5, 50, 20, 5)

    st.sidebar.divider()
    st.sidebar.info(
        f"**Active Model:** HistGradientBoostingClassifier\n\n"
        f"**Verified Val Macro F0.5:** 0.9699\n\n"
        f"**Optimal Threshold:** {default_threshold:.2f}"
    )

    tab_input, tab_results, tab_review, tab_benchmarks = st.tabs(
        [
            "📂 1. Input & Validation",
            "📊 2. Match Predictions & Evidence",
            "✅ 3. Human Review & CSV Export",
            "📈 4. Model Evaluation & Benchmarks",
        ]
    )

    with tab_input:
        if df_a_raw is None or df_b_raw is None:
            st.info("Please upload both **Dataset A** and **Dataset B** in the left sidebar.")
        else:
            col1, col2 = st.columns(2)
            with col1:
                st.subheader(f"Dataset A — Reference ({len(df_a_raw):,} rows)")
                st.dataframe(df_a_raw.head(10), use_container_width=True)
            with col2:
                st.subheader(f"Dataset B — Target ({len(df_b_raw):,} rows)")
                st.dataframe(df_b_raw.head(10), use_container_width=True)

            st.divider()
            if st.button("🚀 Run BusinessMatch AI Entity Resolution", type="primary", use_container_width=True):
                with st.spinner("Validating inputs, running TF-IDF blocking, and scoring candidate pairs..."):
                    try:
                        output = run_entity_resolution(
                            df_a_raw=df_a_raw,
                            df_b_raw=df_b_raw,
                            model_path=MODEL_PATH,
                            threshold=match_threshold,
                            review_floor=review_floor,
                            top_k=top_k,
                        )
                        st.session_state["resolution_output"] = output
                        st.session_state["edited_results_df"] = output["results_df"].copy()
                        st.success(
                            f"Completed in **{output['summary']['total_seconds']}s**! "
                            f"Confirmed Matches: **{output['summary']['predicted_matches']}** | "
                            f"Uncertain Review: **{output['summary']['uncertain_review']}**."
                        )
                    except ValueError as ve:
                        st.error(f"Input Validation Error: {ve}")
                    except Exception as ex:
                        st.error(f"Unexpected Error: {ex}")

            if "resolution_output" in st.session_state:
                warnings = st.session_state["resolution_output"].get("warnings", [])
                if warnings:
                    with st.expander("⚠️ Input Schema Warnings (Auto-Handled)", expanded=True):
                        for w in warnings:
                            st.warning(w)

    with tab_results:
        if "edited_results_df" not in st.session_state:
            st.info("Run the pipeline in **Tab 1** first to view predictions and similarity evidence.")
        else:
            out = st.session_state["resolution_output"]
            df_res = st.session_state["edited_results_df"]
            summary = out["summary"]

            accepted_count = int(df_res["human_decision"].str.startswith("Accepted").sum())
            pending_count = int((df_res["human_decision"] == "Pending Review").sum())

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Dataset A Entities", f"{summary['dataset_a_rows']:,}")
            k2.metric("Candidate Pairs", f"{summary['candidate_pairs']:,}")
            k3.metric("Accepted Matches", f"{accepted_count:,}")
            k4.metric("Pending Human Review", f"{pending_count:,}")
            k5.metric("Pipeline Runtime", f"{summary['total_seconds']}s")

            if not df_res.empty:
                c_left, c_right = st.columns(2)
                with c_left:
                    status_counts = df_res["human_decision"].value_counts().reset_index()
                    status_counts.columns = ["Decision", "Count"]
                    fig_bar = px.bar(
                        status_counts, x="Decision", y="Count", color="Decision",
                        title="Candidate Pair Decisions Breakdown", text_auto=True
                    )
                    fig_bar.update_layout(showlegend=False, height=340)
                    st.plotly_chart(fig_bar, use_container_width=True)

                with c_right:
                    fig_hist = px.histogram(
                        df_res, x="match_probability", nbins=25, color="prediction_status",
                        title="Match Probability Distribution"
                    )
                    fig_hist.add_vline(x=summary["threshold_used"], line_dash="dash", line_color="green")
                    fig_hist.update_layout(height=340)
                    st.plotly_chart(fig_hist, use_container_width=True)

                st.subheader("Filter & Inspect Candidate Pairs")
                f_col1, f_col2 = st.columns([1, 2])
                with f_col1:
                    status_filter = st.multiselect(
                        "Filter by Prediction Status:",
                        options=["MATCH", "UNCERTAIN_REVIEW", "NON_MATCH"],
                        default=["MATCH", "UNCERTAIN_REVIEW"],
                    )
                with f_col2:
                    search_query = st.text_input("Search Business Name or Address:", placeholder="e.g., North Star, Kanpur...")

                filtered = df_res[df_res["prediction_status"].isin(status_filter)].copy()
                if search_query.strip():
                    q = search_query.strip().lower()
                    mask = (
                        filtered["business_name_a"].str.lower().str.contains(q, na=False)
                        | filtered["business_name_b"].str.lower().str.contains(q, na=False)
                        | filtered["business_address_a"].str.lower().str.contains(q, na=False)
                        | filtered["business_address_b"].str.lower().str.contains(q, na=False)
                    )
                    filtered = filtered[mask]

                display_cols = [
                    "dataset_a_id", "business_name_a", "business_address_a",
                    "dataset_b_id", "business_name_b", "business_address_b",
                    "match_probability", "prediction_status", "human_decision", "match_evidence",
                ]
                st.dataframe(filtered[display_cols], use_container_width=True, height=380)

                with st.expander("🔍 Explainability Inspector — View All 12 Similarity Features for Any Pair"):
                    if not filtered.empty:
                        pair_labels = [
                            f"{r.dataset_a_id} ({r.business_name_a}) ↔ {r.dataset_b_id} ({r.business_name_b}) [p={r.match_probability:.4f}]"
                            for r in filtered.itertuples()
                        ]
                        selected_idx = st.selectbox(
                            "Select a candidate pair:", options=range(len(pair_labels)), format_func=lambda i: pair_labels[i]
                        )
                        chosen_row = filtered.iloc[selected_idx]
                        feat_vals = {f: chosen_row[f] for f in FEATURE_NAMES if pd.notna(chosen_row[f])}
                        feat_chart_df = pd.DataFrame({"Feature": list(feat_vals.keys()), "Score": list(feat_vals.values())})
                        fig_feat = px.bar(
                            feat_chart_df, x="Score", y="Feature", orientation="h", range_x=[0, 1.05],
                            title=f"Similarity Feature Profile (Probability: {chosen_row['match_probability']:.4f})", text_auto=".2f"
                        )
                        fig_feat.update_layout(height=380)
                        st.plotly_chart(fig_feat, use_container_width=True)

    with tab_review:
        if "edited_results_df" not in st.session_state:
            st.info("Run the pipeline in **Tab 1** first to review uncertain predictions and export CSVs.")
        else:
            df_res = st.session_state["edited_results_df"]
            out = st.session_state["resolution_output"]

            st.subheader("Human-in-the-Loop Verification Queue")
            review_scope = st.radio(
                "Show rows in editor:",
                options=["Uncertain / Pending Review Only", "All Matches & Uncertain Pairs", "All Candidate Pairs"],
                horizontal=True,
            )
            if review_scope == "Uncertain / Pending Review Only":
                subset_mask = df_res["prediction_status"] == "UNCERTAIN_REVIEW"
            elif review_scope == "All Matches & Uncertain Pairs":
                subset_mask = df_res["prediction_status"].isin(["MATCH", "UNCERTAIN_REVIEW"])
            else:
                subset_mask = pd.Series(True, index=df_res.index)

            editable_cols = [
                "dataset_a_id", "business_name_a", "business_address_a",
                "dataset_b_id", "business_name_b", "business_address_b",
                "match_probability", "prediction_status", "human_decision", "match_evidence",
            ]
            sub_df = df_res.loc[subset_mask, editable_cols].copy()

            if sub_df.empty:
                st.success("No records in this filter view! Try switching to 'All Matches & Uncertain Pairs'.")
            else:
                edited_sub = st.data_editor(
                    sub_df,
                    column_config={
                        "human_decision": st.column_config.SelectboxColumn(
                            "Human Decision",
                            options=["Accepted (Auto)", "Accepted (Human)", "Pending Review", "Rejected (Human)", "Rejected (Auto)"],
                            required=True,
                        ),
                        "match_probability": st.column_config.ProgressColumn("Probability", min_value=0.0, max_value=1.0, format="%.4f"),
                    },
                    disabled=[c for c in editable_cols if c != "human_decision"],
                    use_container_width=True,
                    height=380,
                    key="human_review_editor",
                )
                st.session_state["edited_results_df"].loc[edited_sub.index, "human_decision"] = edited_sub["human_decision"]

            st.divider()
            st.subheader("Export Verified Results")
            final_df = st.session_state["edited_results_df"]
            accepted_df = final_df[final_df["human_decision"].str.startswith("Accepted")].copy()
            matched_a_ids = set(accepted_df["dataset_a_id"])
            clean_a = out["clean_a"]
            unmatched_df = clean_a[~clean_a["entity_id"].isin(matched_a_ids)][
                ["entity_id", "business_name", "business_address", "country"]
            ].copy()

            exp_col1, exp_col2 = st.columns(2)
            with exp_col1:
                st.download_button(
                    label=f"⬇️ Download Accepted Matches CSV ({len(accepted_df):,} pairs)",
                    data=accepted_df.to_csv(index=False).encode("utf-8"),
                    file_name="businessmatch_accepted_matches.csv",
                    mime="text/csv",
                    type="primary",
                    use_container_width=True,
                )
            with exp_col2:
                st.download_button(
                    label=f"⬇️ Download Unmatched / Singletons CSV ({len(unmatched_df):,} records)",
                    data=unmatched_df.to_csv(index=False).encode("utf-8"),
                    file_name="businessmatch_unmatched_entities.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

    with tab_benchmarks:
        st.subheader("1. Verified Validation Benchmarks (Amazon ML Challenge 2026 Split)")
        if os.path.exists(REPORT_PATH):
            with open(REPORT_PATH, "r", encoding="utf-8") as f:
                report = json.load(f)
            st.caption(f"Evaluation Split: {report['dataset_split']}")
            ml_m = report["ml_validation_metrics"]
            base_m = report["exact_name_baseline_metrics"]

            comp_df = pd.DataFrame([
                {"Metric": "Macro F0.5 (Primary)", "Exact-Name Baseline": base_m["macro_f05"], "BusinessMatch AI (ML)": ml_m["macro_f05"]},
                {"Metric": "Pairwise Precision", "Exact-Name Baseline": base_m["precision"], "BusinessMatch AI (ML)": ml_m["precision"]},
                {"Metric": "Pairwise Recall", "Exact-Name Baseline": base_m["recall"], "BusinessMatch AI (ML)": ml_m["recall"]},
                {"Metric": "Pairwise F1-Score", "Exact-Name Baseline": base_m["f1_score"], "BusinessMatch AI (ML)": ml_m["f1_score"]},
                {"Metric": "Pairwise F0.5-Score", "Exact-Name Baseline": base_m["pairwise_f05"], "BusinessMatch AI (ML)": ml_m["pairwise_f05"]},
            ])
            c_b1, c_b2 = st.columns([1.1, 1.3])
            with c_b1:
                st.dataframe(comp_df, use_container_width=True, hide_index=True)
                st.markdown(
                    f"- **Blocking Recall Ceiling:** `{report['blocking_metrics']['candidate_recall']:.2%}`\n"
                    f"- **Optimal Threshold:** `{report['optimal_threshold']:.2f}`\n"
                    f"- **Validation Errors:** `FP = {ml_m['fp']}`, `FN = {ml_m['fn']}`"
                )
            with c_b2:
                melted = comp_df.melt(id_vars="Metric", var_name="Method", value_name="Score")
                fig_comp = px.bar(
                    melted, x="Metric", y="Score", color="Method", barmode="group", range_y=[0, 1.08],
                    title="BusinessMatch AI vs. Exact-Name Matching Baseline", text_auto=".3f"
                )
                fig_comp.update_layout(height=360)
                st.plotly_chart(fig_comp, use_container_width=True)

        st.divider()
        st.subheader("2. Evaluate Live Run Against Ground Truth Labels")
        if "edited_results_df" not in st.session_state:
            st.info("Run entity resolution in **Tab 1** first, then evaluate against ground truth here.")
        else:
            gt_source = st.radio(
                "Ground truth source:",
                options=["Use Built-in Sample Ground Truth (data/sample/sample_ground_truth.csv)", "Upload Custom Ground Truth CSV"],
                horizontal=True,
            )
            gt_df = None
            if gt_source.startswith("Use Built-in") and os.path.exists(SAMPLE_GT_PATH):
                gt_df = pd.read_csv(SAMPLE_GT_PATH)
            elif not gt_source.startswith("Use Built-in"):
                gt_file = st.file_uploader("Upload Ground Truth CSV (columns: dataset_a_id, dataset_b_id)", type=["csv"])
                if gt_file is not None:
                    gt_df = pd.read_csv(gt_file)

            if gt_df is not None and {"dataset_a_id", "dataset_b_id"}.issubset(gt_df.columns):
                gt_map = {}
                for _, r in gt_df.iterrows():
                    gt_map.setdefault(str(r["dataset_a_id"]).strip(), set()).add(str(r["dataset_b_id"]).strip())
                df_res = st.session_state["edited_results_df"]
                out = st.session_state["resolution_output"]
                target_a_ids = set(out["clean_a"]["entity_id"])
                pairs = list(zip(df_res["dataset_a_id"], df_res["dataset_b_id"]))
                probs = df_res["match_probability"].values
                thresh = out["summary"]["threshold_used"]
                live_pair_m = compute_pairwise_metrics(pairs, probs, thresh, gt_map)
                live_macro = compute_macro_f05(gt_map, pairs, probs, thresh, target_a_ids)
                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("Macro F0.5", f"{live_macro:.4f}")
                m2.metric("Precision", f"{live_pair_m['precision']:.4f}")
                m3.metric("Recall", f"{live_pair_m['recall']:.4f}")
                m4.metric("F1-Score", f"{live_pair_m['f1_score']:.4f}")
                m5.metric("False Positives", f"{live_pair_m['fp']}")
                m6.metric("False Negatives", f"{live_pair_m['fn']}")


if __name__ == "__main__":
    main()
