import os
import pandas as pd
from src.predict import run_entity_resolution
from src.evaluation import compute_pairwise_metrics, compute_macro_f05


def main():
    sample_a_path = "data/sample/sample_dataset_a.csv"
    sample_b_path = "data/sample/sample_dataset_b.csv"
    sample_gt_path = "data/sample/sample_ground_truth.csv"
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 65)
    print("BUSINESSMATCH AI — END-TO-END PYTHON PIPELINE DEMONSTRATION")
    print("=" * 65)

    # Step 1: Load Input Datasets
    print("\n[Step 1/5] Loading Dataset A and Dataset B...")
    df_a = pd.read_csv(sample_a_path)
    df_b = pd.read_csv(sample_b_path)
    print(f"           Dataset A: {len(df_a)} records | Dataset B: {len(df_b)} records")

    # Step 2: Preprocess -> TF-IDF Block -> Extract 12 Features -> Predict
    print("[Step 2/5] Running Preprocessing, TF-IDF Blocking, Feature Extraction & ML Scoring...")
    output = run_entity_resolution(
        df_a_raw=df_a,
        df_b_raw=df_b,
        model_path="models/business_matcher.joblib",
        threshold=0.75,
        review_floor=0.35,
        top_k=20,
    )

    results_df = output["results_df"]
    unmatched_df = output["unmatched_a_df"]
    summary = output["summary"]

    print(f"           Shortlisted Candidate Pairs : {summary['candidate_pairs']}")
    print(f"           Confirmed Matches (p>=0.75) : {summary['predicted_matches']}")
    print(f"           Uncertain Review Queue      : {summary['uncertain_review']}")
    print(f"           Unmatched Singletons        : {summary['unmatched_a_entities']}")
    print(f"           Total Pipeline Runtime      : {summary['total_seconds']}s")

    # Step 3: Evaluate against Ground Truth
    print("\n[Step 3/5] Evaluating Predictions Against Sample Ground Truth...")
    gt_df = pd.read_csv(sample_gt_path)
    gt_map = {}
    for _, row in gt_df.iterrows():
        gt_map.setdefault(str(row["dataset_a_id"]).strip(), set()).add(str(row["dataset_b_id"]).strip())

    pairs = list(zip(results_df["dataset_a_id"], results_df["dataset_b_id"]))
    probs = results_df["match_probability"].values
    target_a_ids = set(output["clean_a"]["entity_id"])

    pair_metrics = compute_pairwise_metrics(pairs, probs, 0.75, gt_map)
    macro_f05 = compute_macro_f05(gt_map, pairs, probs, 0.75, target_a_ids)

    print(f"           Macro F0.5 Score  : {macro_f05:.4f}")
    print(f"           Pairwise Precision: {pair_metrics['precision']:.4f}")
    print(f"           Pairwise Recall   : {pair_metrics['recall']:.4f}")
    print(f"           Pairwise F1-Score : {pair_metrics['f1_score']:.4f}")

    # Step 4: Display Sample Demo Matches
    print("\n[Step 4/5] Sample Curated Business Matches:")
    demo_matches = results_df[
        results_df["dataset_a_id"].str.startswith("DEMO-A") & (results_df["prediction_status"] == "MATCH")
    ]
    for _, r in demo_matches.iterrows():
        print(
            f"           {r['business_name_a']}  <-->  {r['business_name_b']} "
            f"| Prob: {r['match_probability']:.4f} | {r['match_evidence']}"
        )

    # Step 5: Export Verified CSV Outputs
    print("\n[Step 5/5] Exporting CSV Deliverables...")
    matches_csv = os.path.join(output_dir, "demo_matched_results.csv")
    singletons_csv = os.path.join(output_dir, "demo_unmatched_entities.csv")
    results_df[results_df["prediction_status"] == "MATCH"].to_csv(matches_csv, index=False)
    unmatched_df.to_csv(singletons_csv, index=False)
    print(f"           Saved -> {matches_csv}")
    print(f"           Saved -> {singletons_csv}")
    print("\nPipeline execution finished successfully.")


if __name__ == "__main__":
    main()