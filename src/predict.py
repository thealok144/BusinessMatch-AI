import os
import time
from typing import Dict, Any, Optional
import joblib
import numpy as np
import pandas as pd

from src.preprocessing import preprocess_dataframe
from src.candidate_generation import generate_candidates
from src.similarity import FEATURE_NAMES, build_record_lookup, compute_pair_features


def load_model_artifact(model_path: str = "models/business_matcher.joblib") -> Dict[str, Any]:
    """Loads the trained HistGradientBoostingClassifier and metadata bundle."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. Run 'python3 -m src.train_model' first."
        )
    return joblib.load(model_path)


def _build_evidence_summary(row: pd.Series) -> str:
    """Creates a plain-English explanation of why two business records matched or differed."""
    reasons = []
    if row["lev_name"] >= 0.90 or row["token_set_name"] >= 0.92:
        reasons.append(f"Strong name similarity ({row['lev_name']:.0%})")
    elif row["lev_name"] >= 0.70:
        reasons.append(f"Moderate name similarity ({row['lev_name']:.0%})")
    else:
        reasons.append(f"Weak name similarity ({row['lev_name']:.0%})")

    if row["sort_addr"] >= 0.80:
        reasons.append(f"Strong address match ({row['sort_addr']:.0%})")
    elif row["sort_addr"] >= 0.50:
        reasons.append(f"Partial address overlap ({row['sort_addr']:.0%})")

    if row["numeric_jaccard"] == 1.0:
        reasons.append("Exact street/PIN number match")
    elif row["numeric_jaccard"] == 0.0:
        reasons.append("Different street/PIN numbers")

    if row["legal_suffix_match"] == 1.0:
        reasons.append("Matching legal entity type")
    elif row["legal_suffix_match"] == 0.0:
        reasons.append("Different legal entity type")

    if pd.notna(row.get("phone_match")) and row["phone_match"] == 1.0:
        reasons.append("Exact phone match")

    return " | ".join(reasons)


def run_entity_resolution(
    df_a_raw: pd.DataFrame,
    df_b_raw: pd.DataFrame,
    model_path: str = "models/business_matcher.joblib",
    threshold: Optional[float] = None,
    review_floor: float = 0.35,
    top_k: int = 20,
    min_similarity: float = 0.05,
) -> Dict[str, Any]:
    """
    Executes the complete BusinessMatch AI inference pipeline on two DataFrames.
    Returns a dictionary containing:
      - results_df: Pairwise predictions with original fields, probabilities, status, and evidence
      - unmatched_a_df: Dataset A records with no MATCH above threshold (singletons)
      - clean_a, clean_b: Preprocessed DataFrames
      - warnings: List of preprocessing/validation messages
      - summary: Runtime and count statistics
    """
    t_start = time.time()
    artifact = load_model_artifact(model_path)
    clf = artifact["model"]
    active_threshold = float(threshold) if threshold is not None else float(artifact["optimal_threshold"])
    review_floor = min(float(review_floor), active_threshold)

    # 1. Validate & preprocess inputs
    clean_a, warn_a = preprocess_dataframe(df_a_raw, dataset_label="Dataset A", id_prefix="A")
    clean_b, warn_b = preprocess_dataframe(df_b_raw, dataset_label="Dataset B", id_prefix="B")
    warnings = warn_a + warn_b

    # 2. Candidate generation via character/subword TF-IDF blocking
    t_block = time.time()
    candidate_dict, tfidf_scores = generate_candidates(
        clean_a, clean_b, top_k=top_k, min_similarity=min_similarity
    )
    block_time = time.time() - t_block

    lookup_a = build_record_lookup(clean_a)
    lookup_b = build_record_lookup(clean_b)

    pairs = []
    for a_id in clean_a["entity_id"]:
        for b_id in candidate_dict.get(a_id, set()):
            if b_id in lookup_b:
                pairs.append((a_id, b_id))

    if not pairs:
        empty_cols = [
            "dataset_a_id",
            "dataset_b_id",
            "business_name_a",
            "business_name_b",
            "business_address_a",
            "business_address_b",
            "country_a",
            "country_b",
            "match_probability",
            "prediction_status",
            "human_decision",
            "match_evidence",
            *FEATURE_NAMES,
        ]
        return {
            "results_df": pd.DataFrame(columns=empty_cols),
            "unmatched_a_df": clean_a[["entity_id", "business_name", "business_address", "country"]].copy(),
            "clean_a": clean_a,
            "clean_b": clean_b,
            "warnings": warnings,
            "summary": {
                "dataset_a_rows": len(clean_a),
                "dataset_b_rows": len(clean_b),
                "candidate_pairs": 0,
                "predicted_matches": 0,
                "uncertain_review": 0,
                "non_matches": 0,
                "unmatched_a_entities": len(clean_a),
                "threshold_used": active_threshold,
                "review_floor_used": review_floor,
                "blocking_seconds": round(block_time, 3),
                "total_seconds": round(time.time() - t_start, 3),
            },
        }

    # 3. Pairwise similarity features & ML scoring
    X_pairs = compute_pair_features(pairs, lookup_a, lookup_b, tfidf_scores)
    probs = clf.predict_proba(X_pairs)[:, 1]

    rows = []
    for (a_id, b_id), prob, feat_vec in zip(pairs, probs, X_pairs):
        r1 = lookup_a[a_id]
        r2 = lookup_b[b_id]
        p_float = float(prob)

        if p_float >= active_threshold:
            status = "MATCH"
            human_dec = "Accepted (Auto)"
        elif p_float >= review_floor:
            status = "UNCERTAIN_REVIEW"
            human_dec = "Pending Review"
        else:
            status = "NON_MATCH"
            human_dec = "Rejected (Auto)"

        row_dict = {
            "dataset_a_id": a_id,
            "dataset_b_id": b_id,
            "business_name_a": r1["business_name"],
            "business_name_b": r2["business_name"],
            "business_address_a": r1["business_address"],
            "business_address_b": r2["business_address"],
            "country_a": r1["country"],
            "country_b": r2["country"],
            "match_probability": round(p_float, 4),
            "prediction_status": status,
            "human_decision": human_dec,
        }
        for fname, fval in zip(FEATURE_NAMES, feat_vec):
            row_dict[fname] = None if np.isnan(fval) else round(float(fval), 4)
        rows.append(row_dict)

    results_df = pd.DataFrame(rows)
    results_df["match_evidence"] = results_df.apply(_build_evidence_summary, axis=1)

    # Sort highest probability first
    results_df = results_df.sort_values(
        by=["match_probability", "dataset_a_id"], ascending=[False, True]
    ).reset_index(drop=True)

    # Identify Dataset A entities with zero confirmed matches (singletons)
    matched_a_ids = set(results_df.loc[results_df["prediction_status"] == "MATCH", "dataset_a_id"])
    unmatched_a_df = (
        clean_a[~clean_a["entity_id"].isin(matched_a_ids)][
            ["entity_id", "business_name", "business_address", "country"]
        ]
        .copy()
        .reset_index(drop=True)
    )

    total_time = time.time() - t_start
    summary = {
        "dataset_a_rows": len(clean_a),
        "dataset_b_rows": len(clean_b),
        "candidate_pairs": len(results_df),
        "predicted_matches": int((results_df["prediction_status"] == "MATCH").sum()),
        "uncertain_review": int((results_df["prediction_status"] == "UNCERTAIN_REVIEW").sum()),
        "non_matches": int((results_df["prediction_status"] == "NON_MATCH").sum()),
        "unmatched_a_entities": len(unmatched_a_df),
        "threshold_used": active_threshold,
        "review_floor_used": review_floor,
        "blocking_seconds": round(block_time, 3),
        "total_seconds": round(total_time, 3),
    }

    return {
        "results_df": results_df,
        "unmatched_a_df": unmatched_a_df,
        "clean_a": clean_a,
        "clean_b": clean_b,
        "warnings": warnings,
        "summary": summary,
    }
