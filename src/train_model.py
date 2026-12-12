import os
import gc
import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.preprocessing import preprocess_dataframe
from src.candidate_generation import generate_candidates, compute_candidate_recall
from src.similarity import FEATURE_NAMES, build_record_lookup, compute_pair_features
from src.evaluation import (
    compute_pairwise_metrics,
    compute_macro_f05,
    evaluate_exact_name_baseline,
)


def train_and_evaluate(
    raw_dir: str = "data/raw",
    model_output_path: str = "models/business_matcher.joblib",
    report_output_path: str = "outputs/validation_report.json",
    n_entities: int = 50000,
    top_k: int = 20,
    min_similarity: float = 0.05,
    random_state: int = 42,
) -> dict:
    total_start = time.time()
    os.makedirs(os.path.dirname(model_output_path), exist_ok=True)
    os.makedirs(os.path.dirname(report_output_path), exist_ok=True)

    print("=" * 60)
    print("BUSINESSMATCH AI — PHASE 7 MODEL TRAINING & EVALUATION")
    print("=" * 60)

    # 1. Load Ground Truth & create entity-grouped 80/20 split (zero leakage)
    print(f"[1/6] Loading ground truth and sampling {n_entities:,} Source 1 entities...")
    gt = pd.read_csv(os.path.join(raw_dir, "train_ground_truth.tsv"), sep="\t")
    gt_sample = gt.sample(n=min(n_entities, len(gt)), random_state=random_state).copy()
    del gt
    gc.collect()

    gt_sample["matched_entity_ids"] = gt_sample["matched_entity_ids"].fillna("")
    sample_gt_map = {
        row["source1_entity_id"]: set(
            x.strip() for x in str(row["matched_entity_ids"]).split(",") if x.strip()
        )
        for _, row in gt_sample.iterrows()
    }

    needed_tgt_ids = {m for matches in sample_gt_map.values() for m in matches}

    rng = np.random.default_rng(random_state)
    all_s1_ids = np.array(list(sample_gt_map.keys()))
    rng.shuffle(all_s1_ids)

    split_idx = int(len(all_s1_ids) * 0.8)
    train_ids = set(all_s1_ids[:split_idx])
    val_ids = set(all_s1_ids[split_idx:])
    print(f"      Train Source 1 entities: {len(train_ids):,} | Val Source 1 entities: {len(val_ids):,}")

    # 2. Load & preprocess matching records from Source 1, Source 2, Source 3
    print("[2/6] Loading and normalizing Source 1, Source 2, and Source 3 records...")
    tr1 = pd.read_csv(os.path.join(raw_dir, "train_source1.tsv"), sep="\t")
    s1_sub = tr1[tr1["entity_id"].isin(sample_gt_map.keys())].copy()
    del tr1
    gc.collect()
    s1_clean, _ = preprocess_dataframe(s1_sub, "Train Source 1", "S1")
    del s1_sub

    tr2 = pd.read_csv(os.path.join(raw_dir, "train_source2.tsv"), sep="\t")
    s2_sub = tr2[tr2["entity_id"].isin(needed_tgt_ids)].copy()
    del tr2
    gc.collect()
    s2_clean, _ = preprocess_dataframe(s2_sub, "Train Source 2", "S2")
    del s2_sub

    tr3 = pd.read_csv(os.path.join(raw_dir, "train_source3.tsv"), sep="\t")
    s3_sub = tr3[tr3["entity_id"].isin(needed_tgt_ids)].copy()
    del tr3
    gc.collect()
    s3_clean, _ = preprocess_dataframe(s3_sub, "Train Source 3", "S3")
    del s3_sub

    targets_clean = pd.concat([s2_clean, s3_clean], ignore_index=True)
    del s2_clean, s3_clean
    gc.collect()
    print(f"      Target candidate pool size: {len(targets_clean):,} records")

    # 3. Candidate Generation (TF-IDF Blocking)
    print(f"[3/6] Running character 3-4 gram TF-IDF blocking (top_k={top_k})...")
    t_block = time.time()
    s1_train = s1_clean[s1_clean["entity_id"].isin(train_ids)]
    s1_val = s1_clean[s1_clean["entity_id"].isin(val_ids)]

    train_cands, train_tfidf = generate_candidates(
        s1_train, targets_clean, top_k=top_k, min_similarity=min_similarity
    )
    val_cands, val_tfidf = generate_candidates(
        s1_val, targets_clean, top_k=top_k, min_similarity=min_similarity
    )
    blocking_time = time.time() - t_block

    val_gt_map = {sid: sample_gt_map[sid] for sid in val_ids}
    blocking_stats = compute_candidate_recall(val_cands, val_gt_map, eval_ids=val_ids)
    print(
        f"      Validation Blocking Recall: {blocking_stats['candidate_recall']:.2%} "
        f"({blocking_stats['retained_matches']}/{blocking_stats['total_true_matches']}) "
        f"| Avg Cands/Entity: {blocking_stats['avg_candidates_per_entity']:.2f}"
    )

    # 4. Pairwise Similarity Feature Extraction
    print("[4/6] Extracting 12 pairwise similarity features...")
    s1_lookup = build_record_lookup(s1_clean)
    tgt_lookup = build_record_lookup(targets_clean)

    train_pairs = []
    y_train = []
    for s1_id, cands in train_cands.items():
        true_set = sample_gt_map.get(s1_id, set())
        # Ensure all ground truth positives are included in training pairs
        combined_cands = set(cands) | {t for t in true_set if t in tgt_lookup}
        for c_id in combined_cands:
            if c_id in tgt_lookup:
                train_pairs.append((s1_id, c_id))
                y_train.append(1 if c_id in true_set else 0)

    y_train_arr = np.array(y_train, dtype=np.int32)
    X_train = compute_pair_features(train_pairs, s1_lookup, tgt_lookup, train_tfidf)
    print(
        f"      Training pairs: {len(train_pairs):,} "
        f"(Positives: {int(y_train_arr.sum()):,}, Negatives: {int(len(y_train_arr) - y_train_arr.sum()):,})"
    )

    # 5. Train HistGradientBoostingClassifier
    print("[5/6] Training HistGradientBoostingClassifier...")
    t_train = time.time()
    clf = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        random_state=random_state,
    )
    clf.fit(X_train, y_train_arr)
    train_time = time.time() - t_train

    # 6. Validation Evaluation, Threshold Optimization & Exact-Name Baseline Comparison
    print("[6/6] Evaluating on validation split and sweeping thresholds for Macro F0.5...")
    val_pairs = []
    for s1_id in val_ids:
        for c_id in val_cands.get(s1_id, set()):
            if c_id in tgt_lookup:
                val_pairs.append((s1_id, c_id))

    X_val = compute_pair_features(val_pairs, s1_lookup, tgt_lookup, val_tfidf)
    val_probs = clf.predict_proba(X_val)[:, 1]

    best_thresh = 0.60
    best_macro_f05 = -1.0
    threshold_curve = []

    for t in np.arange(0.30, 0.86, 0.05):
        t_val = round(float(t), 2)
        m_f05 = compute_macro_f05(val_gt_map, val_pairs, val_probs, t_val, val_ids)
        threshold_curve.append({"threshold": t_val, "macro_f05": round(m_f05, 4)})
        print(f"      Threshold {t_val:.2f} -> Macro F0.5: {m_f05:.4f}")
        if m_f05 > best_macro_f05:
            best_macro_f05 = m_f05
            best_thresh = t_val

    ml_pair_metrics = compute_pairwise_metrics(val_pairs, val_probs, best_thresh, val_gt_map)
    baseline_metrics = evaluate_exact_name_baseline(s1_clean, targets_clean, val_gt_map, val_ids)

    total_time = time.time() - total_start

    report = {
        "dataset_split": f"Entity-grouped 80/20 split of {n_entities:,} Source 1 entities (Train: {len(train_ids):,}, Val: {len(val_ids):,})",
        "feature_names": FEATURE_NAMES,
        "blocking_params": {"top_k": top_k, "min_similarity": min_similarity},
        "blocking_metrics": blocking_stats,
        "optimal_threshold": best_thresh,
        "ml_validation_metrics": {
            "macro_f05": round(best_macro_f05, 4),
            **{k: round(v, 4) if isinstance(v, float) else v for k, v in ml_pair_metrics.items()},
        },
        "exact_name_baseline_metrics": {
            k: round(v, 4) if isinstance(v, float) else v for k, v in baseline_metrics.items()
        },
        "threshold_sweep": threshold_curve,
        "runtime_seconds": {
            "blocking": round(blocking_time, 2),
            "model_training": round(train_time, 2),
            "total_pipeline": round(total_time, 2),
        },
    }

    artifact = {
        "model": clf,
        "feature_names": FEATURE_NAMES,
        "optimal_threshold": best_thresh,
        "blocking_params": {"top_k": top_k, "min_similarity": min_similarity},
        "validation_report": report,
    }
    joblib.dump(artifact, model_output_path)

    with open(report_output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY (ML PIPELINE vs EXACT-NAME BASELINE)")
    print("=" * 60)
    print(f"Optimal Threshold       : {best_thresh:.2f}")
    print(f"ML Macro F0.5           : {report['ml_validation_metrics']['macro_f05']:.4f}  (Baseline: {report['exact_name_baseline_metrics']['macro_f05']:.4f})")
    print(f"ML Pairwise Precision   : {report['ml_validation_metrics']['precision']:.4f}  (Baseline: {report['exact_name_baseline_metrics']['precision']:.4f})")
    print(f"ML Pairwise Recall      : {report['ml_validation_metrics']['recall']:.4f}  (Baseline: {report['exact_name_baseline_metrics']['recall']:.4f})")
    print(f"ML Pairwise F1-Score    : {report['ml_validation_metrics']['f1_score']:.4f}  (Baseline: {report['exact_name_baseline_metrics']['f1_score']:.4f})")
    print(f"ML Pairwise F0.5-Score  : {report['ml_validation_metrics']['pairwise_f05']:.4f}  (Baseline: {report['exact_name_baseline_metrics']['pairwise_f05']:.4f})")
    print(f"False Positives / Negs  : FP={report['ml_validation_metrics']['fp']}, FN={report['ml_validation_metrics']['fn']}")
    print(f"Saved trained model     -> {model_output_path}")
    print(f"Saved metrics report    -> {report_output_path}")

    return report


if __name__ == "__main__":
    train_and_evaluate()
