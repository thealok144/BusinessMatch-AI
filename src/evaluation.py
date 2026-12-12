from typing import Dict, List, Set, Tuple
import numpy as np
import pandas as pd


def compute_pairwise_metrics(
    candidate_pairs: List[Tuple[str, str]],
    probabilities: np.ndarray,
    threshold: float,
    ground_truth_map: Dict[str, Set[str]],
) -> Dict[str, float]:
    """
    Computes pair-level TP, FP, FN, Precision, Recall, F1, and F0.5
    over the shortlisted candidate pairs.
    """
    tp = 0
    fp = 0
    predicted_positive_set: Set[Tuple[str, str]] = set()

    for (a_id, b_id), prob in zip(candidate_pairs, probabilities):
        if prob >= threshold:
            predicted_positive_set.add((a_id, b_id))
            if b_id in ground_truth_map.get(a_id, set()):
                tp += 1
            else:
                fp += 1

    # Total true positives across all evaluated Dataset A entities
    eval_a_ids = {a_id for a_id, _ in candidate_pairs} | set(ground_truth_map.keys())
    total_true_pairs = sum(len(ground_truth_map.get(a_id, set())) for a_id in eval_a_ids)
    fn = max(total_true_pairs - tp, 0)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    denom_f05 = 0.25 * precision + recall
    f05 = (1.25 * precision * recall / denom_f05) if denom_f05 > 0 else 0.0

    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "pairwise_f05": float(f05),
    }


def compute_macro_f05(
    ground_truth_map: Dict[str, Set[str]],
    candidate_pairs: List[Tuple[str, str]],
    probabilities: np.ndarray,
    threshold: float,
    target_a_ids: Set[str],
) -> float:
    """
    Computes the official entity-level Macro F0.5 metric across target_a_ids.
    Singletons (0 true matches) receive 1.0 if predicted empty, else 0.0.
    """
    preds: Dict[str, Set[str]] = {sid: set() for sid in target_a_ids}
    for (a_id, b_id), prob in zip(candidate_pairs, probabilities):
        if a_id in preds and prob >= threshold:
            preds[a_id].add(b_id)

    scores = []
    for sid in target_a_ids:
        true_set = set(ground_truth_map.get(sid, set()))
        pred_set = preds.get(sid, set())

        if len(true_set) == 0:
            scores.append(1.0 if len(pred_set) == 0 else 0.0)
            continue

        tp = len(pred_set & true_set)
        fp = len(pred_set - true_set)
        fn = len(true_set - pred_set)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

        denom = 0.25 * precision + recall
        f05 = (1.25 * precision * recall) / denom if denom > 0 else 0.0
        scores.append(f05)

    return float(np.mean(scores)) if scores else 0.0


def evaluate_exact_name_baseline(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    ground_truth_map: Dict[str, Set[str]],
    target_a_ids: Set[str],
) -> Dict[str, float]:
    """
    Baseline benchmark: predicts a match if and only if clean_name matches identically
    (and country matches when available). Used to benchmark ML gains in reports.
    """
    sub_a = df_a[df_a["entity_id"].isin(target_a_ids)].copy()
    sub_b = df_b[["entity_id", "clean_name", "country"]].copy()

    # Join on normalized clean_name
    merged = pd.merge(
        sub_a[["entity_id", "clean_name", "country"]],
        sub_b,
        on="clean_name",
        suffixes=("_a", "_b"),
    )
    # Filter empty names and enforce same country when country is specified
    merged = merged[merged["clean_name"].str.strip() != ""]
    same_country = (
        (merged["country_a"] == merged["country_b"])
        | (merged["country_a"] == "ALL")
        | (merged["country_b"] == "ALL")
    )
    merged = merged[same_country]

    baseline_pairs = list(zip(merged["entity_id_a"], merged["entity_id_b"]))
    baseline_probs = np.ones(len(baseline_pairs), dtype=np.float32)

    restricted_gt = {aid: ground_truth_map.get(aid, set()) for aid in target_a_ids}
    pair_metrics = compute_pairwise_metrics(baseline_pairs, baseline_probs, 0.5, restricted_gt)
    macro_f05 = compute_macro_f05(restricted_gt, baseline_pairs, baseline_probs, 0.5, target_a_ids)

    return {
        **pair_metrics,
        "macro_f05": macro_f05,
    }
