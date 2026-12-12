from typing import Dict, Set, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def generate_candidates(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    top_k: int = 20,
    min_similarity: float = 0.05,
    chunk_size: int = 500,
    partition_by_country: bool = True,
) -> Tuple[Dict[str, Set[str]], Dict[Tuple[str, str], float]]:
    """
    Memory-safe chunked character/subword TF-IDF blocking (char_wb, 3-4 grams).
    Returns:
      1. candidate_dict: {a_entity_id: set of shortlisted b_entity_ids}
      2. tfidf_scores: {(a_entity_id, b_entity_id): float cosine similarity}
    """
    candidate_dict: Dict[str, Set[str]] = {sid: set() for sid in df_a["entity_id"]}
    tfidf_scores: Dict[Tuple[str, str], float] = {}

    if df_a.empty or df_b.empty:
        return candidate_dict, tfidf_scores

    # Decide whether to partition by country or block globally
    a_countries = set(df_a["country"].unique())
    b_countries = set(df_b["country"].unique())
    use_country_blocks = (
        partition_by_country
        and "ALL" not in a_countries
        and "ALL" not in b_countries
        and len(a_countries & b_countries) > 0
    )

    if use_country_blocks:
        groups = []
        for country in a_countries:
            sub_a = df_a[df_a["country"] == country]
            sub_b = df_b[df_b["country"] == country]
            if not sub_a.empty and not sub_b.empty:
                groups.append((sub_a, sub_b))
    else:
        groups = [(df_a, df_b)]

    for sub_a, sub_b in groups:
        # Guard against empty text edge cases
        b_texts = sub_b["combined_text"].fillna("").astype(str)
        if (b_texts.str.strip() == "").all():
            continue

        vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 4),
            min_df=1,
            sublinear_tf=True,
        )
        b_vecs = vectorizer.fit_transform(b_texts)
        b_ids = sub_b["entity_id"].values

        a_records = sub_a[["entity_id", "combined_text"]].values
        for start_idx in range(0, len(a_records), chunk_size):
            chunk = a_records[start_idx : start_idx + chunk_size]
            chunk_ids = chunk[:, 0]
            chunk_texts = [str(t) if pd.notna(t) else "" for t in chunk[:, 1]]

            a_chunk_vecs = vectorizer.transform(chunk_texts)
            chunk_sims = cosine_similarity(a_chunk_vecs, b_vecs)

            for i, row in enumerate(chunk_sims):
                k = min(top_k, len(row))
                if k == 0:
                    continue
                top_idx = np.argpartition(row, -k)[-k:]
                a_id = chunk_ids[i]
                for idx in top_idx:
                    sim_val = float(row[idx])
                    if sim_val > min_similarity:
                        b_id = b_ids[idx]
                        candidate_dict[a_id].add(b_id)
                        tfidf_scores[(a_id, b_id)] = sim_val

    return candidate_dict, tfidf_scores


def compute_candidate_recall(
    candidate_dict: Dict[str, Set[str]],
    ground_truth_map: Dict[str, Set[str]],
    eval_ids: Optional[Set[str]] = None,
) -> Dict[str, float]:
    """
    Calculates blocking recall ceiling and average candidates per Dataset A entity.
    """
    target_ids = eval_ids if eval_ids is not None else set(candidate_dict.keys())
    total_true = 0
    retained_true = 0
    cand_counts = []

    for a_id in target_ids:
        true_set = set(ground_truth_map.get(a_id, set()))
        cand_set = candidate_dict.get(a_id, set())
        cand_counts.append(len(cand_set))
        total_true += len(true_set)
        retained_true += len(true_set & cand_set)

    recall = retained_true / total_true if total_true > 0 else 0.0
    avg_cands = float(np.mean(cand_counts)) if cand_counts else 0.0

    return {
        "total_true_matches": total_true,
        "retained_matches": retained_true,
        "candidate_recall": recall,
        "avg_candidates_per_entity": avg_cands,
    }
