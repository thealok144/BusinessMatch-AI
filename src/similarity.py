import re
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd
from rapidfuzz import fuzz

FEATURE_NAMES: List[str] = [
    "lev_name",
    "sort_name",
    "lev_addr",
    "sort_addr",
    "jaccard_combined",
    "first_word_match",
    "token_set_name",
    "tfidf_cosine",
    "numeric_jaccard",
    "legal_suffix_match",
    "city_similarity",
    "phone_match",
]

SUFFIX_CANONICAL = {
    "pvt": "private",
    "private": "private",
    "ltd": "limited",
    "limited": "limited",
    "inc": "incorporated",
    "incorporated": "incorporated",
    "corp": "corporation",
    "corporation": "corporation",
}


def _extract_numbers(text: str) -> set:
    return set(re.findall(r"\d+", text)) if text else set()


def _normalize_suffix_tokens(suffix_str: str) -> set:
    if not suffix_str:
        return set()
    return {SUFFIX_CANONICAL.get(tok, tok) for tok in suffix_str.split()}


def build_record_lookup(df: pd.DataFrame) -> Dict[str, dict]:
    """Converts a preprocessed DataFrame into a fast {entity_id: record_dict} lookup."""
    records = df.to_dict(orient="records")
    lookup = {}
    for r in records:
        r["_nums"] = _extract_numbers(f"{r.get('clean_name', '')} {r.get('clean_address', '')}")
        r["_tokens"] = set(str(r.get("combined_text", "")).split())
        r["_suffix_set"] = _normalize_suffix_tokens(str(r.get("legal_suffix", "")))
        lookup[r["entity_id"]] = r
    return lookup


def compute_pair_features(
    pairs: List[Tuple[str, str]],
    lookup_a: Dict[str, dict],
    lookup_b: Dict[str, dict],
    tfidf_scores: Optional[Dict[Tuple[str, str], float]] = None,
) -> np.ndarray:
    """
    Computes a (num_pairs, 12) float32 feature matrix for candidate pairs (a_id, b_id).
    Missing optional fields (city, phone) are encoded as np.nan so HistGradientBoostingClassifier
    learns optimal split directions natively.
    """
    n_pairs = len(pairs)
    feats = np.full((n_pairs, len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    if n_pairs == 0:
        return feats

    tfidf_scores = tfidf_scores or {}

    for idx, (a_id, b_id) in enumerate(pairs):
        r1 = lookup_a[a_id]
        r2 = lookup_b[b_id]

        n1 = r1.get("clean_name", "")
        n2 = r2.get("clean_name", "")
        a1 = r1.get("clean_address", "")
        a2 = r2.get("clean_address", "")

        # 1-4: Core RapidFuzz string similarities
        lev_name = fuzz.ratio(n1, n2) / 100.0
        sort_name = fuzz.token_sort_ratio(n1, n2) / 100.0
        lev_addr = (fuzz.ratio(a1, a2) / 100.0) if (a1 and a2) else 0.0
        sort_addr = (fuzz.token_sort_ratio(a1, a2) / 100.0) if (a1 and a2) else 0.0

        # 5: Word-level Jaccard on combined text
        t1 = r1.get("_tokens", set())
        t2 = r2.get("_tokens", set())
        jaccard = len(t1 & t2) / max(len(t1 | t2), 1)

        # 6: Exact first-token match
        ft1 = r1.get("first_tok", "")
        ft2 = r2.get("first_tok", "")
        first_word = 1.0 if (ft1 and ft1 == ft2) else 0.0

        # 7: Token-set ratio (handles subset/superset business names)
        token_set_name = fuzz.token_set_ratio(n1, n2) / 100.0

        # 8: Character 3-4 gram TF-IDF cosine similarity from blocking stage
        tfidf_cos = float(tfidf_scores.get((a_id, b_id), 0.0))

        # 9: Numeric token overlap (street number, PIN/ZIP code)
        nums1 = r1.get("_nums", set())
        nums2 = r2.get("_nums", set())
        if nums1 or nums2:
            num_jaccard = len(nums1 & nums2) / max(len(nums1 | nums2), 1)
        else:
            num_jaccard = 0.5  # neutral when neither record contains digits

        # 10: Legal entity suffix agreement
        s1_suf = r1.get("_suffix_set", set())
        s2_suf = r2.get("_suffix_set", set())
        if s1_suf and s2_suf:
            suffix_score = 1.0 if len(s1_suf & s2_suf) > 0 else 0.0
        else:
            suffix_score = 0.5  # neutral when one or both omit legal suffix

        # 11: Optional city similarity (NaN if city column absent)
        c1 = r1.get("clean_city", "")
        c2 = r2.get("clean_city", "")
        city_sim = (fuzz.token_sort_ratio(c1, c2) / 100.0) if (c1 and c2) else np.nan

        # 12: Optional phone match on last 8 digits (NaN if phone column absent)
        p1 = r1.get("clean_phone", "")
        p2 = r2.get("clean_phone", "")
        if len(p1) >= 7 and len(p2) >= 7:
            phone_sim = 1.0 if p1[-8:] == p2[-8:] else 0.0
        else:
            phone_sim = np.nan

        feats[idx] = [
            lev_name,
            sort_name,
            lev_addr,
            sort_addr,
            jaccard,
            first_word,
            token_set_name,
            tfidf_cos,
            num_jaccard,
            suffix_score,
            city_sim,
            phone_sim,
        ]

    return feats


def compute_features_dataframe(
    pairs: List[Tuple[str, str]],
    lookup_a: Dict[str, dict],
    lookup_b: Dict[str, dict],
    tfidf_scores: Optional[Dict[Tuple[str, str], float]] = None,
) -> pd.DataFrame:
    """Returns a labeled DataFrame of similarity features for inspection and UI explanations."""
    mat = compute_pair_features(pairs, lookup_a, lookup_b, tfidf_scores)
    return pd.DataFrame(mat, columns=FEATURE_NAMES)
