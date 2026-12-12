import pandas as pd
import numpy as np
import pytest

from src.preprocessing import clean_text, extract_legal_suffix, preprocess_dataframe
from src.candidate_generation import generate_candidates
from src.similarity import FEATURE_NAMES, build_record_lookup, compute_pair_features
from src.predict import run_entity_resolution
from src.evaluation import compute_macro_f05, compute_pairwise_metrics


def test_text_and_suffix_normalization():
    assert clean_text("Northstar Café") == "northstar cafe"
    assert clean_text("ABC Mobile Shop Pvt. Ltd.") == "abc mobile shop"
    assert extract_legal_suffix("ABC Mobile Shop Pvt. Ltd.") == "pvt ltd"
    assert clean_text("14 Mall Rd, Opp. SBI", remove_suffixes=False) == "14 mall road opposite sbi"


def test_input_validation_and_column_aliases():
    # Custom column aliases ('name', 'address') without 'entity_id' or 'country'
    df_custom = pd.DataFrame({
        "name": ["Kanpur Traders", "Lucknow Bakers"],
        "address": ["Civil Lines, Kanpur", "Hazratganj, Lucknow"],
    })
    clean_df, warnings = preprocess_dataframe(df_custom, dataset_label="Custom", id_prefix="C")
    assert len(clean_df) == 2
    assert list(clean_df["entity_id"]) == ["C-00001", "C-00002"]
    assert any("entity_id" in w for w in warnings)

    # Empty DataFrame should raise ValueError
    with pytest.raises(ValueError):
        preprocess_dataframe(pd.DataFrame(), dataset_label="Empty")

    # Missing business_name column should raise ValueError
    with pytest.raises(ValueError):
        preprocess_dataframe(pd.DataFrame({"random_col": [1, 2]}), dataset_label="BadCols")


def test_candidate_generation_and_features():
    df_a, _ = preprocess_dataframe(pd.DataFrame([
        {"entity_id": "A1", "business_name": "North Star Cafe", "business_address": "14 Mall Road, Kanpur", "country": "IN"},
        {"entity_id": "A2", "business_name": "Metro Book Depot", "business_address": "Gumti No 5, Kanpur", "country": "IN"},
    ]))
    df_b, _ = preprocess_dataframe(pd.DataFrame([
        {"entity_id": "B1", "business_name": "Northstar Café", "business_address": "14 Mall Rd, Kanpur", "country": "IN"},
        {"entity_id": "B2", "business_name": "Apex Electronics", "business_address": "Birhana Road, Kanpur", "country": "IN"},
    ]))

    cands, scores = generate_candidates(df_a, df_b, top_k=5, min_similarity=0.05)
    assert "B1" in cands["A1"]
    assert scores[("A1", "B1")] > 0.70

    lookup_a = build_record_lookup(df_a)
    lookup_b = build_record_lookup(df_b)
    feats = compute_pair_features([("A1", "B1")], lookup_a, lookup_b, scores)
    assert feats.shape == (1, len(FEATURE_NAMES))
    assert feats.dtype == np.float32
    assert feats[0, 0] > 0.90  # lev_name


def test_end_to_end_prediction_pipeline():
    df_a = pd.DataFrame([
        {"entity_id": "A1", "business_name": "North Star Cafe", "business_address": "14 Mall Road, Kanpur", "country": "INDIA"},
        {"entity_id": "A2", "business_name": "Kanpur Metro Book Depot", "business_address": "Gumti No 5, Kanpur", "country": "INDIA"},
    ])
    df_b = pd.DataFrame([
        {"entity_id": "B1", "business_name": "Northstar Café", "business_address": "14 Mall Rd, Kanpur", "country": "INDIA"},
        {"entity_id": "B2", "business_name": "Apex Electronics Kanpur", "business_address": "Birhana Road, Kanpur", "country": "INDIA"},
    ])

    out = run_entity_resolution(df_a, df_b, threshold=0.75, review_floor=0.35)
    res = out["results_df"]
    match_row = res[(res["dataset_a_id"] == "A1") & (res["dataset_b_id"] == "B1")]
    assert len(match_row) == 1
    assert match_row.iloc[0]["prediction_status"] == "MATCH"
    assert match_row.iloc[0]["match_probability"] >= 0.75
    assert "A2" in set(out["unmatched_a_df"]["entity_id"])


def test_macro_f05_singleton_penalty():
    gt_map = {"A1": {"B1"}, "A2": set()}  # A2 is a singleton
    pairs = [("A1", "B1"), ("A2", "B2")]

    # Case 1: Perfect prediction (A2 gets no match above threshold) -> Macro F0.5 = 1.0
    probs_perfect = np.array([0.95, 0.10])
    assert compute_macro_f05(gt_map, pairs, probs_perfect, 0.75, {"A1", "A2"}) == pytest.approx(1.0)

    # Case 2: False positive on singleton A2 -> A1 scores 1.0, A2 scores 0.0 -> Macro F0.5 = 0.5
    probs_fp = np.array([0.95, 0.85])
    assert compute_macro_f05(gt_map, pairs, probs_fp, 0.75, {"A1", "A2"}) == pytest.approx(0.5)

    pair_m = compute_pairwise_metrics(pairs, probs_perfect, 0.75, gt_map)
    assert pair_m["precision"] == 1.0
    assert pair_m["recall"] == 1.0
