import os
import pandas as pd


def build_sample_datasets(
    raw_dir: str = "data/raw",
    sample_dir: str = "data/sample",
    n_entities: int = 120,
    random_state: int = 42,
) -> None:
    """
    Creates lightweight CSV sample datasets (dataset_a.csv, dataset_b.csv,
    and sample_ground_truth.csv) from raw challenge files plus curated Indian/global
    edge-case records so the web app and test suite run fast out of the box.
    """
    os.makedirs(sample_dir, exist_ok=True)

    gt_path = os.path.join(raw_dir, "train_ground_truth.tsv")
    s1_path = os.path.join(raw_dir, "train_source1.tsv")
    s2_path = os.path.join(raw_dir, "train_source2.tsv")
    s3_path = os.path.join(raw_dir, "train_source3.tsv")

    print("Reading ground truth sample...")
    gt = pd.read_csv(gt_path, sep="\t")
    gt["matched_entity_ids"] = gt["matched_entity_ids"].fillna("")

    # Pick a balanced mix: 100 matched entities + 20 singletons (0 matches)
    matched_gt = gt[gt["matched_entity_ids"] != ""].sample(n=100, random_state=random_state)
    singleton_gt = gt[gt["matched_entity_ids"] == ""].sample(n=20, random_state=random_state)
    gt_sub = pd.concat([matched_gt, singleton_gt], ignore_index=True)

    gt_map = {}
    needed_tgt_ids = set()
    for _, row in gt_sub.iterrows():
        s1_id = row["source1_entity_id"]
        matches = [m.strip() for m in str(row["matched_entity_ids"]).split(",") if m.strip()]
        gt_map[s1_id] = matches
        needed_tgt_ids.update(matches)

    print("Extracting matching rows from train_source1, train_source2, train_source3...")
    s1 = pd.read_csv(s1_path, sep="\t")
    s1_sub = s1[s1["entity_id"].isin(gt_map.keys())].copy()

    s2 = pd.read_csv(s2_path, sep="\t")
    s2_sub = s2[s2["entity_id"].isin(needed_tgt_ids)].copy()

    s3 = pd.read_csv(s3_path, sep="\t")
    s3_sub = s3[s3["entity_id"].isin(needed_tgt_ids)].copy()

    # Add 25 random hard-negatives / extra distractors into Dataset B
    extra_s2 = s2[~s2["entity_id"].isin(needed_tgt_ids)].sample(n=15, random_state=random_state)
    extra_s3 = s3[~s3["entity_id"].isin(needed_tgt_ids)].sample(n=10, random_state=random_state)
    tgt_sub = pd.concat([s2_sub, s3_sub, extra_s2, extra_s3], ignore_index=True)

    # Add curated Indian & international demo cases for viva demonstrations
    demo_a = pd.DataFrame([
        {
            "entity_id": "DEMO-A-01",
            "business_name": "North Star Cafe",
            "business_address": "14 Mall Road, Civil Lines, Kanpur, UP",
            "country": "INDIA",
        },
        {
            "entity_id": "DEMO-A-02",
            "business_name": "ABC Mobile Shop Pvt Ltd",
            "business_address": "22 Hazratganj Main Rd, Lucknow, UP",
            "country": "INDIA",
        },
        {
            "entity_id": "DEMO-A-03",
            "business_name": "Ganga Sweets & Bakers",
            "business_address": "Swaroop Nagar, Kanpur, Uttar Pradesh",
            "country": "INDIA",
        },
        {
            "entity_id": "DEMO-A-04",
            "business_name": "Lumiere Boulangerie SARL",
            "business_address": "18 Rue de Rivoli, Paris",
            "country": "FRANCE",
        },
        {
            "entity_id": "DEMO-A-05",
            "business_name": "Kanpur Metro Book Depot",
            "business_address": "Gumti No 5, Kanpur, UP",
            "country": "INDIA",
        },
    ])

    demo_b = pd.DataFrame([
        {
            "entity_id": "DEMO-B-01",
            "business_name": "Northstar Café",
            "business_address": "14 Mall Rd, Civil Lines, Kanpur",
            "country": "INDIA",
        },
        {
            "entity_id": "DEMO-B-02",
            "business_name": "ABC Mobiles Private Limited",
            "business_address": "22 Hazratganj Road, Lucknow",
            "country": "INDIA",
        },
        {
            "entity_id": "DEMO-B-03",
            "business_name": "Ganga Sweet House",
            "business_address": "Opp. Motijheel, Swaroop Nagar, Kanpur",
            "country": "INDIA",
        },
        {
            "entity_id": "DEMO-B-04",
            "business_name": "Lumière Boulangerie",
            "business_address": "18 R. de Rivoli, Paris",
            "country": "FRANCE",
        },
        {
            "entity_id": "DEMO-B-05",
            "business_name": "Apex Electronics Kanpur",
            "business_address": "Birhana Road, Kanpur, UP",
            "country": "INDIA",
        },
    ])

    demo_gt_pairs = [
        ("DEMO-A-01", "DEMO-B-01"),
        ("DEMO-A-02", "DEMO-B-02"),
        ("DEMO-A-03", "DEMO-B-03"),
        ("DEMO-A-04", "DEMO-B-04"),
    ]

    dataset_a = pd.concat([s1_sub, demo_a], ignore_index=True)
    dataset_b = pd.concat([tgt_sub, demo_b], ignore_index=True)

    # Build flat pairwise ground truth table for easy evaluation
    gt_rows = []
    for s1_id, matches in gt_map.items():
        for m_id in matches:
            gt_rows.append({"dataset_a_id": s1_id, "dataset_b_id": m_id, "label": 1})
    for a_id, b_id in demo_gt_pairs:
        gt_rows.append({"dataset_a_id": a_id, "dataset_b_id": b_id, "label": 1})

    sample_gt_df = pd.DataFrame(gt_rows)

    dataset_a.to_csv(os.path.join(sample_dir, "sample_dataset_a.csv"), index=False)
    dataset_b.to_csv(os.path.join(sample_dir, "sample_dataset_b.csv"), index=False)
    sample_gt_df.to_csv(os.path.join(sample_dir, "sample_ground_truth.csv"), index=False)

    print(f"Saved {len(dataset_a)} rows -> {sample_dir}/sample_dataset_a.csv")
    print(f"Saved {len(dataset_b)} rows -> {sample_dir}/sample_dataset_b.csv")
    print(f"Saved {len(sample_gt_df)} true pairs -> {sample_dir}/sample_ground_truth.csv")


if __name__ == "__main__":
    build_sample_datasets()
