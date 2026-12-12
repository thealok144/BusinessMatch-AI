import re
import unicodedata
from typing import Tuple, List
import pandas as pd

# Standard business legal suffixes across India, US, and Europe
COMPANY_SUFFIXES = (
    r"\b(pvt|ltd|limited|private|inc|incorporated|corp|corporation|"
    r"llc|llp|plc|sa|sarl|sas|gmbh|co|company|enterprises|enterprise)\b"
)

# Standard street abbreviation mappings
STREET_MAPPINGS = {
    r"\brd\b": "road",
    r"\bst\b": "street",
    r"\bave\b": "avenue",
    r"\bdr\b": "drive",
    r"\bln\b": "lane",
    r"\bblvd\b": "boulevard",
    r"\bpkwy\b": "parkway",
    r"\bopp\b": "opposite",
    r"\bnr\b": "near",
    r"\bdist\b": "district",
}

# Common column aliases so users can upload custom business CSVs easily
COLUMN_ALIASES = {
    "entity_id": ["entity_id", "id", "business_id", "record_id", "sno", "s_no"],
    "business_name": ["business_name", "name", "company_name", "company", "organization", "shop_name"],
    "business_address": ["business_address", "address", "full_address", "street_address", "location"],
    "country": ["country", "country_code", "nation", "region"],
    "city": ["city", "town", "district"],
    "phone": ["phone", "phone_number", "mobile", "contact", "telephone"],
    "postal_code": ["postal_code", "pincode", "pin_code", "zip", "zip_code", "postcode"],
}


def strip_accents(text: str) -> str:
    """Converts accented Latin characters (e.g., Café -> Cafe) while keeping non-Latin scripts intact."""
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def extract_legal_suffix(text: str) -> str:
    """Extracts normalized legal suffix (e.g., pvt, ltd, llc, sarl) if present."""
    if pd.isna(text) or not str(text).strip():
        return ""
    lowered = strip_accents(str(text)).lower()
    lowered = re.sub(r"[^\w\s]", " ", lowered)
    matches = re.findall(COMPANY_SUFFIXES, lowered)
    return " ".join(dict.fromkeys(matches))  # preserve order, remove duplicates


def clean_text(text: str, remove_suffixes: bool = True) -> str:
    """
    Standardizes business names and addresses:
    - Lowercases and strips Latin diacritics (Café -> cafe)
    - Removes punctuation
    - Optionally removes legal suffixes (Pvt Ltd, Inc, SARL)
    - Expands street abbreviations (Rd -> road, St -> street)
    - Collapses multiple spaces
    """
    if pd.isna(text):
        return ""
    text = strip_accents(str(text)).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    if remove_suffixes:
        text = re.sub(COMPANY_SUFFIXES, " ", text)
    for pattern, repl in STREET_MAPPINGS.items():
        text = re.sub(pattern, repl, text)
    return re.sub(r"\s+", " ", text).strip()


def clean_phone(phone: str) -> str:
    """Keeps only digits from phone numbers for exact/suffix comparison."""
    if pd.isna(phone):
        return ""
    return re.sub(r"\D", "", str(phone))


def validate_and_standardize_columns(
    df: pd.DataFrame, dataset_label: str = "Dataset", id_prefix: str = "REC"
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Validates an uploaded DataFrame, maps common column aliases to standard names,
    and returns (standardized_df, list_of_warnings).
    Raises ValueError if the file is empty or lacks a recognizable business name column.
    """
    if df is None or df.empty:
        raise ValueError(f"{dataset_label} is empty. Please upload a file containing at least one record.")

    df = df.copy()
    warnings: List[str] = []

    # Map lowercase column names to canonical names
    lower_to_actual = {col.strip().lower(): col for col in df.columns}
    rename_map = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in df.columns:
            continue
        for alias in aliases:
            if alias in lower_to_actual:
                rename_map[lower_to_actual[alias]] = canonical
                break

    if rename_map:
        df = df.rename(columns=rename_map)

    if "business_name" not in df.columns:
        raise ValueError(
            f"{dataset_label} is missing a required 'business_name' column. "
            f"Found columns: {list(df.columns)}"
        )

    if "entity_id" not in df.columns:
        df["entity_id"] = [f"{id_prefix}-{i+1:05d}" for i in range(len(df))]
        warnings.append(f"{dataset_label}: 'entity_id' column not found — auto-generated sequential IDs.")
    else:
        df["entity_id"] = df["entity_id"].astype(str).str.strip()
        if df["entity_id"].duplicated().any():
            dup_count = int(df["entity_id"].duplicated().sum())
            df["entity_id"] = [f"{eid}_{i}" for i, eid in enumerate(df["entity_id"])]
            warnings.append(f"{dataset_label}: Found {dup_count} duplicate entity_id values — disambiguated automatically.")

    if "business_address" not in df.columns:
        df["business_address"] = ""
        warnings.append(f"{dataset_label}: 'business_address' column not found — matching will rely on business names.")

    if "country" not in df.columns:
        df["country"] = "ALL"
        warnings.append(f"{dataset_label}: 'country' column not found — grouping all records under 'ALL'.")

    return df, warnings


def preprocess_dataframe(
    df: pd.DataFrame, dataset_label: str = "Dataset", id_prefix: str = "REC"
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Full validation + cleaning pipeline for a business dataset.
    Produces clean_name, clean_address, combined_text, legal_suffix, first_tok,
    and optional normalized fields (clean_city, clean_phone, clean_postal).
    """
    df, warnings = validate_and_standardize_columns(df, dataset_label=dataset_label, id_prefix=id_prefix)

    df["business_name"] = df["business_name"].fillna("").astype(str).str.strip()
    df["business_address"] = df["business_address"].fillna("").astype(str).str.strip()
    df["country"] = (
        df["country"]
        .fillna("UNKNOWN")
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"": "UNKNOWN", "NAN": "UNKNOWN", "NONE": "UNKNOWN"})
    )

    df["legal_suffix"] = df["business_name"].apply(extract_legal_suffix)
    df["clean_name"] = df["business_name"].apply(lambda x: clean_text(x, remove_suffixes=True))
    df["clean_address"] = df["business_address"].apply(lambda x: clean_text(x, remove_suffixes=False))

    # Optional columns if present in user CSV
    df["clean_city"] = df["city"].apply(lambda x: clean_text(x, remove_suffixes=False)) if "city" in df.columns else ""
    df["clean_phone"] = df["phone"].apply(clean_phone) if "phone" in df.columns else ""
    df["clean_postal"] = (
        df["postal_code"].fillna("").astype(str).str.replace(r"\s+", "", regex=True).str.upper()
        if "postal_code" in df.columns
        else ""
    )

    df["combined_text"] = (
        df["clean_name"] + " " + df["clean_address"] + " " + df["clean_city"]
    ).str.replace(r"\s+", " ", regex=True).str.strip()

    df["first_tok"] = df["clean_name"].apply(lambda x: x.split()[0] if len(x.split()) > 0 else "")

    return df, warnings
