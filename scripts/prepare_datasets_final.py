"""Data preparation pipeline for FOMC documents and VIX market data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DOC_DIR = BASE_DIR / "archive" / "documents_by_type"
COMM_PATH = BASE_DIR / "fed-statement-scraping-master" / "fed-statement-scraping-master" / "communications.csv"
VIX_PATH = BASE_DIR / "archive" / "VIX_History.csv"
OUTPUT_DIR = BASE_DIR / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def to_datetime(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True)


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("\u00a0", " ").replace("\r", " ")
    text = text.replace("\n", " ").replace("\t", " ")
    text = text.replace("  ", " ")
    return text.strip()


def standardize_labels(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans and merges synonymous document labels.
    e.g., 'Minute', 'minutes' -> 'meeting_minutes'
    """
    # 1. Normalize to lowercase and strip whitespace
    df["document_kind"] = df["document_kind"].astype(str).str.lower().str.strip()

    # 2. Define Mapping Rules (Key = original/messy, Value = standardized)
    label_map = {
        # Minutes
        "minute": "meeting_minutes",
        "minutes": "meeting_minutes",
        "meeting_minutes": "meeting_minutes",

        # Statements
        "statement": "fomc_statement",
        "statements": "fomc_statement",
        "fomc_statements": "fomc_statement",
        "fomc_statement": "fomc_statement",

        # Transcripts
        "transcript": "transcript",
        "transcripts": "transcript",
        "meeting_transcripts": "transcript",

        # Agendas
        "agenda": "agenda",
        "agendas": "agenda",
        "meeting_agendas": "agenda",

        # Beige Books
        "beige_book": "beige_book",
        "beige_books": "beige_book",

        # Speeches
        "speech": "speech",
        "speeches": "speech",

        # Press Conferences
        "press_conference": "press_conference",
        "press_conferences": "press_conference",

        # Miscellaneous / Other
        "miscellaneous": "other",
        "unknown": "other"
    }

    # 3. Apply Mapping
    # If a label is not in the map, keep it as is (or map to 'other' if you prefer strictness)
    df["document_kind"] = df["document_kind"].map(lambda x: label_map.get(x, x))

    # 4. Optional: Group very rare labels into 'other'
    # (Prevent model crash on classes with only 1 or 2 samples)
    counts = df["document_kind"].value_counts()
    rare_labels = counts[counts < 10].index
    if len(rare_labels) > 0:
        print(f"Warning: Grouping rare labels into 'other': {list(rare_labels)}")
        df.loc[df["document_kind"].isin(rare_labels), "document_kind"] = "other"

    return df


def load_archive_documents(doc_dir: Path) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for csv_path in sorted(doc_dir.glob("*.csv")):
        df = pd.read_csv(csv_path)
        if "text" not in df.columns:
            raise ValueError(f"Missing 'text' column in {csv_path.name}")
        df = df.rename(columns=str.lower)
        # Initial label from filename
        df["document_kind"] = csv_path.stem
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    combined["meeting_date"] = to_datetime(combined.get("meeting_date"))
    combined["release_date"] = to_datetime(combined.get("release_date"))
    combined["text"] = combined["text"].map(clean_text)
    combined["source"] = "archive_split"
    return combined


def load_communications(comm_path: Path) -> pd.DataFrame:
    comms = pd.read_csv(comm_path)
    comms = comms.rename(
        columns={
            "Date": "meeting_date",
            "Release Date": "release_date",
            "Type": "document_kind",
            "Text": "text",
        }
    )
    comms["meeting_date"] = to_datetime(comms["meeting_date"])
    comms["release_date"] = to_datetime(comms["release_date"])
    comms["text"] = comms["text"].map(clean_text)
    comms["source"] = "communications_scrape"
    return comms


def build_doc_id(row: pd.Series) -> str:
    meeting = row["meeting_date"]
    release = row["release_date"]
    meeting_str = "unknown"
    release_str = "unknown"
    if pd.notna(meeting):
        meeting_str = meeting.strftime("%Y%m%d")
    if pd.notna(release):
        release_str = release.strftime("%Y%m%d")
    # Ensure document_kind is clean before using it in ID
    kind = str(row['document_kind']).replace(" ", "_")
    return f"{kind}_{meeting_str}_{release_str}"


def enrich_text_features(df: pd.DataFrame) -> pd.DataFrame:
    df["char_len"] = df["text"].str.len().fillna(0)
    df["word_count"] = df["text"].str.split().map(lambda x: len(x) if isinstance(x, list) else 0)
    df["avg_word_len"] = df["char_len"].replace(0, np.nan) / df["word_count"].replace(0, np.nan)
    df["avg_word_len"] = df["avg_word_len"].fillna(0)
    df["meeting_year"] = df["meeting_date"].dt.year
    df["meeting_month"] = df["meeting_date"].dt.month
    df["release_year"] = df["release_date"].dt.year
    df["release_month"] = df["release_date"].dt.month
    return df


def load_vix(vix_path: Path) -> pd.DataFrame:
    vix = pd.read_csv(vix_path)
    vix = vix.rename(columns=str.lower)
    if "date" not in vix.columns:
        raise ValueError("Expected 'DATE' column in VIX CSV")
    vix["date"] = pd.to_datetime(vix["date"], format="%m/%d/%Y", errors="coerce")
    # Drop any accidental duplicate columns named 'date'
    vix = vix.loc[:, ~vix.columns.duplicated()]
    vix = vix.sort_values("date").dropna(subset=["date", "close"]).reset_index(drop=True)

    # Forward-looking series used only for labeling (not as features)
    future_close = vix["close"].shift(-1)
    future_change = future_close - vix["close"]
    threshold = future_change.abs().std(skipna=True)
    vix["vol_spike"] = (future_change.abs() >= threshold).astype(int)

    # Lagged features (available prior to release)
    vix["vix_prev_close"] = vix["close"].shift(1)
    vix["vix_5d_mean"] = vix["close"].rolling(window=5, min_periods=1).mean().shift(1)
    vix["vix_5d_std"] = vix["close"].rolling(window=5, min_periods=1).std().shift(1)
    vix["vix_21d_std"] = vix["close"].rolling(window=21, min_periods=5).std().shift(1)
    vix["vix_trend_5d"] = (
        (vix["close"] - vix["close"].shift(5)) / vix["close"].shift(5)
    )
    vix["vix_return_1d"] = (vix["close"] / vix["close"].shift(1) - 1.0)

    feature_cols = [
        "date",
        "close",
        "vix_prev_close",
        "vix_5d_mean",
        "vix_5d_std",
        "vix_21d_std",
        "vix_trend_5d",
        "vix_return_1d",
        "vol_spike",
    ]
    vix = vix[feature_cols]
    return vix


def merge_market_features(docs: pd.DataFrame, vix: pd.DataFrame) -> pd.DataFrame:
    merged = docs.copy()
    keyed = merged.dropna(subset=["release_date"]).copy()
    unkeyed = merged[merged["release_date"].isna()].copy()

    if keyed.empty:
        return merged

    keyed = keyed.sort_values("release_date")
    keyed["release_date_floor"] = keyed["release_date"].dt.tz_convert(None)
    vix = vix.sort_values("date")
    market_cols = [
        "close", # becomes vix_close
        "vix_prev_close",
        "vix_5d_mean",
        "vix_5d_std",
        "vix_21d_std",
        "vix_trend_5d",
        "vix_return_1d",
        "vol_spike",
    ]
    keyed = pd.merge_asof(
        keyed,
        vix[["date", *market_cols]],
        left_on="release_date_floor",
        right_on="date",
        direction="backward",
    )
    keyed = keyed.rename(columns={"close": "vix_close"})
    combined = pd.concat([keyed, unkeyed], ignore_index=True)
    return combined


def persist_metadata(df: pd.DataFrame, output_path: Path) -> None:
    meta = {
        "row_count": len(df),
        "columns": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "label_distribution": df["document_kind"].value_counts().to_dict(),
        "source_files": [
            str(DOC_DIR),
            str(COMM_PATH),
            str(VIX_PATH),
        ],
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main(sample_frac: float = 1.0) -> None:
    print("Loading documents...")
    archive_docs = load_archive_documents(DOC_DIR)
    comm_docs = load_communications(COMM_PATH)
    docs = pd.concat([archive_docs, comm_docs], ignore_index=True)

    # --- NEW STEP: CLEAN LABELS ---
    print("Standardizing labels...")
    docs = standardize_labels(docs)
    print(f"Label distribution after cleaning:\n{docs['document_kind'].value_counts()}")

    if sample_frac < 1.0:
        docs = docs.sample(frac=sample_frac, random_state=42).sort_values("release_date")

    docs["document_kind"] = docs["document_kind"].fillna("unknown")

    # Build ID uses the now-cleaned document_kind
    docs["doc_id"] = docs.apply(build_doc_id, axis=1)

    # Deduplication
    before_dedup = len(docs)
    docs = docs.sort_values(["release_date", "doc_id"]).drop_duplicates("doc_id", keep="first")
    print(f"Dropped {before_dedup - len(docs)} duplicates.")

    docs = enrich_text_features(docs)

    print("Loading VIX data...")
    vix = load_vix(VIX_PATH)

    print("Merging market features...")
    merged = merge_market_features(docs, vix)
    merged = merged.drop(columns=["release_date_floor", "date"], errors="ignore")

    document_out = OUTPUT_DIR / "document_level.parquet"
    merged.to_parquet(document_out, index=False)

    csv_out = OUTPUT_DIR / "document_level_sample.csv"
    merged.to_csv(csv_out, index=False)

    persist_metadata(merged, OUTPUT_DIR / "document_dataset_metadata.json")

    print(f"Saved {len(merged):,} rows to {document_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare datasets for modeling")
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=1.0,
        help="Optional fraction of data for quick tests",
    )
    args = parser.parse_args()
    main(sample_frac=args.sample_frac)