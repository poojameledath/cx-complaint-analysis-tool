"""
complaint_tool.py
-----------------
A small tool to clean customer complaint CSVs, extract recurring themes,
and output a summary report.

Usage:
    python complaint_tool.py --input data.csv --outdir outputs
    python complaint_tool.py --demo  (generates synthetic data and runs the full pipeline)
"""

import argparse
import csv
import hashlib
import json
import logging
import re
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── Contraction expansion dictionary ──────────────────────────────────────────
CONTRACTIONS = {
    "can't": "cannot", "won't": "will not", "don't": "do not",
    "doesn't": "does not", "didn't": "did not", "isn't": "is not",
    "aren't": "are not", "wasn't": "was not", "weren't": "were not",
    "haven't": "have not", "hasn't": "has not", "hadn't": "had not",
    "wouldn't": "would not", "shouldn't": "should not", "couldn't": "could not",
    "i'm": "i am", "i've": "i have", "i'll": "i will", "i'd": "i would",
    "it's": "it is", "that's": "that is", "there's": "there is",
    "they're": "they are", "they've": "they have", "they'll": "they will",
    "we're": "we are", "we've": "we have", "we'll": "we will",
    "you're": "you are", "you've": "you have", "you'll": "you will",
    "let's": "let us", "what's": "what is", "who's": "who is",
    "here's": "here is", "how's": "how is", "she's": "she is",
    "he's": "he is",
}

# Common names for the complaint text column
CANDIDATE_TEXT_COLS = ["complaint", "text", "description", "feedback", "comments", "issue", "body", "message"]

# Common names for date columns
CANDIDATE_DATE_COLS = ["submission_date", "date", "created_at", "timestamp", "submitted"]


# ── Stage 1: Ingestion ─────────────────────────────────────────────────────────

def load_csv(filepath: str, chunksize: int = None) -> pd.DataFrame:
    """Load a CSV file, trying a few encodings if needed."""
    path = Path(filepath)
    if not path.exists():
        log.error(f"File not found: {filepath}")
        sys.exit(1)

    for encoding in ["utf-8", "utf-8-sig", "latin-1"]:
        try:
            if chunksize:
                chunks = pd.read_csv(path, encoding=encoding, chunksize=chunksize, low_memory=False)
                df = pd.concat(chunks, ignore_index=True)
            else:
                df = pd.read_csv(path, encoding=encoding, low_memory=False)
            log.info(f"Loaded {len(df)} rows from '{filepath}' (encoding: {encoding})")
            return df
        except UnicodeDecodeError:
            continue
        except Exception as e:
            log.error(f"Failed to read CSV: {e}")
            sys.exit(1)

    log.error("Could not decode file with utf-8, utf-8-sig, or latin-1.")
    sys.exit(1)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names: lowercase, strip spaces, replace spaces with underscores."""
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def detect_text_column(df: pd.DataFrame, hint: str = None) -> str:
    """
    Find the column that holds complaint text.
    Priority: CLI hint > common name match > string column with highest avg length.
    """
    if hint:
        hint_lower = hint.strip().lower().replace(" ", "_")
        if hint_lower in df.columns:
            return hint_lower
        log.warning(f"--text_col '{hint}' not found in columns {list(df.columns)}. Auto-detecting.")

    # Try common names
    for candidate in CANDIDATE_TEXT_COLS:
        if candidate in df.columns:
            log.info(f"Auto-detected text column: '{candidate}'")
            return candidate

    # Fall back to string column with highest average length
    str_cols = df.select_dtypes(include="object").columns.tolist()
    if not str_cols:
        log.error("No text column found and no string columns exist. Cannot continue.")
        sys.exit(1)

    avg_lens = {col: df[col].dropna().astype(str).str.len().mean() for col in str_cols}
    best = max(avg_lens, key=avg_lens.get)
    log.info(f"Auto-detected text column by avg length: '{best}' (avg {avg_lens[best]:.0f} chars)")
    return best


def detect_date_column(df: pd.DataFrame, hint: str = None) -> str | None:
    """Find a date column if one exists."""
    if hint:
        hint_lower = hint.strip().lower().replace(" ", "_")
        if hint_lower in df.columns:
            return hint_lower
    for candidate in CANDIDATE_DATE_COLS:
        if candidate in df.columns:
            return candidate
    return None


# ── Stage 2: Validation ────────────────────────────────────────────────────────

def validate_rows(df: pd.DataFrame, text_col: str, date_col: str = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Validate each row. Returns (valid_df, rejected_df).
    Rejected rows get a 'rejection_reason' column.
    """
    rejected_rows = []
    valid_indices = []

    for idx, row in df.iterrows():
        text = row.get(text_col, None)

        # Check text is present and long enough
        if pd.isna(text) or str(text).strip() == "":
            rejected_rows.append({**row.to_dict(), "rejection_reason": "EMPTY_TEXT"})
            continue
        if len(str(text).strip()) < 10:
            rejected_rows.append({**row.to_dict(), "rejection_reason": "TEXT_TOO_SHORT"})
            continue

        # Try parsing date if column exists
        if date_col and date_col in df.columns:
            try:
                pd.to_datetime(row[date_col])
            except Exception:
                # Don't reject for bad date, just warn
                df.at[idx, date_col] = None

        valid_indices.append(idx)

    valid_df = df.loc[valid_indices].copy().reset_index(drop=True)
    rejected_df = pd.DataFrame(rejected_rows).reset_index(drop=True)

    log.info(f"Validation: {len(valid_df)} valid, {len(rejected_df)} rejected")
    return valid_df, rejected_df


# ── Stage 3: Cleaning & Normalization ─────────────────────────────────────────

def expand_contractions(text: str) -> str:
    """Replace common contractions with their full forms."""
    for contraction, expansion in CONTRACTIONS.items():
        text = re.sub(r'\b' + re.escape(contraction) + r'\b', expansion, text, flags=re.IGNORECASE)
    return text


def clean_text(text: str) -> str:
    """
    Clean a single complaint string:
    - lowercase
    - expand contractions
    - remove URLs
    - strip non-alphanumeric (keep spaces and basic punctuation)
    - collapse whitespace
    """
    text = str(text).lower()
    text = expand_contractions(text)
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    # Remove non-alphanumeric except spaces and . , ! ? '
    text = re.sub(r"[^a-z0-9\s.,!?']", ' ', text)
    # Collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def clean_dataframe(df: pd.DataFrame, text_col: str) -> pd.DataFrame:
    """Apply text cleaning to the complaint column and store as 'cleaned_text'."""
    df["cleaned_text"] = df[text_col].apply(clean_text)
    return df


# ── Stage 4: PII Masking ───────────────────────────────────────────────────────

EMAIL_RE = re.compile(r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}')
PHONE_RE = re.compile(r'(\+?1[\s\-.]?)?\(?\d{3}\)?[\s\-.]?\d{3}[\s\-.]?\d{4}')


def mask_pii(text: str) -> str:
    """Replace emails and phone numbers with placeholders."""
    text = EMAIL_RE.sub('[EMAIL]', text)
    text = PHONE_RE.sub('[PHONE]', text)
    return text


def pseudonymize_id(value) -> str:
    """Hash a customer ID for pseudonymization."""
    return hashlib.sha256(str(value).encode()).hexdigest()[:12]


def apply_pii_masking(df: pd.DataFrame) -> pd.DataFrame:
    """Mask PII in cleaned_text and optionally hash customer_id."""
    df["masked_text"] = df["cleaned_text"].apply(mask_pii)

    if "customer_id" in df.columns:
        df["customer_id"] = df["customer_id"].apply(
            lambda x: pseudonymize_id(x) if pd.notna(x) else x
        )
        log.info("Pseudonymized 'customer_id' column.")

    return df


# ── Stage 5: Deduplication ────────────────────────────────────────────────────

def remove_exact_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Drop exact duplicate cleaned texts."""
    before = len(df)
    df = df.drop_duplicates(subset=["cleaned_text"]).reset_index(drop=True)
    removed = before - len(df)
    log.info(f"Exact dedup: removed {removed} rows")
    return df, removed


def remove_near_duplicates(df: pd.DataFrame, threshold: float = 0.90) -> tuple[pd.DataFrame, int]:
    """
    Remove near-duplicate complaints using TF-IDF cosine similarity.
    For each pair with similarity > threshold, keep the first and drop the second.
    Keeps things simple — O(n^2) is fine for small/medium datasets.
    """
    if len(df) < 2:
        return df, 0

    texts = df["cleaned_text"].tolist()
    vectorizer = TfidfVectorizer(max_features=5000)
    try:
        tfidf_matrix = vectorizer.fit_transform(texts)
    except Exception as e:
        log.warning(f"Near-dup TF-IDF failed: {e}. Skipping near-dup step.")
        return df, 0

    # Compute pairwise cosine similarity in chunks to stay memory-friendly
    to_drop = set()
    sim_matrix = cosine_similarity(tfidf_matrix)

    for i in range(len(texts)):
        if i in to_drop:
            continue
        for j in range(i + 1, len(texts)):
            if j in to_drop:
                continue
            if sim_matrix[i, j] >= threshold:
                to_drop.add(j)

    before = len(df)
    df = df.drop(index=list(to_drop)).reset_index(drop=True)
    removed = before - len(df)
    log.info(f"Near-dup dedup (threshold={threshold}): removed {removed} rows")
    return df, removed


# ── Stage 6: Theme Extraction ─────────────────────────────────────────────────

def auto_n_clusters(n_rows: int, requested: int) -> int:
    """Pick a sensible number of clusters based on dataset size."""
    if requested:
        return min(requested, n_rows)
    if n_rows < 20:
        return min(3, n_rows)
    elif n_rows < 100:
        return 5
    return 8


def extract_themes(df: pd.DataFrame, n_clusters: int = 8) -> list[dict]:
    """
    Cluster complaints with KMeans on TF-IDF features.
    Returns a list of theme dicts: {id, keywords, count, sample_indices}.
    """
    texts = df["masked_text"].tolist()

    if len(texts) == 0:
        log.warning("No texts to cluster.")
        return []

    n_clusters = auto_n_clusters(len(texts), n_clusters)
    log.info(f"Clustering into {n_clusters} themes...")

    vectorizer = TfidfVectorizer(
        max_features=2000,
        stop_words="english",
        min_df=1,
        ngram_range=(1, 2),
    )
    tfidf_matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(tfidf_matrix)
    df["theme_id"] = labels

    themes = []
    for cluster_id in range(n_clusters):
        member_indices = np.where(labels == cluster_id)[0]
        count = len(member_indices)

        # Get top keywords from cluster center
        center = kmeans.cluster_centers_[cluster_id]
        top_indices = center.argsort()[::-1][:8]
        keywords = [feature_names[i] for i in top_indices]

        theme_name = " / ".join(keywords[:3])

        themes.append({
            "id": cluster_id,
            "name": theme_name,
            "keywords": keywords,
            "count": count,
            "sample_indices": member_indices[:3].tolist(),  # keep first 3 samples
        })

    # Sort by count descending
    themes.sort(key=lambda t: t["count"], reverse=True)
    log.info(f"Theme extraction complete. Top theme: '{themes[0]['name']}' ({themes[0]['count']} complaints)")
    return themes


# ── Stage 7: Reporting & Export ────────────────────────────────────────────────

def write_outputs(
    df: pd.DataFrame,
    rejected_df: pd.DataFrame,
    themes: list[dict],
    outdir: Path,
    metrics: dict,
):
    """Write all output files to outdir."""
    outdir.mkdir(parents=True, exist_ok=True)

    # 1. cleaned_complaints.csv
    df.to_csv(outdir / "cleaned_complaints.csv", index=False)
    log.info(f"Wrote cleaned_complaints.csv ({len(df)} rows)")

    # 2. themes.json
    themes_export = [
        {k: v for k, v in t.items() if k != "sample_indices"}
        for t in themes
    ]
    with open(outdir / "themes.json", "w", encoding="utf-8") as f:
        json.dump(themes_export, f, indent=2)
    log.info("Wrote themes.json")

    # 3. summary.txt
    _write_summary(df, themes, metrics, outdir / "summary.txt")
    log.info("Wrote summary.txt")

    # 4. rejection_log.csv
    if len(rejected_df) > 0:
        rejected_df.to_csv(outdir / "rejection_log.csv", index=False)
    else:
        pd.DataFrame(columns=["rejection_reason"]).to_csv(outdir / "rejection_log.csv", index=False)
    log.info(f"Wrote rejection_log.csv ({len(rejected_df)} rows)")

    # 5. audit_log.jsonl (append)
    audit_entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        **metrics,
    }
    with open(outdir / "audit_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(audit_entry) + "\n")
    log.info("Appended to audit_log.jsonl")


def _write_summary(df: pd.DataFrame, themes: list[dict], metrics: dict, path: Path):
    """Write a human-readable summary.txt."""
    lines = []
    lines.append("=" * 60)
    lines.append("  CUSTOMER COMPLAINT ANALYSIS SUMMARY")
    lines.append(f"  Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"  Total rows loaded:        {metrics['total_loaded']}")
    lines.append(f"  Rows rejected (invalid):  {metrics['rejected']}")
    lines.append(f"  Exact duplicates removed: {metrics['exact_dups_removed']}")
    lines.append(f"  Near-dups removed:        {metrics['near_dups_removed']}")
    lines.append(f"  Rows after cleaning:      {metrics['final_count']}")
    lines.append("")
    lines.append("-" * 60)
    lines.append("  TOP THEMES")
    lines.append("-" * 60)

    for rank, theme in enumerate(themes, start=1):
        lines.append(f"\n  #{rank} — {theme['name']}")
        lines.append(f"       Complaints: {theme['count']}")
        lines.append(f"       Keywords:   {', '.join(theme['keywords'])}")
        lines.append("       Samples:")
        for idx in theme["sample_indices"]:
            if idx < len(df):
                sample = df.iloc[idx]["masked_text"]
                sample_preview = (sample[:120] + "...") if len(sample) > 120 else sample
                lines.append(f"         - {sample_preview}")

    lines.append("")
    lines.append("=" * 60)

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ── Demo data generator ────────────────────────────────────────────────────────

DEMO_COMPLAINTS = [
    "My phone battery drains super fast, won't even last half a day. Very disappointed.",
    "Battery life is terrible. Charges slowly and dies within 5 hours. Please fix this.",
    "The battery is draining overnight even when I'm not using it. This is unacceptable.",
    "Screen is cracked after a minor drop. The glass quality is really poor.",
    "Display cracked after falling from my desk. Screen protection is awful.",
    "The OLED screen developed dead pixels after 2 months. Terrible build quality.",
    "Wi-Fi keeps disconnecting every 30 minutes. Network connectivity is horrible.",
    "Internet drops constantly. I have to restart the device to reconnect. So annoying.",
    "Bluetooth won't pair with my headphones. Tried resetting multiple times. Useless.",
    "Customer support was rude and unhelpful. Waited 3 hours on the phone for nothing.",
    "Support team didn't resolve my issue and kept transferring me. Worst service ever.",
    "I had a terrible experience with customer care. They couldn't help at all.",
    "The app crashes every time I open it. Please release a bug fix update soon.",
    "Software crashes frequently, especially when multitasking. Very buggy.",
    "My device overheats while charging and also during heavy use. Safety concern.",
    "Gets extremely hot while playing games. I'm worried it might be dangerous.",
    "Shipping took 3 weeks and the box was damaged on arrival. Very poor packaging.",
    "Delivery was late and the product came with a scratch. Disappointing experience.",
    "The speaker volume is too low. Even at max it's barely audible in a noisy room.",
    "Sound quality is poor and the speaker crackles at high volumes. Not worth the price.",
]

def generate_demo_csv(path: Path):
    """Create a small synthetic CSV for demo purposes."""
    rows = []
    for i, complaint in enumerate(DEMO_COMPLAINTS):
        rows.append({
            "customer_id": f"CUST{1000 + i}",
            "submission_date": f"2024-0{(i % 9) + 1}-{(i % 28) + 1:02d}",
            "complaint": complaint,
            "region": ["NA", "EU", "APAC"][i % 3],
        })
    # Add a couple of bad rows for demo
    rows.append({"customer_id": "CUST9999", "submission_date": "bad-date", "complaint": "", "region": "NA"})
    rows.append({"customer_id": "CUST9998", "submission_date": "2024-01-01", "complaint": "Bad", "region": "EU"})

    pd.DataFrame(rows).to_csv(path, index=False)
    log.info(f"Demo CSV written to '{path}' ({len(rows)} rows)")


# ── CLI + Main pipeline ────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Customer complaint analysis tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python complaint_tool.py --input data.csv --outdir outputs
  python complaint_tool.py --input data.csv --outdir outputs --n_clusters 5
  python complaint_tool.py --demo
        """,
    )
    parser.add_argument("--input", type=str, help="Path to input CSV file")
    parser.add_argument("--outdir", type=str, default="outputs", help="Output directory (default: outputs)")
    parser.add_argument("--text_col", type=str, default=None, help="Column name for complaint text")
    parser.add_argument("--date_col", type=str, default=None, help="Column name for submission date")
    parser.add_argument("--n_clusters", type=int, default=8, help="Number of themes/clusters (default: 8)")
    parser.add_argument("--near_dup_threshold", type=float, default=0.90,
                        help="Cosine similarity threshold for near-dup removal (default: 0.90)")
    parser.add_argument("--chunksize", type=int, default=None,
                        help="Read CSV in chunks (useful for large files)")
    parser.add_argument("--demo", action="store_true",
                        help="Generate synthetic demo data and run the full pipeline")
    return parser.parse_args()


def run_pipeline(input_path: str, outdir: Path, args):
    """Run the full pipeline from ingestion to export."""
    # Stage 1: Ingestion
    df = load_csv(input_path, chunksize=args.chunksize)
    df = clean_column_names(df)
    total_loaded = len(df)

    text_col = detect_text_column(df, hint=args.text_col)
    date_col = detect_date_column(df, hint=args.date_col)
    if date_col:
        log.info(f"Date column detected: '{date_col}'")

    # Stage 2: Validation
    df, rejected_df = validate_rows(df, text_col, date_col)

    # Stage 3: Cleaning
    df = clean_dataframe(df, text_col)

    # Stage 4: PII masking
    df = apply_pii_masking(df)

    # Stage 5: Deduplication
    df, exact_removed = remove_exact_duplicates(df)
    df, near_removed = remove_near_duplicates(df, threshold=args.near_dup_threshold)

    # Stage 6: Theme extraction
    themes = extract_themes(df, n_clusters=args.n_clusters)

    # Metrics for audit log and summary
    metrics = {
        "input_file": str(input_path),
        "total_loaded": total_loaded,
        "rejected": len(rejected_df),
        "exact_dups_removed": exact_removed,
        "near_dups_removed": near_removed,
        "final_count": len(df),
        "n_clusters": args.n_clusters,
        "near_dup_threshold": args.near_dup_threshold,
    }

    # Stage 7: Export
    write_outputs(df, rejected_df, themes, outdir, metrics)

    # Console summary
    print("\n" + "=" * 50)
    print("  DONE! Results written to:", outdir)
    print(f"  Rows processed:  {metrics['final_count']}")
    print(f"  Rejected:        {metrics['rejected']}")
    print(f"  Duplicates out:  {exact_removed + near_removed}")
    print(f"  Themes found:    {len(themes)}")
    print("  Top 3 themes:")
    for t in themes[:3]:
        print(f"    - {t['name']} ({t['count']} complaints)")
    print("=" * 50 + "\n")


def main():
    args = parse_args()

    outdir = Path(args.outdir)

    if args.demo:
        log.info("Running in demo mode...")
        demo_csv = outdir / "demo_complaints.csv"
        outdir.mkdir(parents=True, exist_ok=True)
        generate_demo_csv(demo_csv)
        # Override input for the pipeline
        args.input = str(demo_csv)

    if not args.input:
        print("Error: Please provide --input <file.csv> or use --demo")
        sys.exit(1)

    run_pipeline(args.input, outdir, args)


if __name__ == "__main__":
    main()
