"""Loads parallel (source, reference) data. Both systems always get the SAME rows."""
from pathlib import Path
from typing import Optional

import pandas as pd

from src import config
from src.preprocessing import normalize_text

REQUIRED_COLUMNS = {"id", "source", "reference"}


def load_csv(path=None, n: Optional[int] = None) -> pd.DataFrame:
    """Load a CSV with columns id, source, reference (+ optional category)."""
    path = Path(path or config.DEFAULT_DATASET)
    df = pd.read_csv(path)
    return _clean(df, n)


def load_dataframe(df: pd.DataFrame, n: Optional[int] = None) -> pd.DataFrame:
    """Same validation for a DataFrame (used for Streamlit uploads)."""
    return _clean(df.copy(), n)


def _clean(df: pd.DataFrame, n: Optional[int]) -> pd.DataFrame:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}. "
                         f"Expected at least {sorted(REQUIRED_COLUMNS)}.")
    if "category" not in df.columns:
        df["category"] = "general"
    df["source"] = df["source"].map(normalize_text)
    df["reference"] = df["reference"].map(normalize_text)
    df = df[(df["source"] != "") & (df["reference"] != "")].drop_duplicates("id")
    if n:
        df = df.head(int(n))
    return df.reset_index(drop=True)


def load_iitb_test(n: int = 200) -> pd.DataFrame:
    """OPTIONAL larger benchmark: IITB English-Hindi test split via Hugging Face.
    Needs internet and `pip install datasets`. Not used unless you ask for it."""
    from datasets import load_dataset  # lazy import

    ds = load_dataset("cfilt/iitb-english-hindi", split="test")
    rows = []
    for i, item in enumerate(ds):
        if i >= n:
            break
        rows.append({"id": i + 1, "source": item["translation"]["en"],
                     "reference": item["translation"]["hi"], "category": "iitb"})
    return _clean(pd.DataFrame(rows), n)
