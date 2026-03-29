from __future__ import annotations

import pandas as pd

from src.utils import update_tickets


STATUS_MAP = {
    "open": "open",
    "work in progress": "open",
    "wip": "open",
    "pending customer response": "pending",
    "pending": "pending",
    "resolved": "resolved",
    "closed": "closed",
}


PRIORITY_MAP = {
    "low": "low",
    "medium": "medium",
    "moderate": "medium",
    "high": "high",
    "critical": "critical",
}


def _normalize_status(value: object) -> str:
    cleaned = str(value).strip().lower()
    return STATUS_MAP.get(cleaned, "open")


def _normalize_priority(value: object) -> str:
    cleaned = str(value).strip().lower()
    return PRIORITY_MAP.get(cleaned, "medium")


def run(df_a: pd.DataFrame, df_b: pd.DataFrame, df_c: pd.DataFrame) -> pd.DataFrame:
    """Unify the three sources and write the final ticket table."""
    print("[notebook_4] Concatenating transformed datasets")
    unified_df = pd.concat([df_a, df_b, df_c], ignore_index=True, sort=False)

    # Final normalization is centralized here so later RAG prompts can point to one
    # place for cross-source standardization logic.
    unified_df["status"] = unified_df["status"].apply(_normalize_status)
    unified_df["priority"] = unified_df["priority"].apply(_normalize_priority)
    unified_df["category"] = unified_df["category"].fillna("general").astype(str).str.strip().str.lower()
    unified_df["description"] = unified_df["description"].fillna("").astype(str).str.strip()

    unified_df["created_date"] = pd.to_datetime(unified_df["created_date"], errors="coerce")
    unified_df["resolved_date"] = pd.to_datetime(unified_df["resolved_date"], errors="coerce")

    print(f"[notebook_4] Unified rows: {len(unified_df)}")
    print(f"[notebook_4] Source mix  : {unified_df['source'].value_counts().to_dict()}")
    print(f"[notebook_4] Status mix  : {unified_df['status'].value_counts(dropna=False).to_dict()}")
    print(f"[notebook_4] Priority mix: {unified_df['priority'].value_counts(dropna=False).to_dict()}")

    written_df = update_tickets(
        unified_df,
        table_name="final_tickets",
        source_notebook="notebook_4_unify.py",
    )
    return written_df


if __name__ == "__main__":
    raise SystemExit("Run this notebook from master.py so upstream inputs are available.")
