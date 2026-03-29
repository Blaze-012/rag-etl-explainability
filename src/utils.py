from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


FINAL_SCHEMA = [
    "ticket_id",
    "created_date",
    "resolved_date",
    "status",
    "priority",
    "category",
    "source",
    "description",
]


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "output" / "final_tickets.csv"


def update_tickets(df: pd.DataFrame, table_name: str, source_notebook: str) -> pd.DataFrame:
    """Simulate a warehouse write while keeping the output schema deterministic.

    The function is intentionally verbose because later RAG stages should be able
    to explain what was written, when it was written, and from which notebook.
    """
    standardized_df = df.copy()
    missing_columns = [column for column in FINAL_SCHEMA if column not in standardized_df.columns]
    extra_columns = [column for column in standardized_df.columns if column not in FINAL_SCHEMA]

    for column in missing_columns:
        standardized_df[column] = pd.NA

    standardized_df = standardized_df[FINAL_SCHEMA]

    timestamp = datetime.now(timezone.utc).isoformat()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    file_exists = OUTPUT_PATH.exists()

    print("\n[update_tickets] Starting simulated warehouse write")
    print(f"[update_tickets] Target table      : {table_name}")
    print(f"[update_tickets] Source notebook   : {source_notebook}")
    print(f"[update_tickets] Event timestamp   : {timestamp}")
    print(f"[update_tickets] Rows to write     : {len(standardized_df)}")
    print(f"[update_tickets] Columns written   : {FINAL_SCHEMA}")
    if missing_columns:
        print(f"[update_tickets] Added columns     : {missing_columns}")
    if extra_columns:
        print(f"[update_tickets] Ignored extras    : {extra_columns}")

    standardized_df.to_csv(
        OUTPUT_PATH,
        mode="a",
        index=False,
        header=not file_exists,
    )

    print(f"[update_tickets] Output file       : {OUTPUT_PATH}")
    print("[update_tickets] Write complete\n")

    return standardized_df
