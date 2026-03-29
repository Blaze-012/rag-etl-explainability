from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "real_dataset_c.csv"


def _print_profile(df: pd.DataFrame) -> None:
    print("[notebook_3] Columns:", list(df.columns))
    print("[notebook_3] Dtypes :", df.dtypes.astype(str).to_dict())
    print("[notebook_3] Nulls  :", df.isna().sum().to_dict())


def _clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    cleaned = str(value).replace("\n", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _infer_priority(row: pd.Series) -> str:
    raw_priority = _clean_text(row.get("Ticket Priority")).lower()
    if raw_priority in {"low", "medium", "high", "critical"}:
        return raw_priority

    signal_text = " ".join(
        [
            _clean_text(row.get("Ticket Type")).lower(),
            _clean_text(row.get("Ticket Subject")).lower(),
            _clean_text(row.get("Ticket Status")).lower(),
        ]
    )

    # This fallback is intentionally rule-based and readable because the future
    # RAG layer should be able to explain exactly why a missing priority was filled.
    if any(token in signal_text for token in ["refund", "billing", "payment", "cancellation"]):
        return "high"
    if any(token in signal_text for token in ["network", "hardware", "technical"]):
        return "medium"
    if "pending customer response" in signal_text:
        return "low"
    return "medium"


def _derive_category(row: pd.Series) -> str:
    ticket_type = _clean_text(row.get("Ticket Type")).lower()
    subject = _clean_text(row.get("Ticket Subject")).lower()

    if "billing" in ticket_type or any(token in subject for token in ["payment", "refund"]):
        return "billing"
    if "technical" in ticket_type or any(token in subject for token in ["network", "hardware", "software", "installation"]):
        return "technical_support"
    if "cancellation" in ticket_type:
        return "retention"
    if "product inquiry" in ticket_type or "recommendation" in subject:
        return "product_inquiry"
    return ticket_type or "general"


def run() -> pd.DataFrame:
    """Transform dataset C with customer-support-specific cleanup."""
    print("[notebook_3] Reading dataset C")
    df = pd.read_csv(DATASET_PATH)
    _print_profile(df)

    df = df.rename(columns={"Ticket ID": "ticket_id"})
    df["ticket_id"] = "C-" + df["ticket_id"].astype(str)

    first_response_time = pd.to_datetime(df["First Response Time"], errors="coerce")
    resolution_time = pd.to_datetime(df["Time to Resolution"], errors="coerce")
    purchase_date = pd.to_datetime(df["Date of Purchase"], errors="coerce")

    # This dataset lacks a true ticket creation timestamp. We use the first support
    # response as the best operational proxy, then fall back to resolution time or
    # purchase date when the ticket never received a recorded response.
    df["created_date"] = first_response_time
    df["created_date"] = df["created_date"].fillna(resolution_time - pd.Timedelta(hours=1))
    df["created_date"] = df["created_date"].fillna(purchase_date)

    df["resolved_date"] = resolution_time
    df["status"] = df["Ticket Status"].astype(str).str.strip().str.lower()
    df["priority"] = df.apply(_infer_priority, axis=1)
    df["category"] = df.apply(_derive_category, axis=1)

    description_series = df["Ticket Description"].map(_clean_text)
    description_series = description_series.str.replace(r"\{product_purchased\}", "", regex=True).str.strip()
    resolution_series = df["Resolution"].map(_clean_text)

    # Customer-facing descriptions are noisy but valuable. We keep the narrative
    # text while removing line-break noise so chunking for RAG stays simpler later.
    df["description"] = (
        "subject="
        + df["Ticket Subject"].map(_clean_text)
        + "; product="
        + df["Product Purchased"].map(_clean_text)
        + "; issue="
        + description_series
    )
    df.loc[resolution_series.ne(""), "description"] = df.loc[resolution_series.ne(""), "description"] + "; resolution=" + resolution_series[resolution_series.ne("")]

    df["source"] = "dataset_C"

    selected_columns = [
        "ticket_id",
        "created_date",
        "resolved_date",
        "status",
        "priority",
        "category",
        "source",
        "description",
        "Ticket Channel",
        "Customer Satisfaction Rating",
        "Ticket Type",
    ]
    df = df[selected_columns].copy()

    print(f"[notebook_3] Prepared rows: {len(df)}")
    return df


if __name__ == "__main__":
    run()
