from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "real_dataset_a.csv"


def _print_profile(df: pd.DataFrame) -> None:
    print("[notebook_1] Columns:", list(df.columns))
    print("[notebook_1] Dtypes :", df.dtypes.astype(str).to_dict())
    print("[notebook_1] Nulls  :", df.isna().sum().to_dict())


def _normalize_priority(row: pd.Series) -> str:
    raw_priority = str(row.get("Priority", "")).strip().lower()
    raw_severity = str(row.get("Severity", "")).strip().lower()

    priority_map = {
        "1 - low": "low",
        "2 - medium": "medium",
        "3 - high": "high",
    }
    severity_fallback_map = {
        "4 - critical": "critical",
        "3 - major": "high",
        "2 - normal": "medium",
        "1 - minor": "low",
        "0 - unclassified": "low",
    }

    if raw_priority in priority_map:
        return priority_map[raw_priority]

    # Dataset A contains many "unassigned" priorities, so we fall back to severity
    # instead of leaving the field blank. This keeps the decision explicit enough
    # for later lineage explanations.
    return severity_fallback_map.get(raw_severity, "medium")


def run() -> pd.DataFrame:
    """Ingest dataset A with light normalization.

    This source is a backlog-style export. It does not include true lifecycle
    timestamps or status values, so we create clearly documented surrogate fields
    rather than pretending those columns existed in the original extract.
    """
    print("[notebook_1] Reading dataset A")
    df = pd.read_csv(DATASET_PATH)
    _print_profile(df)

    df = df.rename(
        columns={
            "Ticket No": "ticket_id",
            "FiledAgainst": "category",
        }
    )

    df["ticket_id"] = "A-" + df["ticket_id"].astype(str)

    # The dataset is missing created/resolved timestamps. To preserve row order and
    # support explainability, we assign a deterministic surrogate created timestamp
    # from the ticket sequence instead of using the current system time.
    anchor_timestamp = pd.Timestamp("2021-01-01 08:00:00")
    df["created_date"] = anchor_timestamp + pd.to_timedelta(df["ticket_id"].str.replace("A-", "").astype(int) - 1, unit="m")

    # Max Day behaves like a turnaround/SLA-style duration. We use it as the best
    # available proxy for whether the ticket appears to have reached completion.
    df["resolved_date"] = df["created_date"] + pd.to_timedelta(df["Max Day"], unit="D")
    df.loc[df["Max Day"].fillna(0).astype(float) <= 0, "resolved_date"] = pd.NaT

    # Dataset A has no workflow state, so status is inferred from whether the row
    # has a non-zero turnaround proxy. The status is kept lowercase in this stage
    # so the final notebook can standardize all sources in one place.
    df["status"] = "open"
    df.loc[df["resolved_date"].notna(), "status"] = "resolved"
    df["status"] = df["status"].str.lower()

    df["priority"] = df.apply(_normalize_priority, axis=1)

    category_map = {
        "Access/Login": "access/login",
        "Systems": "systems",
        "Software": "software",
        "Hardware": "hardware",
    }
    df["category"] = df["category"].map(category_map).fillna(df["category"].astype(str).str.strip().str.lower())

    # The source does not include a narrative description, so we build one from the
    # available business fields. This makes downstream "why is this row here?"
    # questions answerable even for sparse operational extracts.
    df["description"] = (
        "request_id="
        + df["Request ID"].astype(str)
        + "; type="
        + df["TicketType"].astype(str).str.strip().str.lower()
        + "; severity="
        + df["Severity"].astype(str).str.strip().str.lower()
        + "; requestor_seniority="
        + df["RequestorSeniority"].astype(str).str.strip().str.lower()
        + "; filed_against="
        + df["category"]
    )

    df["source"] = "dataset_A"

    selected_columns = [
        "ticket_id",
        "created_date",
        "resolved_date",
        "status",
        "priority",
        "category",
        "source",
        "description",
        "TicketType",
        "Severity",
        "Max Day",
    ]
    df = df[selected_columns].copy()

    print(f"[notebook_1] Prepared rows: {len(df)}")
    return df


if __name__ == "__main__":
    run()
