from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "real_dataset_b.csv"


def _print_profile(df: pd.DataFrame) -> None:
    print("[notebook_2] Columns:", list(df.columns))
    print("[notebook_2] Dtypes :", df.dtypes.astype(str).to_dict())
    print("[notebook_2] Nulls  :", df.isna().sum().to_dict())


def _parse_mixed_datetime(series: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce", dayfirst=True)
    reparsed = pd.to_datetime(series, errors="coerce", dayfirst=False)
    return parsed.fillna(reparsed)


def _normalize_numeric_band(value: object) -> int | None:
    if pd.isna(value):
        return None

    cleaned = str(value).strip().split(" - ")[0]
    if cleaned.upper() == "NS" or cleaned == "":
        return None

    try:
        return int(float(cleaned))
    except ValueError:
        return None


def _derive_priority(row: pd.Series) -> str:
    impact_rank = _normalize_numeric_band(row.get("Impact"))
    urgency_rank = _normalize_numeric_band(row.get("Urgency"))
    existing_priority = _normalize_numeric_band(row.get("Priority"))

    # In this ITSM export, lower numbers mean more severe business impact.
    # We derive priority from impact + urgency first so the rule remains explicit
    # even when the source system's stored priority is missing or stale.
    candidates = [value for value in [impact_rank, urgency_rank] if value is not None]
    if candidates:
        most_severe = min(candidates)
        combined_signal = sum(candidates)

        if most_severe == 1 or combined_signal <= 3:
            return "critical"
        if most_severe == 2 or combined_signal <= 5:
            return "high"
        if most_severe == 3:
            return "medium"
        return "low"

    priority_map = {
        1: "critical",
        2: "high",
        3: "medium",
        4: "low",
        5: "low",
    }
    return priority_map.get(existing_priority, "medium")


def _normalize_status(row: pd.Series) -> str:
    raw_status = str(row.get("Status", "")).strip().lower()
    alert_status = str(row.get("Alert_Status", "")).strip().lower()

    if raw_status:
        return raw_status
    if alert_status:
        return alert_status
    if pd.notna(row.get("Resolved_Time")) or pd.notna(row.get("Close_Time")):
        return "closed"
    return "open"


def run() -> pd.DataFrame:
    """Transform dataset B into a traceable, normalized shape."""
    print("[notebook_2] Reading dataset B")
    df = pd.read_csv(DATASET_PATH, low_memory=False)
    _print_profile(df)

    df = df.rename(columns={"Incident_ID": "ticket_id"})

    df["created_date"] = _parse_mixed_datetime(df["Open_Time"])
    df["resolved_date"] = _parse_mixed_datetime(df["Resolved_Time"]).fillna(_parse_mixed_datetime(df["Close_Time"]))
    df["status"] = df.apply(_normalize_status, axis=1)
    df["priority"] = df.apply(_derive_priority, axis=1)

    # The dataset mixes broad ticket category with CI attributes. We preserve the
    # business category and enrich it with CI information when available so the
    # final explanation layer can trace both service and asset context.
    df["category"] = df["Category"].astype(str).str.strip().str.lower()
    ci_context = (
        df["CI_Cat"].fillna("").astype(str).str.strip().str.lower()
        + " / "
        + df["CI_Subcat"].fillna("").astype(str).str.strip().str.lower()
    ).str.strip(" /")
    df.loc[ci_context.ne(""), "category"] = df["category"] + " | " + ci_context[ci_context.ne("")]

    df["description"] = (
        "ci_name="
        + df["CI_Name"].fillna("unknown").astype(str).str.strip()
        + "; closure_code="
        + df["Closure_Code"].fillna("not_provided").astype(str).str.strip().str.lower()
        + "; related_interaction="
        + df["Related_Interaction"].fillna("none").astype(str).str.strip()
        + "; reassignments="
        + df["No_of_Reassignments"].fillna(0).astype(str)
    )

    # Tickets with invalid created dates are difficult to place in a pipeline.
    # We keep them, but fall back to resolved time when that is the only reliable
    # lifecycle timestamp available.
    df["created_date"] = df["created_date"].fillna(df["resolved_date"])
    df["source"] = "dataset_B"

    selected_columns = [
        "ticket_id",
        "created_date",
        "resolved_date",
        "status",
        "priority",
        "category",
        "source",
        "description",
        "Impact",
        "Urgency",
        "Priority",
        "Status",
    ]
    df = df[selected_columns].copy()

    print(f"[notebook_2] Prepared rows: {len(df)}")
    return df


if __name__ == "__main__":
    run()
