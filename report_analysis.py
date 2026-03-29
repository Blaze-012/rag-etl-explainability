from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_PATH = PROJECT_ROOT / "output" / "final_tickets.csv"
REPORT_DIR = PROJECT_ROOT / "output" / "report"
DATE_COLUMNS = ["created_date", "resolved_date"]


def load_data() -> pd.DataFrame:
    """Load the unified ticket dataset and parse lifecycle dates."""
    print("[report] Loading final ticket dataset")
    df = pd.read_csv(INPUT_PATH)

    for column in DATE_COLUMNS:
        df[column] = pd.to_datetime(df[column], errors="coerce")

    # Filling text nulls with explicit markers makes data quality issues easier to
    # count and easier to surface later in RAG-based explanations.
    for column in ["status", "priority", "category", "source", "description"]:
        if column in df.columns:
            df[column] = df[column].fillna("missing")

    print(f"[report] Loaded rows   : {len(df)}")
    print(f"[report] Loaded columns: {list(df.columns)}")
    return df


def prepare_report_dir() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def save_plot(filename: str) -> None:
    output_path = REPORT_DIR / filename
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[report] Saved plot: {output_path}")


def print_section(title: str) -> None:
    print(f"\n=== {title} ===")


def data_overview(df: pd.DataFrame) -> None:
    print_section("A. DATA OVERVIEW")
    total_rows = len(df)
    unique_tickets = df["ticket_id"].nunique(dropna=True)
    source_counts = df["source"].value_counts(dropna=False)
    null_summary = df.isna().sum().sort_values(ascending=False)

    print(f"Total rows            : {total_rows}")
    print(f"Unique ticket IDs     : {unique_tickets}")
    print("Count by source:")
    print(source_counts.to_string())
    print("\nNull values per column:")
    print(null_summary.to_string())


def status_analysis(df: pd.DataFrame) -> None:
    print_section("B. STATUS ANALYSIS")
    status_counts = df["status"].value_counts(dropna=False)
    raw_status_variants = (
        df.assign(status_lower=df["status"].astype(str).str.lower())
        .groupby("status_lower")["status"]
        .agg(lambda values: sorted(set(values)))
    )
    inconsistent_labels = raw_status_variants[raw_status_variants.apply(len) > 1]

    print("Status distribution:")
    print(status_counts.to_string())
    print("\nStatus by source:")
    status_by_source = pd.crosstab(df["source"], df["status"])
    print(status_by_source.to_string())
    print("\nPotential inconsistent status labels:")
    if inconsistent_labels.empty:
        print("No case-level status inconsistencies detected in final_tickets.csv")
    else:
        print(inconsistent_labels.to_string())

    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x="status", order=status_counts.index, color="#4C72B0")
    plt.title("Status Distribution")
    plt.xlabel("Status")
    plt.ylabel("Ticket Count")
    save_plot("status_distribution.png")

    plt.figure(figsize=(10, 6))
    status_by_source.plot(kind="bar", stacked=True, colormap="Set2")
    plt.title("Status by Source")
    plt.xlabel("Source")
    plt.ylabel("Ticket Count")
    plt.xticks(rotation=0)
    save_plot("status_by_source.png")


def priority_analysis(df: pd.DataFrame) -> None:
    print_section("C. PRIORITY ANALYSIS")
    priority_counts = df["priority"].value_counts(dropna=False)
    priority_by_source = pd.crosstab(df["source"], df["priority"])
    priority_pct = pd.crosstab(df["source"], df["priority"], normalize="index").round(3)

    print("Priority distribution:")
    print(priority_counts.to_string())
    print("\nPriority by source:")
    print(priority_by_source.to_string())
    print("\nPriority share within each source:")
    print(priority_pct.to_string())

    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x="priority", order=priority_counts.index, color="#4C72B0")
    plt.title("Priority Distribution")
    plt.xlabel("Priority")
    plt.ylabel("Ticket Count")
    save_plot("priority_distribution.png")

    plt.figure(figsize=(10, 6))
    priority_by_source.plot(kind="bar", stacked=True, colormap="viridis")
    plt.title("Priority by Source")
    plt.xlabel("Source")
    plt.ylabel("Ticket Count")
    plt.xticks(rotation=0)
    save_plot("priority_by_source.png")


def category_analysis(df: pd.DataFrame) -> None:
    print_section("D. CATEGORY ANALYSIS")
    category_counts = df["category"].value_counts(dropna=False).head(15)
    category_by_source = pd.crosstab(df["source"], df["category"])
    top_categories_by_source = {
        source: group["category"].value_counts().head(10).to_dict()
        for source, group in df.groupby("source")
    }

    noisy_categories = (
        df.assign(category_clean=df["category"].astype(str).str.strip().str.lower())
        .groupby("category_clean")["category"]
        .agg(lambda values: sorted(set(values)))
    )
    noisy_categories = noisy_categories[noisy_categories.apply(len) > 1]

    print("Top categories overall:")
    print(category_counts.to_string())
    print("\nTop categories by source:")
    for source, top_values in top_categories_by_source.items():
        print(f"{source}: {top_values}")
    print("\nPotential noisy category values:")
    if noisy_categories.empty:
        print("No case-level category inconsistencies detected in final_tickets.csv")
    else:
        print(noisy_categories.head(20).to_string())

    plt.figure(figsize=(12, 6))
    sns.barplot(x=category_counts.values, y=category_counts.index, color="#55A868")
    plt.title("Top Categories Overall")
    plt.xlabel("Ticket Count")
    plt.ylabel("Category")
    save_plot("top_categories.png")

    top_category_names = category_counts.index.tolist()
    category_source_subset = pd.crosstab(df["source"], df["category"])[top_category_names]
    plt.figure(figsize=(12, 6))
    category_source_subset.T.plot(kind="bar", figsize=(12, 6), colormap="tab20")
    plt.title("Top Categories by Source")
    plt.xlabel("Category")
    plt.ylabel("Ticket Count")
    plt.xticks(rotation=45, ha="right")
    save_plot("category_by_source.png")


def add_resolution_metrics(df: pd.DataFrame) -> pd.DataFrame:
    resolution_df = df.copy()
    resolution_df["resolution_time_hours"] = (
        resolution_df["resolved_date"] - resolution_df["created_date"]
    ).dt.total_seconds() / 3600
    return resolution_df


def time_based_analysis(df: pd.DataFrame) -> None:
    print_section("E. TIME-BASED ANALYSIS")
    resolution_df = add_resolution_metrics(df)
    created_daily = (
        resolution_df.dropna(subset=["created_date"])
        .assign(created_day=lambda frame: frame["created_date"].dt.floor("D"))
        .groupby("created_day")
        .size()
    )
    created_weekly = (
        resolution_df.dropna(subset=["created_date"])
        .assign(created_week=lambda frame: frame["created_date"].dt.to_period("W").dt.start_time)
        .groupby("created_week")
        .size()
    )

    valid_resolution = resolution_df[resolution_df["resolution_time_hours"].notna()].copy()
    valid_resolution = valid_resolution[valid_resolution["resolution_time_hours"] >= 0]

    print("Daily creation trend sample:")
    print(created_daily.head(10).to_string())
    print("\nWeekly creation trend sample:")
    print(created_weekly.head(10).to_string())

    avg_by_priority = valid_resolution.groupby("priority")["resolution_time_hours"].mean().sort_values(ascending=False)
    avg_by_category = valid_resolution.groupby("category")["resolution_time_hours"].mean().sort_values(ascending=False).head(15)
    avg_by_source = valid_resolution.groupby("source")["resolution_time_hours"].mean().sort_values(ascending=False)

    print("\nAverage resolution hours by priority:")
    print(avg_by_priority.round(2).to_string())
    print("\nAverage resolution hours by category:")
    print(avg_by_category.round(2).to_string())
    print("\nAverage resolution hours by source:")
    print(avg_by_source.round(2).to_string())

    plt.figure(figsize=(12, 6))
    created_daily.plot(color="#C44E52")
    plt.title("Tickets Created Over Time (Daily)")
    plt.xlabel("Created Date")
    plt.ylabel("Ticket Count")
    save_plot("tickets_created_daily.png")

    plt.figure(figsize=(12, 6))
    created_weekly.plot(color="#8172B3")
    plt.title("Tickets Created Over Time (Weekly)")
    plt.xlabel("Created Week")
    plt.ylabel("Ticket Count")
    save_plot("tickets_created_weekly.png")

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=valid_resolution, x="priority", y="resolution_time_hours", order=avg_by_priority.index.tolist())
    plt.title("Resolution Time by Priority")
    plt.xlabel("Priority")
    plt.ylabel("Resolution Time (Hours)")
    plt.yscale("symlog")
    save_plot("resolution_time_by_priority.png")

    top_box_categories = avg_by_category.index.tolist()[:10]
    boxplot_df = valid_resolution[valid_resolution["category"].isin(top_box_categories)].copy()
    plt.figure(figsize=(14, 6))
    sns.boxplot(data=boxplot_df, x="category", y="resolution_time_hours", order=top_box_categories)
    plt.title("Resolution Time by Category")
    plt.xlabel("Category")
    plt.ylabel("Resolution Time (Hours)")
    plt.xticks(rotation=45, ha="right")
    plt.yscale("symlog")
    save_plot("resolution_time_by_category.png")

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=valid_resolution, x="source", y="resolution_time_hours")
    plt.title("Resolution Time by Source")
    plt.xlabel("Source")
    plt.ylabel("Resolution Time (Hours)")
    plt.yscale("symlog")
    save_plot("resolution_time_by_source.png")


def data_quality_checks(df: pd.DataFrame) -> pd.DataFrame:
    print_section("F. DATA QUALITY CHECKS")
    resolution_df = add_resolution_metrics(df)

    known_statuses = {"open", "closed", "resolved", "pending"}
    issue_summary = pd.DataFrame(
        [
            {
                "issue_type": "missing_created_date",
                "affected_rows": int(resolution_df["created_date"].isna().sum()),
            },
            {
                "issue_type": "resolved_before_created",
                "affected_rows": int(
                    (
                        resolution_df["resolved_date"].notna()
                        & resolution_df["created_date"].notna()
                        & (resolution_df["resolved_date"] < resolution_df["created_date"])
                    ).sum()
                ),
            },
            {
                "issue_type": "missing_priority",
                "affected_rows": int(
                    resolution_df["priority"].astype(str).str.strip().str.lower().isin({"", "missing", "nan"}).sum()
                ),
            },
            {
                "issue_type": "unknown_status_values",
                "affected_rows": int(
                    (
                        ~resolution_df["status"].astype(str).str.strip().str.lower().isin(known_statuses)
                    ).sum()
                ),
            },
            {
                "issue_type": "missing_description",
                "affected_rows": int(
                    resolution_df["description"].astype(str).str.strip().isin({"", "missing"}).sum()
                ),
            },
        ]
    )

    print(issue_summary.to_string(index=False))

    issue_summary.to_csv(REPORT_DIR / "data_quality_summary.csv", index=False)
    print(f"[report] Saved summary: {REPORT_DIR / 'data_quality_summary.csv'}")
    return issue_summary


def cross_source_comparison(df: pd.DataFrame) -> None:
    print_section("G. CROSS-SOURCE COMPARISON")
    priority_pct = pd.crosstab(df["source"], df["priority"], normalize="index").round(3)
    status_pct = pd.crosstab(df["source"], df["status"], normalize="index").round(3)

    print("Priority distribution across sources (share):")
    print(priority_pct.to_string())
    print("\nStatus distribution across sources (share):")
    print(status_pct.to_string())

    # Surface major differences using max-min spread across sources to help direct
    # debugging attention toward the most source-specific patterns.
    priority_diff = (priority_pct.max(axis=0) - priority_pct.min(axis=0)).sort_values(ascending=False)
    status_diff = (status_pct.max(axis=0) - status_pct.min(axis=0)).sort_values(ascending=False)

    print("\nLargest cross-source priority differences:")
    print(priority_diff.round(3).to_string())
    print("\nLargest cross-source status differences:")
    print(status_diff.round(3).to_string())


def main() -> None:
    sns.set_theme(style="whitegrid")
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.width", 160)

    prepare_report_dir()
    df = load_data()

    data_overview(df)
    status_analysis(df)
    priority_analysis(df)
    category_analysis(df)
    time_based_analysis(df)
    data_quality_checks(df)
    cross_source_comparison(df)

    print(f"\n[report] Analysis complete. Artifacts saved to: {REPORT_DIR}")


if __name__ == "__main__":
    main()
