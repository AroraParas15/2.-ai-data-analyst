import pandas as pd
from datetime import datetime


def build_report_data(
    df,
    anomalies=None,
    automated_insights=None,
    qa_history=None,
    ml_results=None,
    selected_charts=None,
    target_column=None,
    latest_prediction=None
):
    """
    Collect dataset, EDA, Q&A and ML outputs into a structured report dictionary.
    This module prepares data only; HTML formatting is handled by report_renderer.
    """

    # ---------------- DATASET OVERVIEW ----------------

    missing_cells = int(df.isnull().sum().sum())
    duplicate_records = int(df.duplicated().sum())

    dataset_overview = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_records": duplicate_records,
        "missing_cells": missing_cells,
        "missing_percentage": round(
            missing_cells / df.size * 100, 2
        ) if df.size else 0,
        "filename": None
    }

    # ---------------- COLUMN DICTIONARY ----------------

    column_dictionary = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Missing %": (df.isnull().mean().values * 100).round(2),
        "Unique Values": df.nunique().values
    })

    # ---------------- STATISTICAL SUMMARY ----------------
    # Retained in report_data for future use, but not rendered as a separate
    # section because it is not part of the agreed report layout.

    statistical_summary = df.describe(
        include="all"
    ).fillna("").reset_index()

    # ---------------- DATA QUALITY ----------------

    data_quality = {
        "missing_values": df.isnull().sum().to_dict(),
        "duplicate_records": duplicate_records,
        "completely_empty_columns": df.columns[
            df.isnull().all()
        ].tolist(),
        "anomalies": anomalies or []
    }

    # ---------------- KEY FINDINGS ----------------

    insights = automated_insights or {}
    key_findings = []

    for category_findings in insights.values():
        if not category_findings:
            continue

        for finding in category_findings:
            key_findings.append(str(finding))
            if len(key_findings) >= 5:
                break

        if len(key_findings) >= 5:
            break

    # Supplement with factual dataset observations until there are at least 3.
    fallback_findings = [
        (
            f"The dataset contains {df.shape[0]:,} records "
            f"across {df.shape[1]} columns."
        ),
        (
            f"{missing_cells:,} missing cells were identified, "
            f"representing {dataset_overview['missing_percentage']}% "
            f"of the dataset."
        ),
        f"The dataset contains {duplicate_records:,} duplicate records."
    ]

    for finding in fallback_findings:
        if len(key_findings) >= 3:
            break
        key_findings.append(finding)

    key_findings = key_findings[:5]

    # ---------------- QUESTIONS AND ANSWERS ----------------

    questions_answers = qa_history or []

    # ---------------- MACHINE LEARNING ----------------

    # Keep structured model output and latest prediction separate.
    # The renderer decides how to present each item.
    ml_section = ml_results

    # ---------------- FINAL REPORT STRUCTURE ----------------

    return {
        "generated_at": datetime.now().strftime("%d %B %Y, %I:%M %p"),
        "dataset_overview": dataset_overview,
        "column_dictionary": column_dictionary,
        "statistical_summary": statistical_summary,
        "data_quality": data_quality,
        "automated_insights": insights,
        "key_findings": key_findings,
        "selected_charts": selected_charts or [],
        "questions_answers": questions_answers,
        "ml_results": ml_section,
        "target_column": target_column,
        "latest_prediction": latest_prediction
    }
