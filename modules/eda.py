import pandas as pd
import re


def get_numerical_columns(df):
    return df.select_dtypes(include="number").columns.tolist()





def get_categorical_columns(df):

    categorical_cols = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    # For small datasets, don't apply the uniqueness filter
    if len(df) < 20:
        return categorical_cols

    filtered_cols = [
        col for col in categorical_cols
        if df[col].nunique() / len(df) < 0.5
    ]

    return filtered_cols


def get_categorical_distribution_data(df, column, top_n=10):
    counts = df[column].fillna("Missing").value_counts()

    top_categories = counts.head(top_n)

    if len(counts) > top_n:
        others_count = counts.iloc[top_n:].sum()
        top_categories.loc["Others"] = others_count

    return top_categories.reset_index(name="Count").rename(
        columns={"index": "Category", column: "Category"}
    )


def calculate_correlation(df):
    numerical_df = df.select_dtypes(include="number")

    if numerical_df.shape[1] < 2:
        return None

    correlation_matrix = numerical_df.corr(method="pearson")

    return correlation_matrix







# Identify ID-like columns
def is_id_like_column(col):
    """Identify columns whose final word is exactly ID."""

    name = str(col)
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)

    words = re.split(r"[_\s]+", name.strip())

    return bool(words) and words[-1].lower() == "id"



# Numerical outlier detection using IQR
def detect_numerical_outliers(df):

    results = []

    numerical_cols = df.select_dtypes(include="number").columns

    for col in numerical_cols:

        if is_id_like_column(col):
            continue

        data = df[col].dropna()

        if len(data) < 10:
            continue

        q1 = data.quantile(0.25)
        q3 = data.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = data[
            (data < lower_bound) | (data > upper_bound)
        ]

        if not outliers.empty:

            results.append({
                "Column": col,
                "Data Type": "Numerical",
                "Issue": "Potential numerical outliers",
                "Count": len(outliers),
                "Percentage": round(
                    len(outliers) / len(data) * 100, 2
                ),
                "Details": (
                    f"Bounds: {lower_bound:.2f} to "
                    f"{upper_bound:.2f}"
                )
            })

    return results


# Categorical anomaly detection
def detect_categorical_anomalies(df, rare_threshold=0.01):

    results = []

    categorical_cols = get_categorical_columns(df)

    for col in categorical_cols:

        data = df[col].dropna()

        if data.empty:
            continue

        frequencies = data.value_counts()

        rare_categories = frequencies[
            frequencies / len(data) < rare_threshold
        ]

        if rare_categories.empty:
            continue

        # Avoid reporting when rare categories represent most records
        rare_count = int(rare_categories.sum())

        if rare_count / len(data) > 0.5:
            continue

        rare_names = rare_categories.index.tolist()

        details = ", ".join(map(str, rare_names[:5]))

        if len(rare_names) > 5:
            details += f" and {len(rare_names) - 5} more"

        results.append({
            "Column": col,
            "Data Type": "Categorical",
            "Issue": "Potential rare categories",
            "Count": rare_count,
            "Percentage": round(
                rare_count / len(data) * 100, 2
            ),
            "Details": details
        })

    return results


# Boolean distribution analysis
def analyse_boolean_distribution(df, imbalance_threshold=0.05):

    results = []

    boolean_cols = df.select_dtypes(
        include=["bool", "boolean"]
    ).columns

    for col in boolean_cols:

        data = df[col].dropna()

        if data.empty:
            continue

        frequencies = data.value_counts()

        if len(frequencies) == 1:

            results.append({
                "Column": col,
                "Data Type": "Boolean",
                "Issue": "Constant column",
                "Count": len(data),
                "Percentage": 100.0,
                "Details": f"Only value present: {frequencies.index[0]}"
            })

            continue

        minority_count = int(frequencies.min())
        minority_share = minority_count / len(data)

        if minority_share < imbalance_threshold:

            results.append({
                "Column": col,
                "Data Type": "Boolean",
                "Issue": "Potentially imbalanced distribution",
                "Count": minority_count,
                "Percentage": round(
                    minority_share * 100, 2
                ),
                "Details": str(frequencies.to_dict())
            })

    return results


# Datetime anomaly detection
def detect_datetime_anomalies(df):

    results = []

    datetime_cols = df.select_dtypes(
        include=["datetime", "datetimetz"]
    ).columns

    current_time = pd.Timestamp.now(tz="UTC")

    for col in datetime_cols:

        data = df[col].dropna()

        if data.empty:
            continue

        if isinstance(data.dtype, pd.DatetimeTZDtype):
            reference_time = current_time.tz_convert(data.dt.tz)
        else:
            reference_time = current_time.tz_localize(None)

        future_dates = data[data > reference_time]

        if not future_dates.empty:

            results.append({
                "Column": col,
                "Data Type": "Datetime",
                "Issue": "Potential future dates",
                "Count": len(future_dates),
                "Percentage": round(
                    len(future_dates) / len(data) * 100, 2
                ),
                "Details": "Dates later than current UTC time"
            })

    return results


# 7. Run all anomaly detection methods
def detect_all_anomalies(df):

    columns = [
        "Column",
        "Data Type",
        "Issue",
        "Count",
        "Percentage",
        "Details"
    ]

    results = []

    results.extend(detect_numerical_outliers(df))
    results.extend(detect_categorical_anomalies(df))
    results.extend(analyse_boolean_distribution(df))
    results.extend(detect_datetime_anomalies(df))

    return pd.DataFrame(results, columns=columns)


