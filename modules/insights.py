
import pandas as pd

from modules.eda import (
    get_categorical_columns,
    is_id_like_column,
    detect_numerical_outliers
)


# 1. Missing-value threshold alert
def get_missing_value_alerts(df, threshold=20):

    missing_percentages = df.isnull().mean() * 100

    affected_columns = missing_percentages[
        missing_percentages > threshold
    ]

    if affected_columns.empty:
        return []

    return [
        f"{len(affected_columns)} column(s) have more than "
        f"{threshold}% missing values and may need attention."
    ]


# 2. Skewness analysis
def get_skewness_insights(df, min_values=10, threshold=1):

    numerical_cols = df.select_dtypes(include="number").columns

    outlier_results = detect_numerical_outliers(df)

    outlier_columns = {
        result["Column"]: result["Count"]
        for result in outlier_results
    }

    insights = []

    for col in numerical_cols:

        if is_id_like_column(col):
            continue

        data = df[col].dropna()

        if len(data) < min_values:
            continue

        skewness = data.skew()

        if pd.isna(skewness) or abs(skewness) <= threshold:
            continue

        direction = (
            "positively" if skewness > 0
            else "negatively"
        )

        message = (
            f"{col} is highly {direction} skewed "
            f"(skewness: {skewness:.2f})."
        )

        if col in outlier_columns:
            message += (
                f" The IQR method also flagged "
                f"{outlier_columns[col]} potential outliers, "
                "so the extreme values may be genuine "
                "observations and should be investigated."
            )

        insights.append(message)

    return insights


# 3. Strongest correlations
def get_correlation_insights(df, threshold=0.7, max_pairs=3):

    numerical_df = df.select_dtypes(include="number")

    valid_columns = [
        col for col in numerical_df.columns
        if not is_id_like_column(col)
        and numerical_df[col].nunique() > 1
    ]

    numerical_df = numerical_df[valid_columns]

    if numerical_df.shape[1] < 2:
        return []

    correlation_matrix = numerical_df.corr()

    insights = []

    # Use upper triangle to avoid duplicate pairs
    for i in range(len(correlation_matrix.columns)):
        for j in range(i + 1, len(correlation_matrix.columns)):

            col1 = correlation_matrix.columns[i]
            col2 = correlation_matrix.columns[j]

            correlation = correlation_matrix.iloc[i, j]

            if pd.isna(correlation):
                continue

            if abs(correlation) >= threshold:

                relationship = (
                    "positive" if correlation > 0
                    else "negative"
                )

                insights.append({
                    "columns": (col1, col2),
                    "value": correlation,
                    "message": (
                        f"{col1} and {col2} are strongly "
                        f"{relationship} related "
                        f"(correlation: {correlation:.2f})."
                    )
                })

    # Sort by absolute correlation
    insights.sort(
        key=lambda item: abs(item["value"]),
        reverse=True
    )

    return [
        item["message"]
        for item in insights[:max_pairs]
    ]


# 4. Categorical dominance
def get_categorical_dominance_insights(
    df,
    dominance_threshold=80
):

    categorical_cols = get_categorical_columns(df)

    insights = []

    for col in categorical_cols:

        data = df[col].dropna()

        if data.empty:
            continue

        frequencies = data.value_counts()

        if frequencies.empty:
            continue

        dominant_category = frequencies.index[0]

        dominant_percentage = (
            frequencies.iloc[0] / len(data)
        ) * 100

        if dominant_percentage >= dominance_threshold:

            insights.append(
                f"In '{col}', the category "
                f"'{dominant_category}' represents "
                f"{dominant_percentage:.1f}% of non-missing "
                "records. This column may have a dominant category."
            )

    return insights


# 5. Constant and near-constant columns
def get_constant_column_insights(
    df,
    near_constant_threshold=95
):

    insights = []

    for col in df.columns:

        if is_id_like_column(col):
            continue

        data = df[col].dropna()

        if data.empty:
            continue

        unique_count = data.nunique()

        if unique_count == 1:

            insights.append(
                f"'{col}' is a constant column: "
                f"it contains only one unique value."
            )

        elif unique_count > 1:

            most_common_percentage = (
                data.value_counts(normalize=True).iloc[0] * 100
            )

            if most_common_percentage >= near_constant_threshold:

                insights.append(
                    f"'{col}' is nearly constant: "
                    f"one value accounts for "
                    f"{most_common_percentage:.1f}% of "
                    "non-missing records."
                )

    return insights


# Generate all automated insights
def generate_automated_insights(df):

    all_insights = {
        "Data Quality Alerts": get_missing_value_alerts(df),

        "Skewness Analysis": get_skewness_insights(df),

        "Correlation Analysis": get_correlation_insights(df),

        "Categorical Dominance": get_categorical_dominance_insights(df),

        "Constant Columns": get_constant_column_insights(df)
    }

    return all_insights
