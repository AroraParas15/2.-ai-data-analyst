
import logging

import pandas as pd
import plotly.express as px

from pandas.api.types import is_bool_dtype, is_numeric_dtype


# CONFIGURATION


logger = logging.getLogger(__name__)

TEMPLATE = "plotly_white"

MAX_SCATTER_POINTS = 5000
MAX_BARS = 25
MAX_PIE_SLICES = 10
MAX_COLOR_CATEGORIES = 12
MAX_TITLE_LENGTH = 100
MAX_HISTOGRAM_BINS = 100

ALLOWED_AGGREGATIONS = {
    "sum", "mean", "count", "min", "max"
}

AGGREGATION_ALIASES = {
    "average": "mean",
    "avg": "mean",
    "total": "sum"
}


class ChartError(Exception):
    """Error that can safely be displayed to the user."""



# COMMON HELPERS


def _style(fig):

    fig.update_layout(
        template=TEMPLATE,
        margin=dict(l=30, r=30, t=60, b=30)
    )

    return fig


def _short(value, limit=40):

    text = str(value)

    return text if len(text) <= limit else text[:limit] + "..."


def _resolve_column(name, df):
    """Resolve a column name against actual DataFrame columns."""

    if not isinstance(name, str):
        return None

    # Exact match first
    exact_matches = [
        col for col in df.columns
        if str(col) == name
    ]

    if len(exact_matches) == 1:
        return exact_matches[0]

    if len(exact_matches) > 1:
        return None

    # Case-insensitive match
    wanted = name.strip().casefold()

    matches = [
        col for col in df.columns
        if str(col).strip().casefold() == wanted
    ]

    return matches[0] if len(matches) == 1 else None


def _clamp(value, default, low, high, cast):

    try:
        value = cast(value)

    except (TypeError, ValueError, OverflowError):
        return default

    return min(max(value, low), high)


def _subset(df, *columns):
    """Select required columns and remove incomplete rows."""

    cols = list(dict.fromkeys(
        col for col in columns if col is not None
    ))

    return df[cols].dropna()


# 1. EXISTING EDA VISUALISATIONS
# All functions return figures. No Streamlit calls.


def plot_numerical_distributions(df, selected_cols):

    figures = []

    for col in selected_cols:

        data = df[[col]].dropna()

        if data.empty:
            continue

        fig = px.histogram(
            data,
            x=col,
            title=f"Distribution of {col}",
            nbins=30
        )

        fig.update_layout(
            xaxis_title=col,
            yaxis_title="Frequency"
        )

        figures.append(_style(fig))

    return figures


def plot_categorical_distribution(data, column):

    fig = px.bar(
        data,
        x="Category",
        y="Count",
        text="Count",
        title=f"Distribution of {column}"
    )

    fig.update_xaxes(type="category")

    fig.update_layout(
        xaxis_title=column,
        yaxis_title="Frequency"
    )

    return _style(fig)


def plot_correlation_heatmap(correlation_matrix):

    if correlation_matrix is None:
        return None

    if correlation_matrix.shape[0] < 2:
        return None

    fig = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        zmin=-1,
        zmax=1,
        color_continuous_scale="RdBu_r",
        aspect="auto",
        title="Correlation Heatmap"
    )

    return _style(fig)



# 2. CHART INSTRUCTION VALIDATION


CHART_SPECS = {

    "bar": {
        "required": ["x_column", "y_column"],
        "numeric": []
    },

    "line": {
        "required": ["x_column", "y_column"],
        "numeric": ["y_column"]
    },

    "area": {
        "required": ["x_column", "y_column"],
        "numeric": ["y_column"]
    },

    "scatter": {
        "required": ["x_column", "y_column"],
        "numeric": ["x_column", "y_column"]
    },

    "pie": {
        "required": ["x_column", "y_column"],
        "numeric": []
    },

    "histogram": {
        "required": ["x_column"],
        "numeric": []
    },

    "box": {
        "required": ["y_column"],
        "numeric": ["y_column"]
    }
}


def validate_chart_instruction(df, instruction):
    """
    Validate Gemini's chart instruction.

    Returns:
        (True, clean_instruction, None)
        (False, None, error_message)
    """

    if not isinstance(instruction, dict):
        return False, None, "Invalid chart instruction."

    chart_type = instruction.get("chart_type")

    if not isinstance(chart_type, str):
        return False, None, "Invalid chart type."

    chart_type = chart_type.strip().lower()

    if chart_type not in CHART_SPECS:
        return False, None, "Unsupported chart type."

    spec = CHART_SPECS[chart_type]

    clean = {
        "chart_type": chart_type
    }

    # --------------------------------------------------------
    # Resolve chart columns
    # --------------------------------------------------------

    for key in ("x_column", "y_column", "color"):

        value = instruction.get(key)

        if value is None:

            if key in spec["required"]:
                return (
                    False,
                    None,
                    f"This chart requires {key}."
                )

            continue

        actual_column = _resolve_column(value, df)

        if actual_column is None:
            return (
                False,
                None,
                f"Column '{_short(value)}' was not found."
            )

        clean[key] = actual_column

    # --------------------------------------------------------
    # Validate aggregation
    # --------------------------------------------------------

    aggregation = instruction.get("aggregation")

    if chart_type in ["bar", "pie"]:

        if aggregation is None:
            aggregation = "sum"

        if not isinstance(aggregation, str):
            return False, None, "Invalid aggregation."

        aggregation = aggregation.strip().lower()

        aggregation = AGGREGATION_ALIASES.get(
            aggregation,
            aggregation
        )

        if aggregation not in ALLOWED_AGGREGATIONS:
            return (
                False,
                None,
                f"Unsupported aggregation: {_short(aggregation)}."
            )

    else:
        aggregation = None

    clean["aggregation"] = aggregation

    # --------------------------------------------------------
    # Numeric column validation
    # --------------------------------------------------------

    for key in spec["numeric"]:

        series = df[clean[key]]

        if (
            not is_numeric_dtype(series)
            or is_bool_dtype(series)
        ):
            return (
                False,
                None,
                f"Column '{clean[key]}' must be numerical."
            )

    # Count aggregation can use non-numerical Y columns.
    # Other bar and pie aggregations require numerical Y.

    if chart_type in ["bar", "pie"]:

        y_column = clean["y_column"]

        if aggregation != "count":

            if (
                not is_numeric_dtype(df[y_column])
                or is_bool_dtype(df[y_column])
            ):
                return (
                    False,
                    None,
                    f"Column '{y_column}' must be numerical "
                    f"for {aggregation} aggregation."
                )

    # --------------------------------------------------------
    # Validate distinct axes
    # --------------------------------------------------------

    if (
        clean.get("x_column") is not None
        and clean.get("y_column") is not None
        and clean["x_column"] == clean["y_column"]
    ):
        return (
            False,
            None,
            "X-axis and Y-axis must use different columns."
        )

    # --------------------------------------------------------
    # Colour category validation
    # --------------------------------------------------------

    color = clean.get("color")

    if color is not None:

        if df[color].nunique(dropna=True) > MAX_COLOR_CATEGORIES:
            return (
                False,
                None,
                f"Column '{_short(color)}' has too many "
                "categories for colour grouping."
            )

    # --------------------------------------------------------
    # Validate title
    # --------------------------------------------------------

    title = instruction.get("title")

    clean["title"] = (
        title.strip()[:MAX_TITLE_LENGTH]
        if isinstance(title, str) and title.strip()
        else None
    )

    # --------------------------------------------------------
    # Chart-specific options
    # --------------------------------------------------------

    if chart_type == "pie":

        hole = instruction.get("hole")

        if hole is not None:

            if (
                isinstance(hole, bool)
                or not isinstance(hole, (int, float))
            ):
                return False, None, "Invalid donut hole value."

            hole = max(0.0, min(float(hole), 0.8))

        else:
            hole = 0.0

    else:
        hole = 0.0

    clean["hole"] = hole

    if chart_type == "histogram":

        nbins = _clamp(
            instruction.get("nbins"),
            30,
            5,
            MAX_HISTOGRAM_BINS,
            int
        )

    else:
        nbins = 30

    clean["nbins"] = nbins

    return True, clean, None


# ============================================================
# 3. CHART BUILDERS
# ============================================================

def _build_bar(df, instruction):

    x = instruction["x_column"]
    y = instruction["y_column"]
    color = instruction.get("color")
    aggregation = instruction["aggregation"]

    keys = [x]

    if color is not None and color != x:
        keys.append(color)

    data = (
        df.dropna(subset=[x])
        .groupby(keys, observed=True)[y]
        .agg(aggregation)
        .reset_index()
    )

    if data.empty:
        raise ChartError("No data available for this chart.")

    # Rank categories using the selected aggregation.
    # This avoids incorrectly ranking mean/min/max by sum.

    ranking = (
        df.dropna(subset=[x])
        .groupby(x, observed=True)[y]
        .agg(aggregation)
        .sort_values(ascending=False)
    )

    top_categories = ranking.head(MAX_BARS).index.tolist()

    data = data[data[x].isin(top_categories)]

    fig = px.bar(
        data,
        x=x,
        y=y,
        color=color,
        title=instruction["title"] or f"{aggregation.title()} of {y} by {x}",
        category_orders={x: top_categories}
    )

    fig.update_xaxes(type="category")

    fig.update_layout(
        yaxis_title=f"{aggregation.title()} of {y}"
    )

    return fig


def _build_line(df, instruction):

    x = instruction["x_column"]
    y = instruction["y_column"]
    color = instruction.get("color")

    data = _subset(df, x, y, color)

    if data.empty:
        raise ChartError("No complete data available for this chart.")

    data = data.sort_values(x)

    return px.line(
        data,
        x=x,
        y=y,
        color=color,
        markers=len(data) <= 200,
        title=instruction["title"] or f"{y} Trend"
    )


def _build_area(df, instruction):

    x = instruction["x_column"]
    y = instruction["y_column"]
    color = instruction.get("color")

    data = _subset(df, x, y, color)

    if data.empty:
        raise ChartError("No complete data available for this chart.")

    data = data.sort_values(x)

    return px.area(
        data,
        x=x,
        y=y,
        color=color,
        title=instruction["title"] or f"{y} Area Chart"
    )


def _build_scatter(df, instruction):

    x = instruction["x_column"]
    y = instruction["y_column"]
    color = instruction.get("color")

    data = _subset(df, x, y, color)

    if data.empty:
        raise ChartError("No complete data available for this chart.")

    title = instruction["title"] or f"{y} vs {x}"

    if len(data) > MAX_SCATTER_POINTS:

        data = data.sample(
            MAX_SCATTER_POINTS,
            random_state=0
        )

        title += (
            f" (random sample of "
            f"{MAX_SCATTER_POINTS:,} points)"
        )

    return px.scatter(
        data,
        x=x,
        y=y,
        color=color,
        title=title
    )


def _build_pie(df, instruction):

    x = instruction["x_column"]
    y = instruction["y_column"]
    aggregation = instruction["aggregation"]

    totals = (
        df.dropna(subset=[x])
        .groupby(x, observed=True)[y]
        .agg(aggregation)
        .sort_values(ascending=False)
    )

    # Pie charts cannot represent negative values.

    totals = totals[totals > 0]

    if totals.empty:
        raise ChartError(
            "There are no positive values to display in a pie chart."
        )

    # Limit the number of slices.

    if len(totals) > MAX_PIE_SLICES:

        remaining = totals.iloc[MAX_PIE_SLICES:]

        totals = totals.iloc[:MAX_PIE_SLICES].copy()

        totals.loc[
            f"Other ({len(remaining)} more)"
        ] = remaining.sum()

    data = totals.reset_index()

    data.columns = ["label", "value"]

    return px.pie(
        data,
        names="label",
        values="value",
        title=instruction["title"] or f"{y} by {x}",
        hole=instruction["hole"]
    )


def _build_histogram(df, instruction):

    x = instruction["x_column"]
    color = instruction.get("color")

    if (
        not is_numeric_dtype(df[x])
        and df[x].nunique() > MAX_BARS
    ):
        raise ChartError(
            f"Column '{_short(x)}' has too many categories "
            "for a histogram."
        )

    data = _subset(df, x, color)

    if data.empty:
        raise ChartError("No complete data available for this chart.")

    return px.histogram(
        data,
        x=x,
        color=color,
        nbins=instruction["nbins"],
        title=instruction["title"] or f"Distribution of {x}"
    )


def _build_box(df, instruction):

    y = instruction["y_column"]
    x = instruction.get("x_column")
    color = instruction.get("color")

    data = _subset(df, y, x, color)

    if data.empty:
        raise ChartError("No complete data available for this chart.")

    if x is not None:

        top_categories = (
            data[x]
            .value_counts()
            .head(MAX_BARS)
            .index
        )

        data = data[data[x].isin(top_categories)]

    return px.box(
        data,
        x=x,
        y=y,
        color=color,
        points="outliers",
        title=instruction["title"] or f"Distribution of {y}"
    )


# ============================================================
# 4. CHART DISPATCHER
# ============================================================

BUILDERS = {

    "bar": _build_bar,
    "line": _build_line,
    "area": _build_area,
    "scatter": _build_scatter,
    "pie": _build_pie,
    "histogram": _build_histogram,
    "box": _build_box

}


def build_chart(df, instruction):
    """
    Main entry point for AI-generated charts.

    Returns:
        (figure, None) on success
        (None, error_message) on failure

    Does not call Streamlit.
    """

    is_valid, clean_instruction, error = (
        validate_chart_instruction(df, instruction)
    )

    if not is_valid:
        return None, error

    try:

        chart_type = clean_instruction["chart_type"]

        fig = BUILDERS[chart_type](
            df,
            clean_instruction
        )

        return _style(fig), None

    except ChartError as error:
        return None, str(error)

    except Exception:

        logger.exception(
            "Chart generation failed for instruction: %s",
            clean_instruction
        )

        return (
            None,
            "Unable to generate this chart. "
            "Please check the selected columns and chart type."
        )


def get_chart_data(fig):
    """
    Extract the actual plotted data from a Plotly figure.
    Returns a DataFrame suitable for result serialization.
    """

    if fig is None or not fig.data:
        return None

    frames = []

    for trace in fig.data:

        trace_type = trace.type

        if trace_type == "pie":
            data = pd.DataFrame({
                "Category": list(trace.labels),
                "Value": list(trace.values)
            })

        elif trace_type == "histogram":
            if trace.x is None:
                continue

            data = pd.DataFrame({
                "Value": list(trace.x)
            })

        else:
            if trace.y is None:
                continue

            data_dict = {
                "Y": list(trace.y)
            }

            if trace.x is not None:
                data_dict["X"] = list(trace.x)

            data = pd.DataFrame(data_dict)

        if trace.name:
            data["Series"] = trace.name

        frames.append(data)

    if not frames:
        return None

    return pd.concat(frames, ignore_index=True)

