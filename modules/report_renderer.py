import pandas as pd
from html import escape


def format_instruction(instruction):
    """Convert a validated analytical instruction into plain language."""
    if not isinstance(instruction, dict):
        return "Analysis operation details unavailable."

    operation = instruction.get("operation")
    column = instruction.get("column")
    group_by = instruction.get("group_by")
    limit = instruction.get("limit")

    if operation == "sort":
        direction = "lowest first" if instruction.get("ascending") else "highest first"
        description = f"Sorted by {column}, {direction}"
        if limit is not None:
            description += f"; top {limit}"
        return description + "."

    if operation == "filter":
        return (
            f"Filtered records where {column} "
            f"{instruction.get('operator')} "
            f"{instruction.get('value')}."
        )

    if operation in ["mean", "sum", "min", "max", "count"]:
        description = f"Calculated {operation} of {column}"
        if group_by:
            description += f", grouped by {group_by}"
        return description + "."

    if operation == "chart":
        return (
            f"Generated a {instruction.get('chart_type')} chart using "
            f"{instruction.get('x_column')} and "
            f"{instruction.get('y_column')}."
        )

    return f"Performed a {operation} operation."


def get_chart_takeaway(figure, title):
    """Create a short takeaway from values already present in a Plotly figure."""
    if figure is None or not figure.data:
        return "Chart generated from the selected dataset columns."

    title_lower = str(title).lower()

    for trace in figure.data:
        trace_type = getattr(trace, "type", None)

        if trace_type == "bar":
            x_values = list(trace.x) if trace.x is not None else []
            y_values = list(trace.y) if trace.y is not None else []

            if len(x_values) == len(y_values) and y_values:
                numeric_values = pd.to_numeric(
                    pd.Series(y_values), errors="coerce"
                ).reset_index(drop=True)

                if numeric_values.notna().any():
                    max_index = int(numeric_values.idxmax())
                    max_value = numeric_values.iloc[max_index]

                    # A categorical distribution chart uses category labels and counts.
                    x_are_categories = any(
                        isinstance(value, str) for value in x_values
                    )
                    if "distribution of" in title_lower and x_are_categories:
                        return (
                            f"{x_values[max_index]} is the most frequent category, "
                            f"appearing {max_value:,.0f} times."
                        )

                    return (
                        f"{x_values[max_index]} has the highest "
                        f"plotted value ({max_value:,.2f})."
                    )

        if trace_type == "pie":
            labels = list(trace.labels) if trace.labels is not None else []
            values = list(trace.values) if trace.values is not None else []

            if labels and values and len(labels) == len(values):
                numeric_values = pd.to_numeric(
                    pd.Series(values), errors="coerce"
                ).reset_index(drop=True)

                if numeric_values.notna().any():
                    max_index = int(numeric_values.idxmax())
                    total = numeric_values.sum()
                    if total:
                        percentage = numeric_values.iloc[max_index] / total * 100
                        return (
                            f"{labels[max_index]} represents the largest "
                            f"share of the chart ({percentage:.1f}%)."
                        )

        if trace_type == "histogram":
            values = getattr(trace, "x", None)
            if values is not None:
                numeric_values = pd.to_numeric(
                    pd.Series(list(values)), errors="coerce"
                ).dropna()

                if not numeric_values.empty:
                    return (
                        f"The plotted values range from "
                        f"{numeric_values.min():,.2f} to "
                        f"{numeric_values.max():,.2f}, with a median of "
                        f"{numeric_values.median():,.2f}."
                    )

        if trace_type in ["scatter", "scattergl"]:
            x_values = getattr(trace, "x", None)
            y_values = getattr(trace, "y", None)

            if x_values is not None and y_values is not None:
                x_numeric = pd.to_numeric(
                    pd.Series(list(x_values)), errors="coerce"
                )
                y_numeric = pd.to_numeric(
                    pd.Series(list(y_values)), errors="coerce"
                )
                valid = pd.concat([x_numeric, y_numeric], axis=1).dropna()

                if len(valid) >= 2:
                    correlation = valid.iloc[:, 0].corr(valid.iloc[:, 1])
                    if pd.notna(correlation):
                        direction = (
                            "positive" if correlation > 0.2
                            else "negative" if correlation < -0.2
                            else "weak or no linear"
                        )
                        return (
                            f"The plotted variables show a {direction} linear "
                            f"relationship (correlation: {correlation:.2f})."
                        )

    return (
        f"This chart visualizes the distribution or relationship "
        f"represented by {title}."
    )


def _safe_number(value, digits=3):
    """Format numeric values without failing on missing or non-numeric values."""
    try:
        number = float(value)
        if pd.isna(number):
            return "Not available"
        return f"{number:,.{digits}f}"
    except (TypeError, ValueError):
        return escape(str(value))


def _render_dataframe(dataframe):
    """Render a DataFrame as an escaped HTML table."""
    if dataframe is None or not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        return '<p class="section-note">No information is available.</p>'
    return dataframe.to_html(index=False, escape=True)


def _render_ml_section(ml_results, target_column, latest_prediction):
    """Render model evaluation, comparison, feature importance and latest prediction."""
    html = '<h2>6. Machine Learning Analysis</h2>'

    if not isinstance(ml_results, dict):
        return html + """
            <p class="section-note">
                No machine learning model was trained for this report.
            </p>
        """

    target_validation = ml_results.get("target_validation", {})
    selection_result = ml_results.get("selection_result", {})
    evaluation_result = ml_results.get("evaluation_result", {})
    evaluation_results = evaluation_result.get("evaluation_results", {})
    task_type = target_validation.get("task_type", "Not specified")

    html += "<h3>Model Overview</h3>"
    html += "<ul>"
    html += f"<li><strong>Target column:</strong> {escape(str(target_column or 'Not available'))}</li>"
    html += f"<li><strong>Prediction type:</strong> {escape(str(task_type).title())}</li>"

    if target_validation.get("valid_rows") is not None:
        html += (
            f"<li><strong>Valid records used for target validation:</strong> "
            f"{escape(str(target_validation.get('valid_rows')))}</li>"
        )

    best_model_name = selection_result.get("best_model_name")
    beats_baseline = bool(selection_result.get("beats_baseline", False))

    if beats_baseline and best_model_name:
        html += f"<li><strong>Selected model:</strong> {escape(str(best_model_name))}</li>"
    else:
        html += "<li><strong>Selected model:</strong> No candidate model beat the baseline.</li>"

    html += "</ul>"

    if beats_baseline and best_model_name in evaluation_results:
        best_metrics = evaluation_results[best_model_name].get("metrics", {})
        metrics_df = pd.DataFrame(
            [{"Metric": key.replace("_", " ").title(), "Value": value}
             for key, value in best_metrics.items()]
        )
        html += "<h3>Selected Model Performance</h3>"
        html += _render_dataframe(metrics_df)
        improvement = selection_result.get("improvement")
        if improvement is not None:
            html += (
                f'<p><strong>Improvement over baseline:</strong> '
                f'{_safe_number(improvement * 100, 2)}%</p>'
            )
    else:
        warning = selection_result.get(
            "warning",
            "No candidate model sufficiently outperformed the baseline."
        )
        html += (
            '<p class="section-note">'
            f'{escape(str(warning))}'
            '</p>'
        )

    if evaluation_results:
        comparison_rows = []
        for model_name, result in evaluation_results.items():
            metrics = result.get("metrics", {}) if isinstance(result, dict) else {}
            row = {"Model": model_name}
            row.update({
                key.replace("_", " ").title(): value
                for key, value in metrics.items()
            })
            comparison_rows.append(row)

        html += "<h3>Model Comparison</h3>"
        html += _render_dataframe(pd.DataFrame(comparison_rows))

    feature_importance = ml_results.get("feature_importance")
    if isinstance(feature_importance, pd.DataFrame) and not feature_importance.empty:
        html += "<h3>Feature Importance</h3>"
        display_columns = [
            column for column in ["feature", "importance_mean", "importance_std"]
            if column in feature_importance.columns
        ]
        if display_columns:
            importance_df = (
                feature_importance[display_columns]
                .sort_values(
                    "importance_mean",
                    ascending=False
                )
                .head(5)
                .copy()
            )
            importance_df.columns = [
                column.replace("_", " ").title()
                for column in importance_df.columns
            ]
            html += _render_dataframe(importance_df)
            html += """
                <p class="section-note">
                    Feature importance indicates how model performance changes
                    when a feature is shuffled. It does not establish causation.
                </p>
            """

    html += "<h3>Latest Prediction</h3>"
    if isinstance(latest_prediction, dict):
        input_values = latest_prediction.get("input_values", {})
        prediction_value = latest_prediction.get("prediction")
        if input_values:
            input_df = pd.DataFrame(
                [{"Input Feature": key, "Provided Value": value}
                 for key, value in input_values.items()]
            )
            html += "<p><strong>Input values</strong></p>"
            html += _render_dataframe(input_df)

        if prediction_value is not None:
            html += (
                '<p><strong>Predicted result:</strong> '
                f'{escape(str(prediction_value))}</p>'
            )

        probabilities = latest_prediction.get("class_probabilities")
        if isinstance(probabilities, dict) and probabilities:
            probability_df = pd.DataFrame(
                [{"Class": label, "Probability": f"{float(value):.1%}"}
                 for label, value in probabilities.items()]
            )
            html += "<p><strong>Class probabilities</strong></p>"
            html += _render_dataframe(probability_df)

        if prediction_value is None and not input_values:
            html += (
                '<p class="section-note">Prediction details are unavailable.</p>'
            )
    else:
        html += """
            <p class="section-note">
                No prediction has been generated in this session.
            </p>
        """

    return html


def render_html_report(report_data):
    """Convert structured report data into a downloadable HTML report."""
    overview = report_data["dataset_overview"]
    quality = report_data["data_quality"]
    columns = report_data["column_dictionary"]

    key_findings = report_data.get("key_findings", [])
    selected_charts = report_data.get("selected_charts", [])
    questions_answers = report_data.get("questions_answers", [])
    ml_results = report_data.get("ml_results")
    target_column = report_data.get("target_column")
    latest_prediction = report_data.get("latest_prediction")

    filename = escape(str(overview.get("filename") or "Uploaded Dataset"))
    generated_at = escape(str(report_data.get("generated_at", "")))

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>AI Data Analyst Report</title>
        <style>
            body {{
                font-family: Arial, sans-serif;
                margin: 40px auto;
                max-width: 1100px;
                padding: 20px;
                color: #222;
                background: #f8f9fa;
                line-height: 1.6;
            }}
            .container {{
                background: white;
                padding: 35px;
                border-radius: 10px;
            }}
            h1, h2 {{ color: #183153; }}
            h1 {{ margin-bottom: 5px; }}
            h2 {{
                border-bottom: 2px solid #e5e7eb;
                padding-bottom: 8px;
                margin-top: 35px;
            }}
            h3 {{ color: #334155; margin-top: 22px; }}
            .subtitle {{ color: #666; margin-bottom: 30px; }}
            .metrics {{
                display: grid;
                grid-template-columns: repeat(4, 1fr);
                gap: 15px;
                margin: 25px 0;
            }}
            .metric {{
                background: #f1f5f9;
                padding: 18px;
                border-radius: 8px;
            }}
            .metric h3 {{ margin: 0; font-size: 24px; color: #183153; }}
            .metric p {{ margin: 5px 0 0; color: #666; font-size: 13px; }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 15px;
                font-size: 13px;
                overflow-wrap: anywhere;
            }}
            th, td {{
                border: 1px solid #ddd;
                padding: 9px;
                text-align: left;
            }}
            th {{ background: #eaf0f6; }}
            tr:nth-child(even) {{ background: #f8fafc; }}
            .section-note {{
                color: #666;
                font-size: 14px;
                background: #f8fafc;
                padding: 15px;
                border-radius: 6px;
            }}
            .findings-box {{
                background: #eef4fa;
                border-left: 4px solid #183153;
                padding: 18px 22px;
                margin: 20px 0 30px;
                border-radius: 6px;
            }}
            .findings-box h3 {{ margin-top: 0; color: #183153; }}
            .findings-box ul {{ margin-bottom: 0; padding-left: 22px; }}
            .chart-container, .qa-card {{
                margin: 25px 0;
                padding: 15px;
                border: 1px solid #e5e7eb;
                border-radius: 8px;
                page-break-inside: avoid;
            }}
            .chart-takeaway, .qa-instruction {{
                color: #334155;
                background: #f1f5f9;
                padding: 10px 13px;
                border-radius: 5px;
                font-size: 14px;
                margin-top: 12px;
            }}
            .qa-question {{
                color: #183153;
                font-size: 16px;
                font-weight: bold;
                margin-top: 0;
            }}
            .qa-explanation {{
                background: #f1f5f9;
                padding: 14px;
                border-radius: 6px;
                margin-top: 15px;
            }}
            footer {{
                margin-top: 45px;
                padding-top: 15px;
                border-top: 1px solid #ddd;
                color: #777;
                font-size: 12px;
                text-align: center;
            }}
            @media (max-width: 700px) {{
                .metrics {{ grid-template-columns: repeat(2, 1fr); }}
                body {{ margin: 10px; padding: 5px; }}
                .container {{ padding: 18px; }}
            }}
            @media print {{
                body {{ background: white; margin: 0; }}
                .container {{ padding: 0; }}
            }}
        </style>
    </head>
    <body>
    <div class="container">
        <h1>AI Data Analyst</h1>
        <div class="subtitle">
            Automated Dataset Analysis Report<br>
            Dataset: {filename}<br>
            Generated on: {generated_at}
        </div>

        <h2>1. Dataset Overview</h2>
        <div class="metrics">
            <div class="metric"><h3>{overview["rows"]:,}</h3><p>Total Rows</p></div>
            <div class="metric"><h3>{overview["columns"]}</h3><p>Total Columns</p></div>
            <div class="metric"><h3>{overview["missing_percentage"]}%</h3><p>Missing Data</p></div>
            <div class="metric"><h3>{overview["duplicate_records"]:,}</h3><p>Duplicate Records</p></div>
        </div>
    """

    if key_findings:
        html += '<div class="findings-box"><h3>Key Findings</h3><ul>'
        for finding in key_findings:
            html += f"<li>{escape(str(finding))}</li>"
        html += "</ul></div>"

    # 2. Data Quality
    html += f"""
        <h2>2. Data Quality</h2>
        <p>Total missing cells: <strong>{overview["missing_cells"]:,}</strong></p>
        <p>Duplicate records: <strong>{quality["duplicate_records"]:,}</strong></p>
        <h3>Missing Values by Column</h3>
        {pd.DataFrame(
            list(quality["missing_values"].items()),
            columns=["Column", "Missing Values"]
        ).to_html(index=False, escape=True)}
    """

    empty_columns = quality.get("completely_empty_columns", [])
    html += "<h3>Completely Empty Columns</h3>"
    if empty_columns:
        html += "<ul>"
        for column in empty_columns:
            html += f"<li>{escape(str(column))}</li>"
        html += "</ul>"
    else:
        html += '<p class="section-note">No completely empty columns were detected.</p>'

    anomalies = quality.get("anomalies", [])
    html += "<h3>Anomaly Detection</h3>"
    if anomalies:
        anomaly_df = pd.DataFrame(anomalies)
        html += _render_dataframe(anomaly_df)
        html += (
            '<p class="section-note">Detected anomalies are potential '
            'irregularities and should be reviewed in context.</p>'
        )
    else:
        html += '<p class="section-note">No potential anomalies were detected.</p>'

    # 3. Column Dictionary
    html += f"""
        <h2>3. Column Dictionary</h2>
        {columns.to_html(index=False, escape=True)}
    """

    # 4. EDA
    html += "<h2>4. Exploratory Data Analysis</h2>"
    if selected_charts:
        rendered_chart_count = 0
        for chart in selected_charts:
            title_raw = str(chart.get("title", "EDA Chart"))
            title = escape(title_raw)
            figure = chart.get("figure")
            if figure is None:
                continue

            takeaway = get_chart_takeaway(figure, title_raw)
            include_js = "cdn" if rendered_chart_count == 0 else False
            chart_html = figure.to_html(
                full_html=False,
                include_plotlyjs=include_js,
                config={"responsive": True}
            )
            html += f"""
                <div class="chart-container">
                    <h3>{title}</h3>
                    {chart_html}
                    <div class="chart-takeaway">
                        <strong>Takeaway:</strong> {escape(takeaway)}
                    </div>
                </div>
            """
            rendered_chart_count += 1

        if rendered_chart_count == 0:
            html += '<p class="section-note">No valid charts were available.</p>'
    else:
        html += '<p class="section-note">No EDA charts were selected for this report.</p>'

    # 5. Q&A
    html += "<h2>5. Questions and Answers</h2>"
    if questions_answers:
        for index, entry in enumerate(questions_answers, start=1):
            question = escape(str(entry.get("question", "Question unavailable")))
            result = entry.get("result")
            explanation = entry.get("explanation")
            instruction = entry.get("instruction", {})
            operation_description = escape(format_instruction(instruction))

            html += f"""
                <div class="qa-card">
                    <h3 class="qa-question">Q{index}. {question}</h3>
                    <div class="qa-instruction">
                        <strong>What was calculated:</strong> {operation_description}
                    </div>
                    <h4>Analysis Result</h4>
            """

            if isinstance(result, dict) and "data" in result:
                data = result.get("data", [])
                result_columns = result.get("columns", [])
                if data:
                    result_df = pd.DataFrame(data, columns=result_columns or None)
                    html += _render_dataframe(result_df)
                    total_rows = result.get("total_rows")
                    rows_shown = result.get("rows_shown")
                    if total_rows is not None:
                        html += (
                            '<p class="section-note">Showing '
                            f'{escape(str(rows_shown))} of '
                            f'{escape(str(total_rows))} rows.</p>'
                        )
                else:
                    html += '<p class="section-note">No records were available for this query.</p>'
            elif isinstance(result, dict) and "value" in result:
                html += f'<p><strong>{escape(str(result["value"]))}</strong></p>'
            elif isinstance(result, dict) and "message" in result:
                html += f'<p>{escape(str(result["message"]))}</p>'
            elif result is not None:
                html += f'<p>{escape(str(result))}</p>'
            else:
                html += '<p class="section-note">Result details are unavailable.</p>'

            if explanation:
                html += (
                    '<div class="qa-explanation"><strong>AI Explanation</strong>'
                    f'<p>{escape(str(explanation))}</p></div>'
                )
            html += "</div>"
    else:
        html += '<p class="section-note">No Q&A analyses were selected for this report.</p>'

    # 6. Machine Learning
    html += _render_ml_section(ml_results, target_column, latest_prediction)

    # 7. Notes and Limitations
    html += """
        <h2>7. Notes and Limitations</h2>
        <ul>
            <li>Findings are based on the uploaded dataset and the analyses selected for this report.</li>
            <li>Detected anomalies are potential irregularities; they are not automatically data errors.</li>
            <li>Missing or incomplete data may affect the reliability of analytical and predictive results.</li>
            <li>Statistical relationships and feature importance do not establish causation.</li>
            <li>Model performance is an evaluation on the available validation or test data and may differ on new data.</li>
            <li>AI-generated explanations should be interpreted alongside the underlying calculated results.</li>
        </ul>
        <footer>Generated using AI Data Analyst</footer>
    </div>
    </body>
    </html>
    """

    return html.encode("utf-8")
