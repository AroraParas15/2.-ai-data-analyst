
import streamlit as st
import pandas as pd
import hashlib
from modules.data_loader import load_csv

from modules.eda import (
    get_numerical_columns,
    get_categorical_columns,
    get_categorical_distribution_data,
    detect_categorical_anomalies,
    detect_numerical_outliers,
    analyse_boolean_distribution,
    detect_datetime_anomalies,
    calculate_correlation
)

from modules.visualization import (
    plot_numerical_distributions,
    plot_categorical_distribution,
    plot_correlation_heatmap,
    build_chart,get_chart_data
)

from modules.insights import generate_automated_insights

from modules.llm import (
    ask_gemini,
    get_dataset_metadata,
    validate_instruction,
    explain_result,serialize_result,
    explain_ml_results
)

from modules.query_engine import execute_instruction

from modules.ml_engine import (
    check_target,
    select_features,
    run_ml_pipeline,
    predict_new_data
)

from modules.report_builder import build_report_data
from modules.report_renderer import render_html_report

st.set_page_config(
    page_title="AI Data Analyst",
    page_icon="📊",
    layout="wide"
)

st.title("AI Data Analyst")
st.write("Upload your CSV file and explore it using analysis, visualisations, machine learning and natural language.")

with st.sidebar:
    st.header("Dataset")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    st.caption("Upload a dataset to unlock the analysis workspace.")

if uploaded_file is None:
    st.info("Upload a CSV file from the sidebar to get started.")
    st.stop()

if uploaded_file is not None:
    # Identify the uploaded dataset
    file_hash = hashlib.sha256(
        uploaded_file.getvalue()
    ).hexdigest()

    previous_file_hash = st.session_state.get(
        "current_file_hash"
    )

    # Reset previous dataset's analysis when a new file is uploaded
    if previous_file_hash != file_hash:

        keys_to_reset = [
            "report_qa_history",
            "analysis_result",
            "analysis_figure",
            "analysis_chart_data",
            "analysis_explanation",
            "analysis_history_index",
            "analysis_question",
            "analysis_operation",

            "report_numerical_charts",
            "report_categorical_charts",
            "report_correlation_chart",

            "ml_target_validation",
            "ml_target_column",
            "ml_feature_columns",
            "ml_results",
            "ml_explanation",
            "ml_explanation_error",
            "ml_training_requested"
        ]

        for key in keys_to_reset:
            st.session_state.pop(key, None)

        st.session_state["current_file_hash"] = file_hash

    df, error = load_csv(uploaded_file)

    if error:
        st.error(error)
        st.stop()
    overview_tab, quality_tab, explore_tab, ask_tab, ml_tab, report_tab = st.tabs(["Overview", "Data Quality", "Explore", "Ask AI", "ML", "Report"])

    with overview_tab:

            # ---------------- OVERVIEW ----------------
            st.subheader("Dataset Preview")
            PREVIEW_ROWS = 10
            st.caption(f"Showing first {min(PREVIEW_ROWS, len(df))} of {len(df)} rows")
            st.dataframe(df.head(PREVIEW_ROWS), use_container_width=True)

            st.subheader("Dataset Health")
            numerical_cols = df.select_dtypes(include="number").columns
            categorical_cols = df.select_dtypes(include=["object", "category"]).columns
            datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns
            boolean_cols = df.select_dtypes(include="bool").columns

            missing_cells = int(df.isna().sum().sum())
            total_cells = int(df.shape[0] * df.shape[1])
            missing_pct = (missing_cells / total_cells * 100) if total_cells else 0.0
            duplicate_count = int(df.duplicated().sum())

            kpi_items = [
                ("Rows", f"{df.shape[0]:,}"),
                ("Columns", f"{df.shape[1]:,}"),
                ("Missing values", f"{missing_pct:.1f}%"),
                ("Duplicates", f"{duplicate_count:,}"),
                ("Numerical", f"{len(numerical_cols):,}"),
                ("Categorical", f"{len(categorical_cols):,}"),
            ]
            if len(datetime_cols) > 0:
                kpi_items.append(("Datetime", f"{len(datetime_cols):,}"))
            if len(boolean_cols) > 0:
                kpi_items.append(("Boolean", f"{len(boolean_cols):,}"))

            kpi_columns = st.columns(len(kpi_items))
            for metric_column, (label, value) in zip(kpi_columns, kpi_items):
                metric_column.metric(label, value)

            st.subheader("Statistical Summary")
            summary = df.describe(include="number").round(2)
            if not summary.empty:
                st.dataframe(summary.style.format("{:,.2f}"), use_container_width=True)
            else:
                st.info("No numerical columns are available for a statistical summary.")

            st.subheader("Column Information")
            column_info = pd.DataFrame({
                "Column Name": df.columns,
                "Data Type": df.dtypes.astype(str).values,
                "Category": [
                    "Numerical" if col in numerical_cols
                    else "Categorical" if col in categorical_cols
                    else "Datetime" if col in datetime_cols
                    else "Boolean" if col in boolean_cols
                    else "Other"
                    for col in df.columns
                ]
            })
            st.dataframe(column_info, use_container_width=True, hide_index=True)

    with quality_tab:
            st.header("Data Quality")
            # Data Quality Insights

            st.subheader("Data Quality Insights")
            col1, col2 = st.columns(2)
            col1.metric("Duplicate Records: ", df.duplicated().sum())
            col2.metric("Completely Empty Columns: ", df.isnull().all().sum())
                # ---------------- DATA ANOMALY DETECTION ----------------

            st.header("Data Anomaly Detection")

            st.write(
                "Identifying potential anomalies across different data types in the uploaded dataset.")


            numerical_anomalies = detect_numerical_outliers(df)
            categorical_anomalies = detect_categorical_anomalies(df)
            boolean_anomalies = analyse_boolean_distribution(df)
            datetime_anomalies = detect_datetime_anomalies(df)


            all_anomalies = (
                numerical_anomalies
                + categorical_anomalies
                + boolean_anomalies
                + datetime_anomalies
            )

            # Display results
            if all_anomalies:
                anomalies_df = pd.DataFrame(all_anomalies)

                st.write(f"Total potential anomalies detected: {len(anomalies_df)}")

                st.dataframe(
                    anomalies_df,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.success("No potential anomalies detected.")




            st.header("Automated Insights")

            automated_insights = generate_automated_insights(df)

            # Keep only categories that contain insights
            available_insights = {
                category: insights
                for category, insights in automated_insights.items()
                if insights
            }

            total_insights = sum(
                len(insights)
                for insights in available_insights.values()
            )

            # Summary
            if total_insights > 0:

                st.caption(f"{total_insights} observations identified in your dataset.")

                # Display each category
                for category, insights in available_insights.items():

                    with st.container(border=True):

                        st.subheader(category)

                        for insight in insights:
                            st.markdown(f"- {insight}")

            else:

                st.success("No significant issues or patterns detected in this dataset.")

    with explore_tab:
            st.header("Explore your data")
            # ---------------- NUMERICAL DISTRIBUTIONS ----------------

            st.subheader("Numerical Distributions")

            numerical_cols = get_numerical_columns(df)

            if numerical_cols:
                selected_cols = st.multiselect(
                    "Select numerical columns to visualise",
                    options=numerical_cols,
                    default=[]
                )

                if selected_cols:

                    figures = plot_numerical_distributions(df, selected_cols)

                    st.session_state["report_numerical_charts"] = [
                        {
                            "title": fig.layout.title.text or f"Numerical Distribution {i+1}",
                            "figure": fig
                        }
                        for i, fig in enumerate(figures)
                    ]

                    for i, fig in enumerate(figures):
                        st.plotly_chart(fig,use_container_width=True,key=f"numerical_distribution_{i}")

            else:
                st.info("No numerical columns found in this dataset.")


            # ---------------- CATEGORICAL DISTRIBUTIONS ----------------


            # ---------------- CATEGORICAL DISTRIBUTIONS ----------------

            st.subheader("Categorical Distributions")

            categorical_cols = get_categorical_columns(df)

            # Reset stored charts on every rerun
            st.session_state["report_categorical_charts"] = []

            if categorical_cols:

                selected_cols = st.multiselect(
                    "Select categorical columns to visualise",
                    options=categorical_cols,
                    default=[]
                )

                if selected_cols:

                    top_n = st.selectbox(
                        "Number of categories to display",
                        options=[5, 10, 15, 20],
                        index=1
                    )

                    for col in selected_cols:

                        distribution_data = get_categorical_distribution_data(
                            df,
                            col,
                            top_n
                        )

                        fig = plot_categorical_distribution(
                            distribution_data,
                            col
                        )

                        # Store chart for report generation
                        st.session_state["report_categorical_charts"].append({
                            "title": f"Distribution of {col}",
                            "figure": fig
                        })

                        st.plotly_chart(
                            fig,
                            use_container_width=True,
                            key=f"categorical_distribution_{col}"
                        )

            else:
                st.info("No suitable categorical columns found in this dataset.")



            # ---------------- CORRELATION ANALYSIS ----------------

            st.subheader("Correlation Analysis")

            # Reset stored correlation chart
            st.session_state["report_correlation_chart"] = []

            show_correlation = st.checkbox("Show correlation heatmap")

            if show_correlation:

                correlation_matrix = calculate_correlation(df)

                if correlation_matrix is not None:

                    fig = plot_correlation_heatmap(correlation_matrix)

                    if fig is not None:

                        # Store heatmap for report generation
                        st.session_state["report_correlation_chart"] = [
                            {
                                "title": "Correlation Heatmap",
                                "figure": fig
                            }
                        ]

                        st.plotly_chart(
                            fig,
                            use_container_width=True,
                            key="correlation_heatmap"
                        )

                    else:
                        st.info("Unable to generate correlation heatmap.")

                else:
                    st.info("At least two numerical columns are required.")



    with ml_tab:
            # ---------------- MACHINE LEARNING ANALYSIS ----------------

            st.header("Machine Learning Analysis")
            st.caption("Build predictive models and explore what your data can tell you.")

            # ---------------- TARGET SELECTION ----------------

            with st.form("ml_target_form"):
                target_column = st.selectbox(
                    "What would you like to predict?",
                    options=df.columns.tolist()
                )
                submit_target = st.form_submit_button("Continue")

            if submit_target:
                target_result, error = check_target(df, target_column)

                if error:
                    st.error(error)

                    for key in [
                        "ml_target_validation",
                        "ml_target_column",
                        "ml_feature_columns",
                        "ml_results",
                        "ml_explanation",
                        "ml_training_requested"
                    ]:
                        st.session_state.pop(key, None)

                else:
                    st.session_state["ml_target_validation"] = target_result
                    st.session_state["ml_target_column"] = target_column

                    for key in [
                        "ml_feature_columns",
                        "ml_results",
                        "ml_explanation",
                        "ml_training_requested"
                    ]:
                        st.session_state.pop(key, None)

            # ---------------- FEATURE SELECTION ----------------

            if "ml_target_validation" in st.session_state:

                target_result = st.session_state["ml_target_validation"]
                target_column = st.session_state["ml_target_column"]

                st.caption(
                    f"Prediction type: {target_result['task_type'].title()} "
                    f" · {target_result['valid_rows']} valid records"
                )

                for warning in target_result["warnings"]:
                    st.warning(warning)

                feature_result, feature_error = select_features(df, target_column)

                if feature_error:
                    st.error(feature_error)

                else:
                    suggested_features = feature_result["selected_features"]

                    st.subheader("Choose input features")
                    st.caption(
                        "Select the columns the model should use to make predictions."
                    )

                    with st.form("ml_feature_form"):

                        selected_features = st.multiselect(
                            "Features",
                            options=suggested_features,
                            default=suggested_features
                        )

                        submit_features = st.form_submit_button(
                            "Train Model",
                            type="primary"
                        )

                    if submit_features:

                        if not selected_features:
                            st.warning("Please select at least one feature.")

                            for key in [
                                "ml_feature_columns",
                                "ml_results",
                                "ml_explanation",
                                "ml_training_requested"
                            ]:
                                st.session_state.pop(key, None)

                        else:
                            st.session_state["ml_feature_columns"] = selected_features
                            st.session_state["ml_training_requested"] = True

                            st.session_state.pop("ml_results", None)
                            st.session_state.pop("ml_explanation", None)

                    if feature_result["excluded_features"]:
                        with st.expander("View excluded columns"):
                            for column, reason in feature_result["excluded_features"].items():
                                st.write(f"**{column}:** {reason}")

            # ---------------- AUTOMATIC MODEL TRAINING ----------------

            if st.session_state.get("ml_training_requested", False):

                with st.spinner("Training and evaluating models..."):

                    ml_results, ml_error = run_ml_pipeline(
                        df,
                        st.session_state["ml_target_column"],
                        st.session_state["ml_feature_columns"],
                        st.session_state["ml_target_validation"]["task_type"]
                    )

                st.session_state["ml_training_requested"] = False

                if ml_error:
                    st.error(ml_error)
                    st.session_state.pop("ml_results", None)
                    st.session_state.pop("ml_explanation", None)

                else:
                    st.session_state["ml_results"] = ml_results

                    # Generate explanation automatically
                    with st.spinner("Generating AI insights..."):
                        explanation, explanation_error = explain_ml_results(ml_results)

                    if explanation_error:
                        st.session_state.pop("ml_explanation", None)
                        st.session_state["ml_explanation_error"] = explanation_error
                    else:
                        st.session_state["ml_explanation"] = explanation
                        st.session_state.pop("ml_explanation_error", None)

            # ---------------- DISPLAY MODEL RESULTS ----------------

            if "ml_results" in st.session_state:

                ml_results = st.session_state["ml_results"]

                evaluation_results = ml_results["evaluation_result"]["evaluation_results"]
                selection_result = ml_results["selection_result"]
                task_type = ml_results["target_validation"]["task_type"]

                st.divider()
                st.subheader("Model Performance")

                if selection_result["beats_baseline"]:

                    best_model_name = selection_result["best_model_name"]

                    st.markdown(f"**Selected model: {best_model_name}**")

                    best_metrics = evaluation_results[best_model_name]["metrics"]

                    if task_type == "classification":

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Accuracy",
                            f"{best_metrics['accuracy']:.1%}"
                        )

                        col2.metric(
                            "F1 Score",
                            f"{best_metrics['f1_score']:.1%}"
                        )

                        col3.metric(
                            "Improvement",
                            f"{selection_result['improvement']:.1%}"
                        )

                    else:

                        col1, col2, col3 = st.columns(3)

                        col1.metric(
                            "Mean Absolute Error",
                            f"{best_metrics['mae']:.2f}"
                        )

                        col2.metric(
                            "R² Score",
                            f"{best_metrics['r2_score']:.3f}"
                        )

                        col3.metric(
                            "Improvement",
                            f"{selection_result['improvement']:.1%}"
                        )

                    st.caption(
                        "The selected model outperformed the baseline model "
                        "according to the model selection criteria."
                    )

                else:
                    st.warning(selection_result["warning"])

                # ---------------- MODEL COMPARISON ----------------

                with st.expander("View model comparison"):

                    comparison_data = []

                    for model_name, result in evaluation_results.items():

                        metrics = result["metrics"]

                        if task_type == "classification":

                            comparison_data.append({
                                "Model": model_name,
                                "Accuracy": round(metrics["accuracy"], 4),
                                "Precision": round(metrics["precision"], 4),
                                "Recall": round(metrics["recall"], 4),
                                "F1 Score": round(metrics["f1_score"], 4)
                            })

                        else:

                            comparison_data.append({
                                "Model": model_name,
                                "MAE": round(metrics["mae"], 4),
                                "RMSE": round(metrics["rmse"], 4),
                                "R² Score": round(metrics["r2_score"], 4)
                            })

                    comparison_df = pd.DataFrame(comparison_data)

                    st.dataframe(
                        comparison_df,
                        use_container_width=True,
                        hide_index=True
                    )

                # ---------------- FEATURE IMPORTANCE ----------------

                feature_importance = ml_results["feature_importance"]

                if (
                    selection_result["beats_baseline"]
                    and feature_importance is not None
                    and not feature_importance.empty
                ):

                    st.subheader("What influences the predictions?")

                    top_features = (
                        feature_importance
                        .head(5)
                        .sort_values("importance_mean")
                        .set_index("feature")["importance_mean"]
                    )

                    st.bar_chart(top_features)

                    st.caption(
                        "Feature importance shows how model performance changes "
                        "when a feature is shuffled. It does not establish causation."
                    )

                # ---------------- AI EXPLANATION ----------------

                st.subheader("AI Insights")

                if "ml_explanation" in st.session_state:
                    st.markdown(st.session_state["ml_explanation"])

                elif "ml_explanation_error" in st.session_state:
                    st.warning(
                        "The model results are available, but AI explanation "
                        "could not be generated."
                    )

                # ---------------- PREDICTION ----------------

                st.divider()
                st.subheader("Make a Prediction")

                if selection_result["beats_baseline"]:

                    selected_features = st.session_state["ml_feature_columns"]

                    st.caption(
                        "Enter new values to generate a prediction using the trained model."
                    )

                    with st.form("ml_prediction_form"):

                        input_data = {}

                        input_columns = st.columns(2)

                        for index, column in enumerate(selected_features):

                            with input_columns[index % 2]:

                                if column in ml_results["prepared_data"]["numerical_columns"]:

                                    default_value = df[column].median()

                                    if pd.isna(default_value):
                                        default_value = 0.0

                                    input_data[column] = st.number_input(
                                        column.replace("_", " "),
                                        value=float(default_value),
                                        key=(
                                            f"prediction_"
                                            f"{st.session_state['ml_target_column']}_"
                                            f"{column}"
                                        )
                                    )

                                else:

                                    categories = (
                                        df[column]
                                        .dropna()
                                        .unique()
                                        .tolist()
                                    )

                                    if categories:

                                        input_data[column] = st.selectbox(
                                            column.replace("_", " "),
                                            options=categories,
                                            key=(
                                                f"prediction_"
                                                f"{st.session_state['ml_target_column']}_"
                                                f"{column}"
                                            )
                                        )

                                    else:

                                        input_data[column] = st.text_input(
                                            column.replace("_", " "),
                                            key=(
                                                f"prediction_"
                                                f"{st.session_state['ml_target_column']}_"
                                                f"{column}"
                                            )
                                        )

                        submit_prediction = st.form_submit_button(
                            "Generate Prediction",
                            type="primary"
                        )

                    if submit_prediction:

                        prediction_result, prediction_error = predict_new_data(
                            selection_result,
                            input_data
                        )

                        if prediction_error:
                            st.error(prediction_error)

                        else:

                            st.success("Prediction generated successfully.")

                            st.metric(
                                "Predicted Result",
                                str(prediction_result["prediction"])
                            )

                            if "class_probabilities" in prediction_result:

                                st.caption("Class probabilities")

                                probability_df = pd.DataFrame({
                                    "Class": list(
                                        prediction_result["class_probabilities"].keys()
                                    ),
                                    "Probability": list(
                                        prediction_result["class_probabilities"].values()
                                    )
                                })

                                probability_df["Probability"] = (
                                    probability_df["Probability"].map(
                                        lambda x: f"{x:.1%}"
                                    )
                                )

                                st.dataframe(
                                    probability_df,
                                    use_container_width=True,
                                    hide_index=True
                                )

                else:
                    st.info(
                        "Predictions are unavailable because no candidate model "
                        "sufficiently outperformed the baseline."
                    )




    with ask_tab:
            # ---------------- AI DATA ANALYST ----------------

            # Initialise Q&A history
            if "report_qa_history" not in st.session_state:
                st.session_state["report_qa_history"] = []

            st.header("Ask Your Data")
            st.write("Explore your dataset using natural language.")

            with st.form("data_analysis_form"):

                user_question = st.text_input(
                    "Ask a question about your dataset",
                    placeholder="Example: Show the top 5 products by sales"
                )

                submit_question = st.form_submit_button("Analyse")

            # ---------------- EXECUTE NEW QUESTION ----------------

            if submit_question:

                if not user_question.strip():

                    st.warning("Please enter a question.")

                else:

                    # Clear previous analysis
                    st.session_state.pop("analysis_result", None)
                    st.session_state.pop("analysis_figure", None)
                    st.session_state.pop("analysis_chart_data", None)
                    st.session_state.pop("analysis_explanation", None)
                    st.session_state.pop("analysis_history_index", None)

                    analysis_completed = False

                    with st.spinner("Analysing your question..."):

                        metadata = get_dataset_metadata(df)

                        response, api_error = ask_gemini(
                            user_question,
                            metadata
                        )

                        if api_error:

                            st.error(api_error)

                        else:

                            is_valid, instruction, validation_error = (
                                validate_instruction(response, df)
                            )

                            if not is_valid:

                                st.error(validation_error)

                            else:

                                try:

                                    operation = instruction["operation"]

                                    st.session_state["analysis_question"] = user_question
                                    st.session_state["analysis_operation"] = operation

                                    # ---------------- CHART GENERATION ----------------

                                    if operation == "chart":

                                        fig, chart_error = build_chart(
                                            df,
                                            instruction
                                        )

                                        if chart_error:

                                            st.error(chart_error)

                                        else:

                                            st.session_state["analysis_figure"] = fig

                                            chart_data = get_chart_data(fig)

                                            st.session_state["analysis_chart_data"] = chart_data

                                            # Automatically generate chart explanation
                                            if chart_data is None or chart_data.empty:

                                                st.warning(
                                                    "Chart generated, but data is unavailable for explanation."
                                                )

                                            else:

                                                payload, serialization_error = serialize_result(
                                                    chart_data
                                                )

                                                if serialization_error:

                                                    st.warning(serialization_error)

                                                else:

                                                    explanation, explanation_error = explain_result(
                                                        user_question,
                                                        payload
                                                    )

                                                    if explanation_error:

                                                        st.warning(
                                                            f"Chart generated, but explanation failed: {explanation_error}"
                                                        )

                                                    else:

                                                        st.session_state["analysis_explanation"] = explanation

                                            analysis_completed = True

                                    # ---------------- OTHER ANALYTICAL OPERATIONS ----------------

                                    else:

                                        result = execute_instruction(
                                            df,
                                            instruction
                                        )

                                        st.session_state["analysis_result"] = result

                                        analysis_completed = True

                                except Exception:

                                    st.error(
                                        "Unable to complete this analysis. "
                                        "Please try another question."
                                    )

                    # ---------------- SAVE SUCCESSFUL ANALYSIS ----------------

                    if analysis_completed:

                        if "analysis_figure" in st.session_state:

                            result_to_save = st.session_state.get(
                                "analysis_chart_data"
                            )

                            if result_to_save is None or result_to_save.empty:

                                payload = {
                                    "message": "Chart generated. Plotted data unavailable."
                                }

                                serialization_error = None

                            else:

                                payload, serialization_error = serialize_result(
                                    result_to_save
                                )

                        else:

                            result_to_save = st.session_state["analysis_result"]

                            payload, serialization_error = serialize_result(
                                result_to_save
                            )

                        if serialization_error:

                            st.warning(
                                "Analysis completed, but it could not be added "
                                "to report history."
                            )

                        else:

                            qa_entry = {
                                "question": user_question,
                                "result": payload,
                                "explanation": st.session_state.get(
                                    "analysis_explanation"
                                ),
                                "operation": st.session_state["analysis_operation"],
                                  "instruction": instruction.copy()

                            }

                            st.session_state["report_qa_history"].append(
                                qa_entry
                            )

                            st.session_state["analysis_history_index"] = (
                                len(st.session_state["report_qa_history"]) - 1
                            )

            # ---------------- DISPLAY STORED RESULTS ----------------

            if (
                "analysis_result" in st.session_state
                or "analysis_figure" in st.session_state
            ):

                st.divider()
                st.subheader("Analysis Result")

                st.caption(
                    f"Question: {st.session_state['analysis_question']}"
                )

                operation = st.session_state["analysis_operation"]

                # ---------------- DISPLAY CHART ----------------

                if "analysis_figure" in st.session_state:

                    st.plotly_chart(
                        st.session_state["analysis_figure"],
                        use_container_width=True
                    )

                # ---------------- DISPLAY NORMAL RESULTS ----------------

                else:

                    result = st.session_state["analysis_result"]

                    if operation in ["filter", "sort"]:

                        if result.empty:

                            st.info("No matching records found.")

                        else:

                            metric_label = (
                                "Matching Records"
                                if operation == "filter"
                                else "Records Displayed"
                            )

                            st.metric(metric_label, len(result))

                            st.dataframe(
                                result,
                                use_container_width=True,
                                hide_index=True
                            )

                    elif isinstance(result, pd.Series):

                        result_df = result.rename(
                            "Result"
                        ).reset_index()

                        st.dataframe(
                            result_df,
                            use_container_width=True,
                            hide_index=True
                        )

                    else:

                        st.metric("Result", result)

                    # ---------------- EXPLAIN NORMAL RESULTS ----------------

                    if not (
                        isinstance(result, pd.DataFrame) and result.empty
                    ):

                        if st.button(
                            "Explain this result",
                            key="explain_result_button_normal"
                        ):

                            with st.spinner("Generating explanation..."):

                                payload, serialization_error = serialize_result(
                                    result
                                )

                                if serialization_error:

                                    st.warning(serialization_error)

                                else:

                                    explanation, explanation_error = explain_result(
                                        st.session_state["analysis_question"],
                                        payload
                                    )

                                    if explanation_error:

                                        st.warning(explanation_error)

                                    else:

                                        st.session_state["analysis_explanation"] = explanation

                                        # Update the corresponding history entry
                                        history_index = st.session_state.get(
                                            "analysis_history_index"
                                        )

                                        if history_index is not None:

                                            st.session_state[
                                                "report_qa_history"
                                            ][history_index]["explanation"] = explanation

                # ---------------- DISPLAY AI EXPLANATION ----------------

                if "analysis_explanation" in st.session_state:

                    st.divider()
                    st.subheader("AI Insights")

                    st.markdown(
                        st.session_state["analysis_explanation"]
                    )




    with report_tab:
            st.header("Download Analysis Report")

            # ---------------- EDA CHART SELECTION ----------------

            available_charts = (
                st.session_state.get("report_numerical_charts", [])
                + st.session_state.get("report_categorical_charts", [])
                + st.session_state.get("report_correlation_chart", [])
            )

            st.subheader("Select Charts for Your Report")

            selected_charts = []

            if available_charts:

                for i, chart in enumerate(available_charts):

                    include_chart = st.checkbox(
                        chart["title"],
                        value=False,
                        key=f"report_chart_selection_{i}"
                    )

                    if include_chart:

                        selected_charts.append(chart)

            else:

                st.info(
                    "No EDA charts available. Generate some charts "
                    "in the EDA section first."
                )

            st.caption(
                f"{len(selected_charts)} chart(s) selected."
            )

            # ---------------- Q&A SELECTION ----------------

            qa_history = st.session_state.get(
                "report_qa_history", []
            )

            selected_qa = []

            if qa_history:

                st.subheader("Select Questions and Answers")

                st.caption(
                    "Choose the analyses you want to include in your report."
                )

                for i, entry in enumerate(qa_history):

                    question = entry["question"]

                    include_qa = st.checkbox(
                        question,
                        value=False,
                        key=f"report_qa_selection_{i}"
                    )

                    if include_qa:

                        selected_qa.append(entry)

                st.caption(
                    f"{len(selected_qa)} question(s) selected."
                )

            # ---------------- GENERATE REPORT ----------------

            if st.button("Generate HTML Report"):

                with st.spinner("Generating your report..."):

                    report_data = build_report_data(
                        df=df,
                        anomalies=all_anomalies,
                        automated_insights=automated_insights,
                        ml_results=st.session_state.get("ml_results"),
                        selected_charts=selected_charts,
                        qa_history=selected_qa
                    )

                    report_data["dataset_overview"]["filename"] = uploaded_file.name

                    report_bytes = render_html_report(report_data)

                    st.success("Your HTML report is ready.")

                    st.download_button(
                        label="Download HTML Report",
                        data=report_bytes,
                        file_name="AI_Data_Analyst_Report.html",
                        mime="text/html"
                    )
