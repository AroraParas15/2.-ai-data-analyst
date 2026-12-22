
import streamlit as st
import pandas as pd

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

st.title("Ai Data Analyst")
st.write("Upload your CSV file and ask questions about your data.")
st.subheader("Upload your dataset in csv format")
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])



if uploaded_file is not None:
    df, error = load_csv(uploaded_file)

    if error:
        st.error(error)
        st.stop()

    st.subheader("Dataset Preview") # Dataset Preview
    PREVIEW_ROWS = 10
    st.caption(f"Showing first {min(PREVIEW_ROWS, len(df))} of {len(df)} rows")
    st.dataframe(
    df.head(PREVIEW_ROWS),
    use_container_width=True
    )

    st.subheader("Dataset Overview") # Dataset Overview
    col1,col2 = st.columns(2)
    col1.metric("Number of Rows", df.shape[0])
    col2.metric("Number of Columns", df.shape[1])

 

    # Automated EDA
    st.subheader("Statistical Summary")
    st.dataframe(df.describe(), use_container_width=True)

    # Column Information
    st.subheader("Column Information")

    numerical_cols = df.select_dtypes(include="number").columns
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns
    datetime_cols = df.select_dtypes(include="datetime").columns
    boolean_cols = df.select_dtypes(include="bool").columns

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Numerical", len(numerical_cols))
    col2.metric("Categorical", len(categorical_cols))
    col3.metric("Datetime", len(datetime_cols))
    col4.metric("Boolean", len(boolean_cols))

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

    st.dataframe(column_info, use_container_width=True)

    # Data Quality Insights

    st.subheader("Data Quality Insights")
    col1, col2 = st.columns(2)
    col1.metric("Duplicate Records: ", df.duplicated().sum())
    col2.metric("Completely Empty Columns: ", df.isnull().all().sum())

    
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

            for i, fig in enumerate(figures):
                st.plotly_chart(fig,use_container_width=True,key=f"numerical_distribution_{i}")

    else:
        st.info("No numerical columns found in this dataset.")


    # ---------------- CATEGORICAL DISTRIBUTIONS ----------------

    st.subheader("Categorical Distributions")

    categorical_cols = get_categorical_columns(df)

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


                fig = plot_categorical_distribution(distribution_data, col)

                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key=f"categorical_distribution_{col}"
                )

    else:
        st.info("No suitable categorical columns found in this dataset.")


    # ---------------- CORRELATION ANALYSIS ----------------

    st.subheader("Correlation Analysis")

    show_correlation = st.checkbox("Show correlation heatmap")

    if show_correlation:

        correlation_matrix = calculate_correlation(df)

        if correlation_matrix is not None:
            fig = plot_correlation_heatmap(correlation_matrix)
            if fig is not None:
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key="correlation_heatmap"
                )

            else:
                st.info("At least two numerical columns are required.")

        else:
            st.info("At least two numerical columns are required.")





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


    
# ---------------- AI DATA ANALYST ----------------

   
    

    st.header("Ask Your Data")
    st.write("Explore your dataset using natural language.")

    with st.form("data_analysis_form"):
        user_question = st.text_input(
            "Ask a question about your dataset",
            placeholder="Example: Show the top 5 products by sales"
        )

        submit_question = st.form_submit_button("Analyse")


    # Execute a new question

    # Execute a new question
    if submit_question:

        if not user_question.strip():
            st.warning("Please enter a question.")

        else:
            # Clear previous results and explanations
            st.session_state.pop("analysis_result", None)
            st.session_state.pop("analysis_figure", None)
            st.session_state.pop("analysis_chart_data", None)
            st.session_state.pop("analysis_explanation", None)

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

                                    # Extract actual plotted data
                                    chart_data = get_chart_data(fig)

                                    st.session_state["analysis_chart_data"] = chart_data

                                    # Automatically generate explanation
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

                            # ---------------- OTHER ANALYTICAL OPERATIONS ----------------

                            else:

                                result = execute_instruction(
                                    df,
                                    instruction
                                )

                                st.session_state["analysis_result"] = result

                        except Exception:
                            st.error(
                                "Unable to complete this analysis. "
                                "Please try another question."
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

                # Explain normal analytical results
                if not (
                    isinstance(result, pd.DataFrame) and result.empty
                ):

                    if st.button(
                        "Explain this result",
                        key="explain_result_button"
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

            # ---------------- DISPLAY AI EXPLANATION ----------------

            if "analysis_explanation" in st.session_state:

                st.divider()
                st.subheader("AI Insights")

                st.markdown(
                    st.session_state["analysis_explanation"]
                )
