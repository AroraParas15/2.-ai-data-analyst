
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
    explain_result,serialize_result
)

from modules.query_engine import execute_instruction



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
