import streamlit as st
import pandas as pd
from modules.data_loader import load_csv
from modules.eda import (get_numerical_columns,get_categorical_columns,get_categorical_distribution_data,detect_categorical_anomalies,detect_numerical_outliers,analyse_boolean_distribution,detect_datetime_anomalies)
from modules.visualization import (plot_numerical_distributions,plot_categorical_distribution)
from modules.eda import calculate_correlation
from modules.visualization import plot_correlation_heatmap
from modules.insights import generate_automated_insights
from modules.llm import (ask_gemini, get_dataset_metadata, validate_instruction)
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
            plot_numerical_distributions(df, selected_cols)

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

                plot_categorical_distribution(distribution_data, col)

    else:
        st.info("No suitable categorical columns found in this dataset.")


    # ---------------- CORRELATION ANALYSIS ----------------

    st.subheader("Correlation Analysis")

    show_correlation = st.checkbox("Show correlation heatmap")

    if show_correlation:

        correlation_matrix = calculate_correlation(df)

        if correlation_matrix is not None:
            plot_correlation_heatmap(correlation_matrix)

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

    st.write("Ask questions about your uploaded dataset ")

    with st.form("data_analysis_form"):
        user_question = st.text_input(
            "Ask a question about your dataset",
            placeholder="Example: What is the average sales?"
        )

        submit_question = st.form_submit_button("Analyse")

    if submit_question:

        if not user_question.strip():
            st.warning("Please enter a question.")

        else:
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
                            result = execute_instruction(df,instruction)

                            st.subheader("Analysis Result")
                            st.write(f"**Your question:** {user_question}")
                            st.write(f"**Operation:** {instruction['operation']}")
                            st.write(f"**Column:** {instruction['column']}")
                            st.metric("Result", result)

                        except Exception:
                            st.error(
                                "Unable to complete this calculation. "
                                "Please try another question."
                            )
