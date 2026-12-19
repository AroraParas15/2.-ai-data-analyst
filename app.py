import streamlit as st
import pandas as pd
from modules.data_loader import load_csv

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