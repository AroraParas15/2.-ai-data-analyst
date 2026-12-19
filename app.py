import streamlit as st
st.title("Ai Data Analyst")
st.write("Upload your CSV file and ask questions about your data.")
st.subheader("Upload your dataset in csv format")
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])


import pandas as pd
if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.subheader("Dataset Preview") # Dataset Preview
    st.dataframe(df)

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

    col1, col2 = st.columns(2)

    col1.metric("Numerical Columns", len(numerical_cols))
    col2.metric("Categorical Columns", len(categorical_cols))

    column_info = pd.DataFrame({
        "Column Name": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Category": [
            "Numerical" if col in numerical_cols else "Categorical"
            for col in df.columns
        ],
        "Missing Values": df.isnull().sum().values,
        "Missing (%)": (df.isnull().mean() * 100).round(2).values
    })

    st.dataframe(column_info, use_container_width=True)

    # Data Quality Insights

    st.subheader("Data Quality Insights")
    col1, col2 = st.columns(2)
    col1.metric("Duplicate Records: ", df.duplicated().sum())
    col2.metric("Completely Empty Columns: ", df.isnull().all().sum())