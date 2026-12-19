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


    st.write("Data Types of Columns:")
    st.write(df.dtypes)
    st.subheader("Missing value Analysis:")
    missing_values = df.isnull().sum()
    missing_percentage = df.isnull().mean() * 100

    missing_summary = pd.DataFrame({
        "Missing Values": missing_values,
        "Missing Percentage (%)": missing_percentage
    })

    st.dataframe(missing_summary)

   