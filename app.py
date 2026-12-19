import streamlit as st
st.title("Ai Data Analyst")
st.write("Upload your CSV file and ask questions about your data.")
st.subheader("Upload your dataset in csv format")
st.file_uploader("Upload CSV", type=["csv"])
