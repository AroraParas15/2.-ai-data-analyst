import pandas as pd
import streamlit as st


@st.cache_data
def load_csv(file):
    try:
        df = pd.read_csv(file)

        if df.empty:
            return None, "The uploaded CSV contains no data."

        return df, None

    except pd.errors.EmptyDataError:
        return None, "The uploaded CSV file is empty."

    except pd.errors.ParserError:
        return None, "Unable to parse the CSV file. Please check its format."

    except UnicodeDecodeError:
        return None, "Unable to read the file encoding."

    except Exception as e:
        return None, f"An unexpected error occurred: {e}"