
import plotly.express as px
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns


def plot_numerical_distributions(df, selected_cols):

    for col in selected_cols:
        fig = px.histogram(
            df,
            x=col,
            title=f"Distribution of {col}",
            nbins=30
        )

        fig.update_layout(
            xaxis_title=col,
            yaxis_title="Frequency",
            template="plotly_white"
        )

        st.plotly_chart(fig, use_container_width=True)


# Categorical Data

def plot_categorical_distribution(data, column):

    fig = px.bar(
        data,
        x="Category",
        y="Count",
        title=f"Distribution of {column}",
        text="Count"
    )

    fig.update_layout(
        xaxis_title=column,
        yaxis_title="Frequency",
        template="plotly_white"
    )

    st.plotly_chart(fig, use_container_width=True)


# Heatmap
def plot_correlation_heatmap(correlation_matrix):

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        vmin=-1,
        vmax=1,
        ax=ax
    )

    ax.set_title("Correlation Heatmap")

    st.pyplot(fig)
    plt.close(fig)
