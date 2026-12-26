# AI Data Analyst

Upload a CSV and explore it without writing code: automated EDA, data-quality checks, natural-language questions, machine-learning models and a downloadable report.

The key design rule: **the LLM never calculates numbers and never runs code.** It only translates a question into a structured instruction and later explains results that Python has already computed and verified.

Built with Python, Streamlit, Pandas, scikit-learn, Plotly and the Gemini API


## Screenshots

### 1. Dashboard Overview
![Dashboard Overview](images/1.png)

### 2. Exploratory Data Analysis
![EDA](images/2.png)

### 3. Data Quality Insights
![Data Quality](images/3.png)

### 4. Data Visualization
![Visualizations](images/4.png)


## Features

| Tab | What it does |
|---|---|
| **Overview** | Dataset preview, row and column counts, statistical summary, column types |
| **Data Quality** | Missing values, duplicates, empty columns, and a table of *potential* anomalies (IQR outliers, rare categories, imbalanced or constant booleans, future dates) |
| **Explore** | Histograms, categorical bar charts (top N plus "Others"), correlation heatmap, and automated insights (skew, strong correlations, dominant categories, constant columns, high missing rates) |
| **Ask AI** | Ask questions in plain English: aggregations, grouping, filtering, sorting / top-N and charts, followed by a short explanation of the verified result |
| **ML** | Pick a target column, and the app detects classification or regression, trains models, compares them against a baseline and shows which columns matter |
| **Report** | Choose the charts and Q&A results to keep, then download a self-contained HTML report |

## How it works

```mermaid
flowchart LR
    U[User question] --> G1[Gemini: question to JSON instruction]
    G1 --> V{Whitelist validator}
    V -- rejected --> E[Friendly error message]
    V -- valid --> X[Pandas executor]
    X --> R[Verified result]
    R --> G2[Gemini: explains the result]
    R --> UI[Streamlit table or chart]
    G2 --> UI
```

1. The user uploads a CSV and asks a question.
2. Gemini receives the question plus the dataset's **shape and column names and types** (not the rows) and returns a JSON instruction.
3. A **whitelist validator** checks the operation, column names, data types and limits.
4. A Pandas executor maps the validated fields to real Pandas operations (boolean masks, `groupby`, `sort_values`). No generated code is ever executed.
5. Python produces the result. Gemini then writes a short plain-language explanation of that result only.

### Supported instructions

- **Aggregations:** `mean`, `sum`, `min`, `max`, `count`, optionally grouped by a column
- **Filters:** `>`, `<`, `>=`, `<=`, `==`, `!=`
- **Sorting and top-N**
- **Charts:** bar, line, scatter, histogram, pie, box, area

### Machine learning

- **Target check:** needs at least 100 valid rows, at most 20 classes, at least 10 samples per class, and no more than 50% missing target values.
- **Task detection** (classification or regression) is done in Python, not by the LLM.
- **Preprocessing pipeline:** median imputation and scaling for numeric columns; most-frequent imputation and one-hot encoding for categorical columns.
- **Split:** stratified 80/20 train/test split for classification, fixed random seed.
- **Models:** a baseline (most frequent class / mean), Logistic or Linear Regression, and Random Forest.
- **Metrics:** accuracy, precision, recall, F1 and confusion matrix for classification; MAE, RMSE and R² for regression.
- **Model selection:** Python picks the best model and recommends it **only if it beats the baseline**. Feature importance uses permutation importance on held-out data. Gemini only explains the verified metrics.

## Safety and reliability

- The LLM output is treated as **untrusted input**: every field is validated against an allowed list before anything runs.
- No `eval`, `exec` or string-built queries. Operators are mapped to fixed Pandas operations.
- Dataset-derived text is passed to the model as clearly marked data, with instructions not to follow anything inside it. Explanations use a low temperature.
- HTML report content is escaped, so cell values and column names cannot inject markup.
- Chart and result sizes are capped (for example, scatter plots sample 5,000 points, bar charts show the top 25 categories, pie charts show 10 slices).
- API failures are logged on the server, while users see short, friendly messages.
- Uploading a new file resets the session state, so answers and report selections never mix between datasets.

## Privacy

Your dataset is processed in memory and is not stored by the app. Gemini receives:

- your question,
- the dataset's shape and column names and types, and
- for explanations, the size-capped result of the analysis you requested (and ML metrics summaries).

The full dataset is never sent to Gemini.

## Tech stack

| Area | Tools |
|---|---|
| App | Streamlit |
| Data | Pandas, NumPy |
| Charts | Plotly |
| Machine learning | scikit-learn |
| LLM | Google Gemini API (`google-genai`) |
| Config | `python-dotenv`, Streamlit secrets |
| Deployment | Streamlit Community Cloud |

## Project structure

```
ai-data-analyst/
├── app.py                    # Streamlit interface (tabs and layout)
├── requirements.txt
└── modules/
    ├── data_loader.py        # CSV loading and error handling
    ├── eda.py                # Correlations, categorical summaries, anomaly detection
    ├── insights.py           # Automated insights
    ├── visualization.py      # Chart builders (return Plotly figures)
    ├── llm.py                # Gemini calls, prompts, instruction validation, explanations
    ├── query_engine.py       # Executes validated instructions with Pandas
    ├── ml_engine.py          # Target checks, pipelines, training, evaluation, importance
    ├── report_builder.py     # Collects the content selected for the report
    └── report_renderer.py    # Renders the HTML report
```

## Run it locally

```bash
git clone https://github.com/AroraParas15/ai-data-analyst.git
cd ai-data-analyst

python -m venv venv
# Windows:      venv\Scripts\activate
# macOS/Linux:  source venv/bin/activate

pip install -r requirements.txt
```

Create a `.env` file in the project folder with your own Gemini API key (get one in Google AI Studio):

```
GEMINI_API_KEY=your_key_here
```

Then start the app:

```bash
streamlit run app.py
```

`.env` is listed in `.gitignore`. Never commit your key.

## Deploy on Streamlit Community Cloud

1. Push the repository to GitHub.
2. In Streamlit Community Cloud, create a new app from the repository, with `app.py` as the main file.
3. Under **Settings, then Secrets**, add:

   ```toml
   GEMINI_API_KEY = "your_key_here"
   ```

## Limitations

- **Outliers are "potential", not errors.** The IQR rule flags many legitimate values in skewed columns such as prices or income.
- **Text filters depend on exact spelling.** The model sees column names and types, not the values, so a filter such as `City == "Delhi"` must match the data.
- **One instruction per question.** Multi-step questions (filter, then group, then sort) are not combined yet.
- **Date columns** are not supported in filters, and forecasting is not included.
- **Free-tier limits:** Gemini quota and Streamlit Cloud memory limit how much can be done at once. Very large files should be sampled.
- The Gemini model is set by the `MODEL_NAME` constant in `modules/llm.py`. Providers retire model versions, so update it if the API reports that the model is unavailable.

## Future improvements

- Multi-step instructions (filter, group and sort in one question)
- Per-prediction explanations and a prediction form for trained models
- Unit tests for the validator, target checks and anomaly detection
- PDF export of the report
- Splitting `app.py` into one module per tab

## Author

**Paras Arora** | [GitHub](https://github.com/AroraParas15)

## License

Add a license of your choice (for example MIT) as a `LICENSE` file, then name it here.
