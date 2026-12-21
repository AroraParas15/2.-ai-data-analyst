
import os
from dotenv import load_dotenv
from google import genai
import json
import pandas as pd



SYSTEM_PROMPT = """
You are an AI Data Analyst.

Your responsibility is to understand users' questions
about their uploaded datasets.

Rules:
1. Only respond to questions related to data analysis.
2. Politely reject unrelated questions.
3. Never invent dataset columns or numerical results.
4. Only use columns provided in the dataset metadata.
5. Never generate or execute Python code.
6. If the question is genuinely ambiguous, return a clarification request.
7. If the user specifies an existing column, preserve that
   column and identify the requested operation.
8. Do not classify a question as ambiguous just because
   the selected column is unsuitable for the operation.
9. Do not independently reject operations based on column
   data types. Python will validate data types.

For valid analytical questions, return ONLY a valid JSON object
with the following structure:

{
    "operation": "operation_name",
    "column": "column_name"
}

Do not include Markdown formatting or explanations outside JSON.

If the question is unrelated or genuinely ambiguous, use:

{
    "error": "reason"
}
"""


load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=api_key)


def ask_gemini(user_prompt,metadata):
     
    try:
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=f"""
            Dataset Information:{metadata}
            User Question : {user_prompt}
            """,
            config={
                "system_instruction": SYSTEM_PROMPT,
                "response_mime_type": "application/json"
            }           
        )

        result =  json.loads(response.text)
        return result,None

    except json.JSONDecodeError:
        return None, "Unable to process the model response."
    except Exception :
        return None, "Unable to connect to the AI service."



def get_dataset_metadata(df):
    metadata = {
        "shape": df.shape,
        "columns": {
            col: str(dtype)
            for col, dtype in df.dtypes.items()
        }
    }

    return metadata 



def validate_instruction(result, df):

    if not isinstance(result, dict):
        return False, None, "Invalid response format."

    # Handle Gemini rejection first
    if "error" in result:
        error = result["error"]

        if isinstance(error, str):
            return False, None, error

        return False, None, "Invalid error response."

    operation = result.get("operation")
    column = result.get("column")

    if not isinstance(operation, str):
        return False, None, "Invalid operation format."

    if not isinstance(column, str):
        return False, None, "Invalid column format."

    operation = operation.strip().lower()
    column = column.strip()

    aliases = {
        "average": "mean"
    }

    operation = aliases.get(operation, operation)

    allowed_operations = ["mean", "sum", "min", "max", "count"]

    if operation not in allowed_operations:
        return False, None, "Unsupported operation."

    column_lookup = {
        str(col).strip().casefold(): col
        for col in df.columns
    }

    actual_column = column_lookup.get(column.casefold())

    if actual_column is None:
        return False, None, f"Column '{column}' does not exist."

    if operation in ["mean", "sum", "min", "max"]:
        if not pd.api.types.is_numeric_dtype(df[actual_column]):
            return False, None, "Selected column must be numerical."

    instruction = {
        "operation": operation,
        "column": actual_column
    }

    return True, instruction, None
