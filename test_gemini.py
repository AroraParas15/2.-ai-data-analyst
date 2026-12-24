
import pandas as pd
from modules.llm import (
    ask_gemini,
    get_dataset_metadata,
    validate_instruction
)
from modules.query_engine import execute_instruction

data = {
    "Product": ["Laptop", "Mobile", "Tablet"],
    "Category": ["Electronics", "Android", "Electronics"],
    "Sales": [75000, 25000, 30000],
    "Quantity": [2, 5, 3]
}

df = pd.DataFrame(data)

metadata = get_dataset_metadata(df)

prompt = "What is the maximum sales for each category?"

response, api_error = ask_gemini(prompt, metadata)

if api_error:
    print("API Error:", api_error)

else:
    print("Raw Gemini Response:", response)

    is_valid, instruction, validation_error = validate_instruction(
        response, df
    )

    if is_valid:
        result = execute_instruction(df, instruction)

        print("User Question:", prompt)
        print("Gemini Instruction:", instruction)
        print("Final Result:", result)

    else:
        print("Validation Error:", validation_error)
