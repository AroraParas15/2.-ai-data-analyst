
import random 

def execute_instruction(df, instruction):

    operation = instruction["operation"]
    column = instruction["column"]

    if operation == "mean":
        return round(df[column].mean(),2)

    elif operation == "sum":
        return round(df[column].sum()
,2)
    elif operation == "min":
        return round(df[column].min()
,2)
    elif operation == "max":
        return round(df[column].max()
,2)
    elif operation == "count":
        return round(df[column].count(),2)

    else:
        return None