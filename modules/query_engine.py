
def execute_instruction(df, instruction):

    operation = instruction["operation"]
    column = instruction["column"]
    group_by = instruction.get("group_by")

    # ---------------- FILTERING ----------------

    if operation == "filter":

        operator = instruction["operator"]
        value = instruction["value"]

        if operator == ">":
            return df[df[column] > value]

        elif operator == "<":
            return df[df[column] < value]

        elif operator == ">=":
            return df[df[column] >= value]

        elif operator == "<=":
            return df[df[column] <= value]

        elif operator == "==":
            return df[df[column] == value]

        elif operator == "!=":
            return df[df[column] != value]

    # ---------------- SORTING AND TOP-N ----------------

    if operation == "sort":

        ascending = instruction["ascending"]
        limit = instruction.get("limit")

        sorted_df = df.sort_values(
            by=column,
            ascending=ascending
        )

        if limit is not None:
            return sorted_df.head(limit)

        return sorted_df

    # ---------------- GROUPED CALCULATION ----------------

    if group_by is not None:

        result = df.groupby(group_by)[column].agg(operation)

        return result.round(2) if operation in ["mean", "sum"] else result

    # ---------------- NORMAL CALCULATION ----------------

    if operation == "mean":
        return round(df[column].mean(), 2)

    elif operation == "sum":
        return round(df[column].sum(), 2)

    elif operation == "min":
        return df[column].min()

    elif operation == "max":
        return df[column].max()

    elif operation == "count":
        return df[column].count()

    else:
        return None
