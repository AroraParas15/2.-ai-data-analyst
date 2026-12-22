
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor
)


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)



from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)


from pandas.api.types import (
    is_numeric_dtype,
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_timedelta64_dtype
)

from modules.eda import is_id_like_column
from sklearn.inspection import permutation_importance

# Initial ML validation thresholds
MIN_ROWS = 100
MAX_CLASSES = 20
MIN_CLASS_SAMPLES = 10
MAX_MISSING_RATIO = 0.50


def check_target(df, target_column):

    # 1. Validate target column
    if target_column not in df.columns:
        return None, "Target column does not exist."

    target = df[target_column]

    # 2. Reject ID-like target columns
    if is_id_like_column(target_column):
        return None, (
            "This appears to be an ID column. "
            "ID columns are not suitable prediction targets."
        )

    # 3. Reject datetime and timedelta targets
    if (
        is_datetime64_any_dtype(target)
        or is_timedelta64_dtype(target)
    ):
        return None, (
            "Datetime and timedelta columns cannot currently "
            "be used as prediction targets."
        )

    # 4. Identify invalid target values
    valid_mask = target.notna()

    # Infinite values are invalid for numerical targets
    if is_numeric_dtype(target) and not is_bool_dtype(target):
        finite_mask = pd.Series(
            np.isfinite(target),
            index=target.index
        )
        valid_mask &= finite_mask

    valid_target = target[valid_mask]

    total_rows = len(df)
    valid_rows = len(valid_target)
    invalid_count = total_rows - valid_rows

    # 5. Check missing / invalid target values
    if valid_rows == 0:
        return None, "Target column contains no valid values."

    missing_ratio = invalid_count / total_rows

    if missing_ratio > MAX_MISSING_RATIO:
        return None, (
            "More than 50% of the target values are missing "
            "or invalid. This dataset is unsuitable for training."
        )

    if valid_rows < MIN_ROWS:
        return None, (
            f"At least {MIN_ROWS} valid rows are required. "
            f"Only {valid_rows} valid rows are available."
        )

    warnings = []

    if invalid_count > 0:
        warnings.append(
            f"{invalid_count} rows have missing or invalid target "
            "values and will be excluded from training."
        )

    # 6. Calculate target characteristics
    unique_count = valid_target.nunique()
    unique_ratio = unique_count / valid_rows

    if unique_count < 2:
        return None, (
            "Target column must contain at least two "
            "distinct values."
        )

    # 7. Detect classification or regression
    if is_bool_dtype(valid_target) or not is_numeric_dtype(valid_target):
        task_type = "classification"

    else:
        # Check whether numeric values are effectively integers
        values = valid_target.to_numpy(dtype=float)

        is_integer_like = np.all(
            np.isclose(values, np.round(values))
        )

        # Few distinct integer values suggest classification
        if (
            is_integer_like
            and unique_count <= MAX_CLASSES
            and unique_ratio <= 0.20
        ):
            task_type = "classification"
        else:
            task_type = "regression"

    # 8. Classification-specific validation
    class_counts = None
    rare_classes = []
    majority_class_share = None

    if task_type == "classification":

        class_counts = valid_target.value_counts()
        class_counts = class_counts[class_counts > 0]

        class_count = len(class_counts)

        if class_count < 2:
            return None, (
                "Classification requires at least two "
                "classes with valid observations."
            )

        if class_count > MAX_CLASSES:
            return None, (
                f"Target contains {class_count} classes. "
                f"The current maximum supported is {MAX_CLASSES}."
            )

        # Reject near-unique categorical targets
        if unique_ratio >= 0.90:
            return None, (
                "Almost every target value is unique. "
                "This may be an identifier or an unsuitable "
                "classification target."
            )

        # Identify rare classes
        rare_classes = (
            class_counts[class_counts < MIN_CLASS_SAMPLES]
            .index.tolist()
        )

        if rare_classes:
            warnings.append(
                f"{len(rare_classes)} classes have fewer than "
                f"{MIN_CLASS_SAMPLES} observations. "
                "A reliable stratified split may not be possible."
            )

        # Calculate majority class share
        majority_class_share = (
            class_counts.max() / class_counts.sum()
        )

        expected_class_share = 1 / class_count

        if majority_class_share > expected_class_share * 2:
            warnings.append(
                "Class imbalance detected. "
                f"The majority class represents "
                f"{majority_class_share:.1%} of the observations."
            )

    # 9. Prepare structured result
    result = {
        "target_column": target_column,
        "task_type": task_type,
        "total_rows": total_rows,
        "valid_rows": valid_rows,
        "invalid_rows": invalid_count,
        "unique_values": unique_count,
        "unique_ratio": round(unique_ratio, 4),
        "warnings": warnings,
        "rare_classes": rare_classes,
        "majority_class_share": majority_class_share,
        "valid_indices": valid_target.index.tolist()
    }

    return result, None



def select_features(df, target_column):

    if target_column not in df.columns:
        return None, "Target column does not exist."

    selected_features = []
    excluded_features = {}

    for column in df.columns:

        # Exclude target
        if column == target_column:
            excluded_features[column] = "Target column"
            continue

        series = df[column]

        # Exclude ID-like columns
        if is_id_like_column(column):
            excluded_features[column] = "ID-like column"
            continue

        # Exclude constant columns
        if series.nunique(dropna=True) <= 1:
            excluded_features[column] = "Constant or empty column"
            continue

        # Exclude columns with excessive missing values
        missing_ratio = series.isna().mean()

        if missing_ratio > MAX_MISSING_RATIO:
            excluded_features[column] = (
                "More than 50% missing values"
            )
            continue

        selected_features.append(column)

    if not selected_features:
        return None, "No suitable feature columns were found."

    return {
        "selected_features": selected_features,
        "excluded_features": excluded_features
    }, None




def prepare_data(df, target_column, feature_columns, task_type):

    # Separate features and target
    X = df[feature_columns].copy()
    y = df[target_column].copy()

    # Remove rows with invalid target values
    valid_mask = y.notna()

    if is_numeric_dtype(y) and not is_bool_dtype(y):
        valid_mask &= np.isfinite(y)

    X = X.loc[valid_mask]
    y = y.loc[valid_mask]

    # Identify numerical and categorical columns
    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    # Numerical preprocessing
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True
        ))
    ])

    # Combine preprocessing
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    # Split data
    stratify = y if task_type == "classification" else None

    if stratify is not None:
        class_counts = y.value_counts()

        if class_counts.min() < 2:
            return None, (
                "Cannot perform stratified splitting because "
                "at least one class has fewer than 2 observations."
            )

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
            stratify=stratify
        )

    except ValueError as e:
        return None, f"Unable to split dataset: {e}"

    result = {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns
    }

    return result, None




def train_models(prepared_data, task_type):

    X_train = prepared_data["X_train"]
    y_train = prepared_data["y_train"]
    preprocessor = prepared_data["preprocessor"]

    # Define candidate models
    if task_type == "classification":

        models = {
            "Baseline": DummyClassifier(strategy="most_frequent"),

            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=42
            ),

            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
                class_weight="balanced"
            )
        }

    elif task_type == "regression":

        models = {
            "Baseline": DummyRegressor(strategy="mean"),

            "Linear Regression": LinearRegression(),

            "Random Forest": RandomForestRegressor(
                n_estimators=200,
                random_state=42,
                n_jobs=-1
            )
        }

    else:
        return None, "Unsupported ML task type."

    trained_models = {}
    errors = {}

    # Train each model with its own preprocessing pipeline
    for model_name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("model", model)
        ])

        try:
            pipeline.fit(X_train, y_train)
            trained_models[model_name] = pipeline

        except Exception as e:
            errors[model_name] = str(e)

    if not trained_models:
        return None, (
            f"All models failed to train. Errors: {errors}"
        )

    return {
        "trained_models": trained_models,
        "training_errors": errors
    }, None





def evaluate_models(prepared_data, training_result, task_type):

    X_test = prepared_data["X_test"]
    y_test = prepared_data["y_test"]

    trained_models = training_result["trained_models"]

    evaluation_results = {}
    evaluation_errors = {}

    for model_name, model in trained_models.items():

        try:
            # Generate predictions on unseen test data
            predictions = model.predict(X_test)

            if task_type == "classification":

                metrics = {
                    "accuracy": accuracy_score(
                        y_test, predictions
                    ),

                    "precision": precision_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    ),

                    "recall": recall_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    ),

                    "f1_score": f1_score(
                        y_test,
                        predictions,
                        average="weighted",
                        zero_division=0
                    ),

                    "confusion_matrix": confusion_matrix(
                        y_test, predictions
                    ).tolist()
                }

            elif task_type == "regression":

                mse = mean_squared_error(
                    y_test, predictions
                )

                metrics = {
                    "mae": mean_absolute_error(
                        y_test, predictions
                    ),

                    "rmse": np.sqrt(mse),

                    "r2_score": r2_score(
                        y_test, predictions
                    )
                }

            else:
                return None, "Unsupported ML task type."

            evaluation_results[model_name] = {
                "metrics": metrics,
                "predictions": predictions
            }

        except Exception as e:
            evaluation_errors[model_name] = str(e)

    if not evaluation_results:
        return None, (
            f"All model evaluations failed: {evaluation_errors}"
        )

    return {
        "evaluation_results": evaluation_results,
        "evaluation_errors": evaluation_errors
    }, None



def select_best_model(evaluation_result, training_result, task_type):

    results = evaluation_result["evaluation_results"]

    baseline_name = "Baseline"

    if baseline_name not in results:
        return None, "Baseline model evaluation is unavailable."

    baseline_metrics = results[baseline_name]["metrics"]

    # Classification: compare weighted F1-score
    if task_type == "classification":

        baseline_score = baseline_metrics["f1_score"]
        selection_metric = "f1_score"
        minimum_improvement = 0.02

        candidates = {
            name: result["metrics"][selection_metric]
            for name, result in results.items()
            if name != baseline_name
        }

        if not candidates:
            return None, "No candidate models were evaluated."

        best_name = max(candidates, key=candidates.get)
        best_score = candidates[best_name]

        improvement = best_score - baseline_score
        beats_baseline = improvement >= minimum_improvement

    # Regression: compare MAE
    elif task_type == "regression":

        baseline_score = baseline_metrics["mae"]
        selection_metric = "mae"

        candidates = {
            name: result["metrics"][selection_metric]
            for name, result in results.items()
            if name != baseline_name
        }

        if not candidates:
            return None, "No candidate models were evaluated."

        best_name = min(candidates, key=candidates.get)
        best_score = candidates[best_name]

        # Calculate relative improvement
        if baseline_score > 0:
            improvement = (
                (baseline_score - best_score) / baseline_score
            )
        else:
            improvement = 0

        beats_baseline = improvement >= 0.05

    else:
        return None, "Unsupported ML task type."

    # Select winner only if it clearly beats baseline
    if beats_baseline:

        selected_model = training_result["trained_models"][best_name]

        return {
            "best_model_name": best_name,
            "best_model": selected_model,
            "best_score": best_score,
            "baseline_score": baseline_score,
            "selection_metric": selection_metric,
            "improvement": improvement,
            "beats_baseline": True,
            "warning": None
        }, None

    return {
        "best_model_name": None,
        "best_model": None,
        "best_score": best_score,
        "baseline_score": baseline_score,
        "selection_metric": selection_metric,
        "improvement": improvement,
        "beats_baseline": False,
        "warning": (
            "No candidate model sufficiently outperformed "
            "the baseline. A reliable winner could not be selected."
        )
    }, None




def calculate_feature_importance(
    selected_result,
    prepared_data,
    task_type
):

    # Check whether a model was selected
    if not selected_result["beats_baseline"]:
        return None, (
            "Feature importance cannot be calculated "
            "because no reliable model was selected."
        )

    model = selected_result["best_model"]

    X_test = prepared_data["X_test"]
    y_test = prepared_data["y_test"]

    # Choose scoring metric
    if task_type == "classification":
        scoring = "f1_weighted"

    elif task_type == "regression":
        scoring = "neg_mean_absolute_error"

    else:
        return None, "Unsupported ML task type."

    try:
        importance_result = permutation_importance(
            model,
            X_test,
            y_test,
            scoring=scoring,
            n_repeats=10,
            random_state=42,
            n_jobs=-1
        )

        feature_importance = pd.DataFrame({
            "feature": X_test.columns,
            "importance_mean": importance_result.importances_mean,
            "importance_std": importance_result.importances_std
        })

        feature_importance = feature_importance.sort_values(
            by="importance_mean",
            ascending=False
        ).reset_index(drop=True)

        return feature_importance, None

    except Exception as e:
        return None, (
            f"Unable to calculate feature importance: {e}"
        )




def run_ml_pipeline(df, target_column, feature_columns, task_type):

    # Step 1: Validate target
    target_result, error = check_target(df, target_column)

    if error:
        return None, error

    # Step 2: Prepare data
    prepared_data, error = prepare_data(
        df,
        target_column,
        feature_columns,
        task_type
    )

    if error:
        return None, error

    # Step 3: Train models
    training_result, error = train_models(
        prepared_data,
        task_type
    )

    if error:
        return None, error

    # Step 4: Evaluate models
    evaluation_result, error = evaluate_models(
        prepared_data,
        training_result,
        task_type
    )

    if error:
        return None, error

    # Step 5: Select best model
    selection_result, error = select_best_model(
        evaluation_result,
        training_result,
        task_type
    )

    if error:
        return None, error

    # Step 6: Calculate feature importance
    importance_result = None
    importance_error = None

    if selection_result["beats_baseline"]:
        importance_result, importance_error = (
            calculate_feature_importance(
                selection_result,
                prepared_data,
                task_type
            )
        )

    return {
        "target_validation": target_result,
        "prepared_data": prepared_data,
        "training_result": training_result,
        "evaluation_result": evaluation_result,
        "selection_result": selection_result,
        "feature_importance": importance_result,
        "feature_importance_error": importance_error
    }, None





def predict_new_data(selected_result, input_data):

    # Check model availability
    if not selected_result.get("beats_baseline"):
        return None, (
            "Prediction unavailable because no reliable "
            "model was selected."
        )

    model = selected_result.get("best_model")

    if model is None:
        return None, "Selected model is unavailable."

    try:
        # Convert input dictionary into DataFrame
        input_df = pd.DataFrame([input_data])

        # Generate prediction using fitted pipeline
        prediction = model.predict(input_df)

        result = {
            "prediction": prediction[0]
        }

        # Return probabilities for classification
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]

            result["class_probabilities"] = {
                str(class_name): float(probability)
                for class_name, probability
                in zip(model.classes_, probabilities)
            }

        return result, None

    except Exception as e:
        return None, f"Unable to generate prediction: {e}"
