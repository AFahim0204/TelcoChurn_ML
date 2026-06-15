import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score


def train_model(df: pd.DataFrame, target_col: str):
    """
    Trains a Random Forest model and logs results with MLflow.

    Args:
        df (pd.DataFrame): Dataset containing features and target.
        target_col (str): Name of target column.
    """

    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Create Random Forest model
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )

    # Start MLflow experiment run
    with mlflow.start_run():

        # Train model
        model.fit(X_train, y_train)

        # Make predictions
        preds = model.predict(X_test)

        # Calculate evaluation metrics
        acc = accuracy_score(y_test, preds)
        rec = recall_score(y_test, preds)

        # Log model parameters
        mlflow.log_param("n_estimators", 300)
        mlflow.log_param("max_depth", 10)

        # Log metrics
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("recall", rec)

        # Log trained model
        mlflow.sklearn.log_model(model, "model")

        # Log dataset
        train_ds = mlflow.data.from_pandas(
            df,
            source="training_data"
        )

        mlflow.log_input(
            train_ds,
            context="training"
        )

        print(
            f"Model trained. Accuracy: {acc:.4f}, Recall: {rec:.4f}"
        )