
import pandas as pd
import mlflow
import mlflow.sklearn
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns

from prefect import flow, task

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# TASK 1: LOAD DATA
@task
def load_data():
    print("Loading dataset...")

    df = pd.read_csv("dataset/set4_delivery_status.csv")

    print("Dataset loaded:", df.shape)

    return df


# TASK 2: PREPROCESS DATA
@task
def preprocess_data(df):

    print("Preprocessing data...")

    X = df.drop("delivery_status", axis=1)

    y = df["delivery_status"].map({
        "on_time": 0,
        "delayed": 1
    })

    if y.isnull().any():
        raise ValueError("Invalid target values")

    num_cols = [
        "delivery_distance_km",
        "items_in_order",
        "dispatch_hour"
    ]

    cat_cols = [
        "warehouse_region",
        "weather_condition",
        "shipping_priority"
    ]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("Preprocessing completed")

    return X_train, X_test, y_train, y_test, num_cols, cat_cols


# TASK 3: TRAIN MODELS
@task
def train_models(data):

    print("Training models...")

    X_train, X_test, y_train, y_test, num_cols, cat_cols = data

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }

    trained_models = {}

    for name, model in models.items():

        # Create preprocessing pipeline
        preprocessor = ColumnTransformer([
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), num_cols),

            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]), cat_cols)
        ])

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        trained_models[name] = pipeline

        print(name, "training completed")

    return trained_models


# TASK 4: EVALUATE MODELS
@task
def evaluate_models(trained_models, data):

    print("Evaluating models...")

    X_train, X_test, y_train, y_test, num_cols, cat_cols = data

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Delivery_Status_Prediction")

    results = []

    os.makedirs("models", exist_ok=True)

    for name, pipeline in trained_models.items():

        y_pred = pipeline.predict(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(
            y_test, y_pred, zero_division=0
        )
        recall = recall_score(
            y_test, y_pred, zero_division=0
        )
        f1 = f1_score(
            y_test, y_pred, zero_division=0
        )

        # Log using MLflow
        with mlflow.start_run(run_name=name):

            mlflow.log_param("model_name", name)
            mlflow.log_param("test_size", 0.2)
            mlflow.log_param("random_state", 42)

            if name == "Logistic Regression":
                mlflow.log_param("max_iter", 1000)
            else:
                mlflow.log_param("n_estimators", 100)

            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            mlflow.log_metric("f1_score", f1)

            # Confusion matrix
            cm = confusion_matrix(y_test, y_pred)

            plt.figure(figsize=(5, 4))

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues"
            )

            plt.title(name + " Confusion Matrix")

            image_path = (
                "models/" +
                name.lower().replace(" ", "_") +
                "_pipeline_cm.png"
            )

            plt.savefig(image_path)
            plt.close()

            mlflow.log_artifact(image_path)

            # Log model
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                serialization_format="cloudpickle"
            )

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

    # Compare models
    results_df = pd.DataFrame(results)

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    # Select best model
    best_name = results_df.sort_values(
        "F1 Score", ascending=False
    ).iloc[0]["Model"]

    best_model = trained_models[best_name]

    joblib.dump(best_model, "models/best_model.pkl")

    print("\nBest Model:", best_name)
    print("Best model saved successfully")

    return best_name


# COMPLETE PREFECT PIPELINE
@flow(name="Ecommerce-Delivery-ML-Pipeline")
def delivery_pipeline():

    print("\nSTARTING DELIVERY PREDICTION PIPELINE")

    df = load_data()

    data = preprocess_data(df)

    trained_models = train_models(data)

    best_model = evaluate_models(trained_models, data)

    print("\nPIPELINE EXECUTION COMPLETED")

    return best_model


# EXECUTE PIPELINE
if __name__ == "__main__":
    delivery_pipeline()
