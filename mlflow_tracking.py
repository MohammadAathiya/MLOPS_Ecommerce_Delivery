
import pandas as pd
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)

# 1. Load dataset
df = pd.read_csv("dataset/set4_delivery_status.csv")

X = df.drop("delivery_status", axis=1)
y = df["delivery_status"].map({
    "on_time": 0,
    "delayed": 1
})

if y.isnull().any():
    raise ValueError("Invalid target values")

# 2. Identify columns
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

# 3. Preprocessing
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

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# 6. Create MLflow experiment
mlflow.set_tracking_uri("sqlite:///mlflow.db")

mlflow.set_experiment("Delivery_Status_Prediction")

results = []

os.makedirs("models", exist_ok=True)

# 7. Train and log both models
for name, model in models.items():

    with mlflow.start_run(run_name=name):

        pipeline = Pipeline([
            ("preprocessing", preprocessor),
            ("model", model)
        ])

        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)

        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        # Log parameters
        mlflow.log_param("model_name", name)
        mlflow.log_param("test_size", 0.2)
        mlflow.log_param("random_state", 42)

        if name == "Logistic Regression":
            mlflow.log_param("max_iter", 1000)
        else:
            mlflow.log_param("n_estimators", 100)

        # Log metrics
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("f1_score", f1)

        # Log confusion matrix
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
        plt.title(name + " Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")

        image_path = f"models/{name.replace(' ', '_')}_mlflow_cm.png"
        plt.savefig(image_path)
        plt.close()

        mlflow.log_artifact(image_path)

        # Log trained model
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

        print("\nLogged:", name)
        print("Accuracy:", accuracy)
        print("F1 Score:", f1)

# 8. Compare models
results_df = pd.DataFrame(results)

print("\n========== MLflow Model Comparison ==========")
print(results_df.to_string(index=False))

# 9. Save best model
best_name = results_df.sort_values(
    "F1 Score", ascending=False
).iloc[0]["Model"]

best_model = Pipeline([
    ("preprocessing", preprocessor),
    ("model", models[best_name])
])

best_model.fit(X_train, y_train)

joblib.dump(best_model, "models/best_model.pkl")

print("\nBest Model:", best_name)
print("MLflow tracking completed!")
