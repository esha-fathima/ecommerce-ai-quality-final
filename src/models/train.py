
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from src.config import DATA_RAW, MODELS, REPORTS
from src.data.generate_dataset import generate_dataset
from src.features.schema import FEATURES, TARGET


def train_models():

    REPORTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    # Load dataset
    path = DATA_RAW / "software_metrics.csv"

    if not path.exists():
        generate_dataset()

    df = pd.read_csv(path)

    X = df[FEATURES]
    y = df[TARGET]

    # Split dataset
    Xtr, Xte, ytr, yte = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Machine learning models
    models = {
        "Logistic Regression": (LogisticRegression(max_iter=1000), True),
        "KNN": (KNeighborsClassifier(n_neighbors=5), True),
        "Decision Tree": (DecisionTreeClassifier(max_depth=5, random_state=42), False),
        "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=42), False)
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    rows = []
    fitted = {}
    predictions = {}
    roc_rows = []

    # Train and evaluate models
    for name, (est, scale) in models.items():

        steps = [
            ("imputer", SimpleImputer(strategy="median"))
        ]

        if scale:
            steps.append(("scaler", StandardScaler()))

        steps.append(("model", est))

        pipe = Pipeline(steps)

        scores = cross_validate(
            pipe,
            Xtr,
            ytr,
            cv=cv,
            scoring={
                "f1": "f1",
                "recall": "recall",
                "roc_auc": "roc_auc"
            }
        )

        pipe.fit(Xtr, ytr)

        pred = pipe.predict(Xte)
        prob = pipe.predict_proba(Xte)[:, 1]

        predictions[name] = {
            "predicted": pred,
            "probability": prob
        }

        rows.append({
            "model": name,
            "cv_f1": scores["test_f1"].mean(),
            "cv_recall": scores["test_recall"].mean(),
            "cv_roc_auc": scores["test_roc_auc"].mean(),
            "test_accuracy": accuracy_score(yte, pred),
            "test_precision": precision_score(yte, pred, zero_division=0),
            "test_recall": recall_score(yte, pred, zero_division=0),
            "test_f1": f1_score(yte, pred, zero_division=0),
            "test_roc_auc": roc_auc_score(yte, prob)
        })

        fitted[name] = pipe

        # Generate ROC curve points
        fpr, tpr, thresholds = roc_curve(yte, prob)

        for i in range(len(fpr)):
            roc_rows.append({
                "model": name,
                "false_positive_rate": fpr[i],
                "true_positive_rate": tpr[i],
                "threshold": thresholds[i]
            })

    # Model comparison
    result = pd.DataFrame(rows).sort_values(
        "cv_f1",
        ascending=False
    )

    result.to_csv(
        REPORTS / "model_comparison.csv",
        index=False
    )

    # Select best model using cross-validation F1
    best_name = result.iloc[0]["model"]

    best_model = fitted[best_name]

    joblib.dump(
        best_model,
        MODELS / "best_model.joblib"
    )

    # Save predictions for confusion matrix and evaluation
    prediction_data = pd.DataFrame({
        "actual": yte.to_numpy()
    })

    for name, values in predictions.items():

        safe_name = name.lower().replace(" ", "_")

        prediction_data[f"{safe_name}_predicted"] = values["predicted"]
        prediction_data[f"{safe_name}_probability"] = values["probability"]

    prediction_data.to_csv(
        REPORTS / "evaluation_predictions.csv",
        index=False
    )

    # Save confusion matrix for best model
    best_pred = predictions[best_name]["predicted"]

    cm = confusion_matrix(
        yte,
        best_pred,
        labels=[0, 1]
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Non-Defective", "Actual Defective"],
        columns=["Predicted Non-Defective", "Predicted Defective"]
    )

    cm_df.to_csv(
        REPORTS / "confusion_matrix.csv"
    )

    # Save ROC curve data
    roc_df = pd.DataFrame(roc_rows)

    roc_df.to_csv(
        REPORTS / "roc_curve_data.csv",
        index=False
    )

    # Random Forest feature importance
    rf_model = fitted["Random Forest"].named_steps["model"]

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": rf_model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    importance.to_csv(
        REPORTS / "feature_importance.csv",
        index=False
    )

    print("\nFeature Importance:")
    print(importance.to_string(index=False))

    print("\nModel Comparison:")
    print(result.to_string(index=False))

    print("\nBest Model:", best_name)

    print("\nConfusion Matrix:")
    print(cm_df)

    print("\nEvaluation files saved successfully!")

    return result


if __name__ == "__main__":
    train_models()
