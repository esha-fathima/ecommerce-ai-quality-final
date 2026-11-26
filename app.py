
import json
import pandas as pd
import streamlit as st
import joblib
import matplotlib.pyplot as plt
import numpy as np

from src.config import DATA_RAW, MODELS, REPORTS
from src.data.generate_dataset import generate_dataset
from src.models.train import train_models
from src.analysis.run_checks import main as run_checks
from src.features.schema import FEATURES


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="E-Commerce AI Quality Analytics",
    layout="wide"
)

st.title("AI-Based Defect Prediction & Bug Detection")

st.caption(
    "E-commerce software quality analytics | Synthetic educational simulation"
)


# ==================================================
# SIDEBAR CONTROLS
# ==================================================

with st.sidebar:

    st.header("Project Controls")

    if st.button("1. Generate Dataset"):

        generate_dataset()
        st.success("Dataset generated successfully!")

    if st.button("2. Train Prediction Models"):

        with st.spinner("Training machine learning models..."):
            train_models()

        st.success("Models trained successfully!")

    if st.button("3. Run Bug Detection"):

        run_checks()
        st.success("Bug detection completed!")


# ==================================================
# DASHBOARD TABS
# ==================================================

prediction, bugs, business = st.tabs([
    "Defect Prediction",
    "Bug Detection",
    "Business Insights"
])


# ==================================================
# TAB 1: DEFECT PREDICTION
# ==================================================

with prediction:

    st.header("Machine Learning Model Evaluation")

    comparison_path = REPORTS / "model_comparison.csv"
    module_path = DATA_RAW / "module_metrics.csv"
    model_path = MODELS / "best_model.joblib"

    # --------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------

    if comparison_path.exists():

        results = pd.read_csv(comparison_path)

        best = results.iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric("Best Model", best["model"])
        col2.metric("CV F1 Score", f"{best['cv_f1']:.3f}")
        col3.metric("CV ROC-AUC", f"{best['cv_roc_auc']:.3f}")

        st.subheader("Model Comparison")

        st.dataframe(
            results,
            use_container_width=True
        )

        # Test performance comparison

        st.subheader("Model Performance Comparison")

        performance_columns = [
            "test_accuracy",
            "test_precision",
            "test_recall",
            "test_f1"
        ]

        st.bar_chart(
            results.set_index("model")[performance_columns]
        )

        # Cross-validation comparison

        st.subheader("Cross-Validation Performance")

        cv_columns = [
            "cv_f1",
            "cv_recall",
            "cv_roc_auc"
        ]

        st.bar_chart(
            results.set_index("model")[cv_columns]
        )

    else:

        st.info("Train the prediction models using the sidebar.")

    # --------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------

    st.divider()

    st.header("Model Evaluation Visualisations")

    cm_path = REPORTS / "confusion_matrix.csv"

    if cm_path.exists():

        st.subheader("Confusion Matrix Heatmap")

        cm = pd.read_csv(
            cm_path,
            index_col=0
        )

        fig, ax = plt.subplots(figsize=(7, 4))

        image = ax.imshow(
            cm.values,
            cmap="Blues"
        )

        ax.set_xticks(range(len(cm.columns)))
        ax.set_yticks(range(len(cm.index)))

        ax.set_xticklabels(cm.columns, rotation=15, ha="right")
        ax.set_yticklabels(cm.index)

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        ax.set_title("Confusion Matrix")

        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):

                ax.text(
                    j,
                    i,
                    str(cm.iloc[i, j]),
                    ha="center",
                    va="center",
                    fontsize=13
                )

        fig.colorbar(image, ax=ax)

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.caption(
            "The confusion matrix compares actual classifications "
            "with predictions made by the selected best model."
        )

    else:

        st.info("Train the models to generate the confusion matrix.")

    # --------------------------------------------------
    # ROC CURVE COMPARISON
    # --------------------------------------------------

    roc_path = REPORTS / "roc_curve_data.csv"

    if roc_path.exists():

        st.subheader("ROC Curve Comparison")

        roc_data = pd.read_csv(roc_path)

        fig, ax = plt.subplots(figsize=(9, 5))

        for model_name, group in roc_data.groupby("model"):

            group = group.sort_values(
                "false_positive_rate"
            )

            ax.plot(
                group["false_positive_rate"],
                group["true_positive_rate"],
                label=model_name,
                linewidth=2
            )

        # Random classifier reference line

        ax.plot(
            [0, 1],
            [0, 1],
            linestyle="--",
            color="gray",
            label="Random Classifier"
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)

        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")

        ax.set_title("ROC Curve Comparison")

        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.caption(
            "ROC curves compare the classification performance "
            "of the four machine learning models."
        )

    else:

        st.info("Train the models to generate ROC curves.")

    # --------------------------------------------------
    # EXPLORATORY DATA ANALYSIS
    # --------------------------------------------------

    st.divider()

    st.header("Exploratory Data Analysis")

    dataset_path = DATA_RAW / "software_metrics.csv"

    if dataset_path.exists():

        eda_df = pd.read_csv(dataset_path)

        st.subheader("Dataset Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Records",
            len(eda_df)
        )

        col2.metric(
            "Total Features",
            len(FEATURES)
        )

        col3.metric(
            "Defective Records",
            int(eda_df["defective"].sum())
        )

        # --------------------------------------------------
        # DEFECT CLASS DISTRIBUTION
        # --------------------------------------------------

        st.subheader("Defect Class Distribution")

        defect_counts = (
            eda_df["defective"]
            .value_counts()
            .reindex([0, 1], fill_value=0)
        )

        defect_counts.index = [
            "Non-Defective",
            "Defective"
        ]

        fig, ax = plt.subplots(figsize=(7, 4))

        ax.bar(
            defect_counts.index,
            defect_counts.values
        )

        ax.set_title("Defective vs Non-Defective Records")
        ax.set_xlabel("Class")
        ax.set_ylabel("Number of Records")

        for i, value in enumerate(defect_counts.values):

            ax.text(
                i,
                value,
                str(value),
                ha="center",
                va="bottom"
            )

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        # --------------------------------------------------
        # CORRELATION HEATMAP
        # --------------------------------------------------

        st.subheader("Feature Correlation Heatmap")

        correlation = eda_df[
            FEATURES + ["defective"]
        ].corr()

        fig, ax = plt.subplots(
            figsize=(10, 7)
        )

        image = ax.imshow(
            correlation,
            cmap="RdYlBu_r",
            vmin=-1,
            vmax=1
        )

        ax.set_xticks(range(len(correlation.columns)))
        ax.set_yticks(range(len(correlation.index)))

        ax.set_xticklabels(
            correlation.columns,
            rotation=45,
            ha="right"
        )

        ax.set_yticklabels(correlation.index)

        ax.set_title("Correlation Between Software Metrics")

        for i in range(len(correlation.index)):
            for j in range(len(correlation.columns)):

                ax.text(
                    j,
                    i,
                    f"{correlation.iloc[i, j]:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8
                )

        fig.colorbar(
            image,
            ax=ax,
            label="Correlation"
        )

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        # --------------------------------------------------
        # FEATURE DISTRIBUTION
        # --------------------------------------------------

        st.subheader("Software Metrics Distribution")

        selected_feature = st.selectbox(
            "Select a software metric",
            FEATURES
        )

        feature_values = pd.to_numeric(
            eda_df[selected_feature],
            errors="coerce"
        ).dropna()

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.hist(
            feature_values,
            bins=10,
            edgecolor="black"
        )

        ax.set_title(
            f"Distribution of {selected_feature}"
        )

        ax.set_xlabel(selected_feature)
        ax.set_ylabel("Frequency")

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        # --------------------------------------------------
        # BOX PLOT
        # --------------------------------------------------

        st.subheader("Software Metrics Box Plot")

        fig, ax = plt.subplots(figsize=(9, 5))

        box_data = [
            pd.to_numeric(
                eda_df[feature],
                errors="coerce"
            ).dropna()
            for feature in FEATURES
        ]

        ax.boxplot(
    box_data,
    tick_labels=FEATURES
)

        ax.set_title("Distribution and Outlier Analysis")

        ax.set_ylabel("Metric Values")

        ax.tick_params(
            axis="x",
            rotation=35
        )

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        # --------------------------------------------------
        # SCATTER PLOT
        # --------------------------------------------------

        st.subheader("Code Churn vs Lines of Code")

        scatter_df = eda_df[
            ["loc", "code_churn", "defective"]
        ].apply(
            pd.to_numeric,
            errors="coerce"
        ).dropna()

        fig, ax = plt.subplots(figsize=(9, 5))

        for label, name in [
            (0, "Non-Defective"),
            (1, "Defective")
        ]:

            subset = scatter_df[
                scatter_df["defective"] == label
            ]

            ax.scatter(
                subset["loc"],
                subset["code_churn"],
                label=name,
                alpha=0.7
            )

        ax.set_xlabel("Lines of Code (LOC)")
        ax.set_ylabel("Code Churn")

        ax.set_title("Code Churn vs Lines of Code")

        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.info("Generate the dataset to view EDA visualisations.")

    # --------------------------------------------------
    # E-COMMERCE MODULE RISK PREDICTION
    # --------------------------------------------------

    st.divider()

    st.header("E-Commerce Module Risk Prediction")

    if module_path.exists() and model_path.exists():

        module_df = pd.read_csv(module_path)

        model = joblib.load(model_path)

        module_features = module_df[FEATURES]

        probabilities = model.predict_proba(
            module_features
        )[:, 1]

        risk = module_df[["module"]].copy()

        risk["risk_score"] = probabilities

        risk["risk_percentage"] = (
            risk["risk_score"] * 100
        ).round(2)

        risk["risk_level"] = pd.cut(
            risk["risk_score"],
            bins=[-0.01, 0.30, 0.60, 1.01],
            labels=["Low", "Medium", "High"]
        ).astype(str)

        risk["testing_priority"] = risk["risk_level"].map({
            "Low": "Routine",
            "Medium": "Moderate",
            "High": "Immediate"
        })

        REPORTS.mkdir(
            parents=True,
            exist_ok=True
        )

        risk.to_csv(
            REPORTS / "module_risk.csv",
            index=False
        )

        st.subheader("Module Risk Overview")

        st.caption(
            "Risk estimates are generated from the dedicated "
            "simulated module-level software metrics dataset."
        )

        st.dataframe(
            risk.sort_values(
                "risk_score",
                ascending=False
            ),
            use_container_width=True
        )

        # MODULE RISK BAR CHART

        st.subheader("Defect Risk by Module")

        fig, ax = plt.subplots(figsize=(9, 5))

        ax.bar(
            risk["module"],
            risk["risk_percentage"]
        )

        ax.set_title("Predicted Defect Risk by E-Commerce Module")
        ax.set_xlabel("Module")
        ax.set_ylabel("Predicted Risk (%)")

        ax.tick_params(
            axis="x",
            rotation=35
        )

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        # RISK LEVEL DISTRIBUTION

        st.subheader("Module Risk Level Distribution")

        risk_counts = (
            risk["risk_level"]
            .value_counts()
            .reindex(
                ["Low", "Medium", "High"],
                fill_value=0
            )
        )

        st.bar_chart(risk_counts)

        # MODULE SELECTION

        st.subheader("Module Feature Details")

        selected_module = st.selectbox(
            "Select an e-commerce module",
            module_df["module"].tolist()
        )

        selected_data = module_df[
            module_df["module"] == selected_module
        ]

        st.dataframe(
            selected_data,
            use_container_width=True
        )

        selected_risk = risk[
            risk["module"] == selected_module
        ].iloc[0]

        st.metric(
            "Predicted Defect Risk",
            f"{selected_risk['risk_percentage']:.2f}%"
        )

        st.write(
            "Risk Classification:",
            selected_risk["risk_level"]
        )

    else:

        st.warning(
            "Generate the module dataset and train the ML model first."
        )

    # --------------------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------------------

    st.divider()

    importance_path = REPORTS / "feature_importance.csv"

    if importance_path.exists():

        importance = pd.read_csv(importance_path)

        st.header("Feature Importance Analysis")

        fig, ax = plt.subplots(figsize=(9, 5))

        importance = importance.sort_values(
            "Importance",
            ascending=True
        )

        ax.barh(
            importance["Feature"],
            importance["Importance"]
        )

        ax.set_title("Random Forest Feature Importance")
        ax.set_xlabel("Importance Score")
        ax.set_ylabel("Software Metrics")

        fig.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

        st.caption(
            "Feature importance identifies influential software metrics "
            "according to the Random Forest model."
        )

    else:

        st.info("Train the models to generate feature importance.")


# ==================================================
# TAB 2: BUG DETECTION
# ==================================================

with bugs:

    st.header("Automated Bug Detection")

    report_path = REPORTS / "bug_detection_report.json"

    if report_path.exists():

        report = json.loads(
            report_path.read_text()
        )

        for item in report:

            with st.expander(
                f"{item['tool']}: {item['status']}"
            ):

                st.code(
                    item.get("stdout")
                    or item.get("stderr")
                    or "No output"
                )

        st.warning(
            "The negative-payment test is intentionally failing "
            "to demonstrate a functional bug."
        )

    else:

        st.info(
            "Run bug detection using the sidebar."
        )


# ==================================================
# TAB 3: BUSINESS INSIGHTS
# ==================================================

with business:

    st.header("Business Decision Support")

    risk_path = REPORTS / "module_risk.csv"

    if risk_path.exists():

        risk = pd.read_csv(risk_path)

        risk = risk.sort_values(
            "risk_score",
            ascending=False
        )

        high_risk = risk[
            risk["risk_level"] == "High"
        ]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Modules",
            len(risk)
        )

        col2.metric(
            "High-Risk Modules",
            len(high_risk)
        )

        col3.metric(
            "Highest Risk",
            f"{risk.iloc[0]['risk_percentage']:.2f}%"
        )

        # TESTING PRIORITY

        st.subheader("Testing Priority Ranking")

        st.dataframe(
            risk[
                [
                    "module",
                    "risk_percentage",
                    "risk_level",
                    "testing_priority"
                ]
            ],
            use_container_width=True
        )

        # BUSINESS RISK CHART

        st.subheader("Business Risk Analysis")

        st.bar_chart(
            risk.set_index("module")["risk_percentage"],
            y_label="Predicted Risk (%)"
        )

        # RECOMMENDATIONS

        top = risk.iloc[0]

        st.info(
            f"Suggested review focus: {top['module']} "
            f"with an estimated defect risk of "
            f"{top['risk_percentage']:.2f}%."
        )

        st.subheader("Business Recommendations")

        st.markdown("""
        - Prioritize high-risk modules for additional testing.
        - Review modules with high code complexity and code churn.
        - Improve test coverage for modules with previous defects.
        - Conduct manual code reviews for critical payment and checkout functions.
        - Validate predicted risks using actual test results.
        """)

    else:

        st.info(
            "Generate module predictions to view business insights."
        )

    st.divider()

    st.caption(
        "Predicted risk should be considered alongside issue severity, "
        "failed tests and customer impact. This dashboard supports "
        "business decisions and does not make release decisions automatically."
    )


