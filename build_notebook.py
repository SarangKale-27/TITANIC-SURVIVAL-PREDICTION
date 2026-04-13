import json
import textwrap
from pathlib import Path


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in textwrap.dedent(text).strip().splitlines()],
    }


def code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            line + "\n" for line in textwrap.dedent(code).strip("\n").splitlines()
        ],
    }


cells = [
    md_cell(
        """
        # Titanic Survival Prediction

        This notebook is prepared as an internship-ready project for exploring the Titanic dataset and building a machine learning model to predict passenger survival.
        """
    ),
    md_cell(
        """
        ## Project Goals

        - Understand the Titanic dataset structure
        - Clean missing and categorical values correctly
        - Explore the factors linked with survival
        - Train and evaluate a classification model
        - Generate clear visuals and business-style conclusions
        """
    ),
    code_cell(
        """
        import warnings
        warnings.filterwarnings("ignore")

        import matplotlib.pyplot as plt
        import pandas as pd
        import seaborn as sns

        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        sns.set_theme(style="whitegrid")
        plt.rcParams["figure.figsize"] = (10, 6)
        """
    ),
    md_cell("## 1. Load the Dataset"),
    code_cell(
        """
        df = pd.read_csv("Titanic-Dataset.csv")
        df.head()
        """
    ),
    md_cell("## 2. Dataset Overview"),
    code_cell(
        """
        print(f"Rows: {df.shape[0]}")
        print(f"Columns: {df.shape[1]}")
        print("\\nColumn Names:")
        print(df.columns.tolist())

        df.info()
        """
    ),
    code_cell(
        """
        df.describe(include="all").T
        """
    ),
    md_cell("## 3. Missing Value Analysis"),
    code_cell(
        """
        missing = df.isnull().sum().sort_values(ascending=False)
        missing_percent = (missing / len(df) * 100).round(2)
        missing_summary = pd.DataFrame({
            "Missing Values": missing,
            "Percentage": missing_percent
        })
        missing_summary
        """
    ),
    md_cell(
        """
        `Cabin` has too many missing values, so it will be removed for this project. `Age` and `Embarked` will be handled during preprocessing with imputers inside the machine learning pipeline.
        """
    ),
    md_cell("## 4. Data Cleaning"),
    code_cell(
        """
        cleaned_df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"]).copy()
        cleaned_df.head()
        """
    ),
    code_cell(
        """
        print("Duplicate rows:", cleaned_df.duplicated().sum())
        print("\\nUnique values:")
        for column in ["Survived", "Pclass", "Sex", "Embarked"]:
            print(f"{column}: {sorted(cleaned_df[column].dropna().unique().tolist())}")
        """
    ),
    md_cell("## 5. Exploratory Data Analysis"),
    code_cell(
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        sns.countplot(data=cleaned_df, x="Survived", palette="Set2", ax=axes[0, 0])
        axes[0, 0].set_title("Survival Count")

        sns.barplot(data=cleaned_df, x="Sex", y="Survived", palette="Set1", ax=axes[0, 1])
        axes[0, 1].set_title("Survival Rate by Gender")

        sns.barplot(data=cleaned_df, x="Pclass", y="Survived", palette="Blues", ax=axes[1, 0])
        axes[1, 0].set_title("Survival Rate by Passenger Class")

        sns.histplot(data=cleaned_df, x="Age", hue="Survived", bins=30, kde=True, ax=axes[1, 1])
        axes[1, 1].set_title("Age Distribution by Survival")

        plt.tight_layout()
        plt.show()
        """
    ),
    code_cell(
        """
        plt.figure(figsize=(10, 6))
        sns.heatmap(cleaned_df.corr(numeric_only=True), annot=True, cmap="YlGnBu", fmt=".2f")
        plt.title("Correlation Heatmap")
        plt.show()
        """
    ),
    md_cell("## 6. Feature Preparation"),
    code_cell(
        """
        X = cleaned_df.drop(columns=["Survived"])
        y = cleaned_df["Survived"]

        numeric_features = ["Age", "Fare", "SibSp", "Parch"]
        categorical_features = ["Pclass", "Sex", "Embarked"]

        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        categorical_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])

        preprocessor = ColumnTransformer(transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ])
        """
    ),
    md_cell("## 7. Train-Test Split"),
    code_cell(
        """
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        print("Training shape:", X_train.shape)
        print("Testing shape:", X_test.shape)
        """
    ),
    md_cell("## 8. Model Training"),
    code_cell(
        """
        model = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42))
        ])

        model.fit(X_train, y_train)
        """
    ),
    md_cell("## 9. Model Evaluation"),
    code_cell(
        """
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"Accuracy: {accuracy:.4f}")
        print("\\nClassification Report:")
        print(classification_report(y_test, y_pred))
        """
    ),
    code_cell(
        """
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                    xticklabels=["Did Not Survive", "Survived"],
                    yticklabels=["Did Not Survive", "Survived"])
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")
        plt.show()
        """
    ),
    md_cell("## 10. Sample Prediction"),
    code_cell(
        """
        sample_passenger = pd.DataFrame([{
            "Pclass": 2,
            "Sex": "female",
            "Age": 29,
            "SibSp": 0,
            "Parch": 0,
            "Fare": 13.0,
            "Embarked": "S"
        }])

        prediction = model.predict(sample_passenger)[0]
        probability = model.predict_proba(sample_passenger)[0][1]

        print("Predicted Survival:", "Survived" if prediction == 1 else "Did Not Survive")
        print(f"Survival Probability: {probability:.2%}")
        """
    ),
    md_cell(
        """
        ## 11. Final Conclusion

        Key observations from this project:

        - Female passengers had a much higher survival rate than male passengers
        - First-class passengers survived more often than lower-class passengers
        - Passenger age had some influence, but class and gender were stronger indicators
        - A clean preprocessing pipeline improves reliability and keeps training reproducible

        This version is suitable for internship presentation because it includes data cleaning, EDA, model building, evaluation, and a practical prediction example in one notebook.
        """
    ),
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

Path("Titanic.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print("Rebuilt Titanic.ipynb")
