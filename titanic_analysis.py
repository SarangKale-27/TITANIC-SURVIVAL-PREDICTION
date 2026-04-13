import warnings

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


warnings.filterwarnings("ignore")


def load_data(path: str = "Titanic-Dataset.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def build_model() -> Pipeline:
    numeric_features = ["Age", "Fare", "SibSp", "Parch"]
    categorical_features = ["Pclass", "Sex", "Embarked"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    cleaned_df = df.drop(columns=["PassengerId", "Name", "Ticket", "Cabin"]).copy()
    X = cleaned_df.drop(columns=["Survived"])
    y = cleaned_df["Survived"]
    return X, y


def main() -> None:
    df = load_data()
    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = build_model()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("Titanic Survival Prediction Results")
    print("-" * 40)
    print(f"Dataset shape: {df.shape}")
    print("Missing values:")
    print(df.isnull().sum().to_string())
    print("-" * 40)
    print(f"Accuracy: {accuracy:.4f}")
    print("Classification report:")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred))

    sample_passenger = pd.DataFrame(
        [
            {
                "Pclass": 2,
                "Sex": "female",
                "Age": 29,
                "SibSp": 0,
                "Parch": 0,
                "Fare": 13.0,
                "Embarked": "S",
            }
        ]
    )

    prediction = model.predict(sample_passenger)[0]
    probability = model.predict_proba(sample_passenger)[0][1]
    print("-" * 40)
    print(
        "Sample passenger prediction:",
        "Survived" if prediction == 1 else "Did Not Survive",
    )
    print(f"Predicted survival probability: {probability:.2%}")


if __name__ == "__main__":
    main()
