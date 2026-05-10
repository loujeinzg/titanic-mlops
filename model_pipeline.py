import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from elasticsearch import Elasticsearch



def preprocess_data(df):
    df = df.copy()

    if "Age" in df.columns:
        df["Age"] = df["Age"].fillna(df["Age"].median())

    if "Fare" in df.columns:
        df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    if "Embarked" in df.columns:
        df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    columns_to_drop = ["PassengerId", "Name", "Ticket", "Cabin"]
    existing_columns = [col for col in columns_to_drop if col in df.columns]
    df = df.drop(columns=existing_columns)

    categorical_cols = []
    if "Sex" in df.columns:
        categorical_cols.append("Sex")
    if "Embarked" in df.columns:
        categorical_cols.append("Embarked")

    if categorical_cols:
        df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    return df


def prepare_data(file_path):
    df = pd.read_csv(file_path)
    df = preprocess_data(df)

    X = df.drop("Survived", axis=1)
    y = df["Survived"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return X_train, X_test, y_train, y_test, X.columns.tolist()


def train_model(X_train, y_train):
    model = DecisionTreeClassifier(random_state=42, max_depth=5)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    

    print("Accuracy :", acc)
    print(report)

    print("Importance des variables :", model.feature_importances_)

    plt.bar(range(len(model.feature_importances_)), model.feature_importances_)
    plt.title("Importance des variables")
    plt.xlabel("Variables")
    plt.ylabel("Importance")
    plt.show()

    return acc


def save_model(model, feature_names):
    bundle = {
        "model": model,
        "features": feature_names
    }
    joblib.dump(bundle, "model.pkl")
    print("Modèle sauvegardé")


def load_model():
    bundle = joblib.load("model.pkl")
    print("Modèle chargé")
    return bundle

# connexion
es = Elasticsearch("http://localhost:9200")