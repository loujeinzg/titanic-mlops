import argparse
import mlflow
import mlflow.sklearn

from model_pipeline import (
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")

    args = parser.parse_args()

    file_path = "titanic.csv"

    # 🔥 IMPORTANT : définir l'experiment (corrige ton erreur)
    mlflow.set_experiment("Default")

    # ---------------- PREPARE ----------------
    if args.prepare:
        print("Préparation des données...")
        X_train, X_test, y_train, y_test, feature_names = prepare_data(file_path)
        print("Colonnes utilisées :", feature_names)

    # ---------------- TRAIN ----------------
    if args.train:
        print("Entraînement du modèle...")

        X_train, X_test, y_train, y_test, feature_names = prepare_data(file_path)

        with mlflow.start_run(run_name="decision_tree_train"):

            # 📌 Paramètres
            mlflow.log_param("model_type", "DecisionTreeClassifier")
            mlflow.log_param("random_state", 42)
            mlflow.log_param("max_depth", 5)
            mlflow.log_param("dataset", "titanic.csv")

            # 📌 Entraînement
            model = train_model(X_train, y_train)

            # 📌 Sauvegarde MLflow
            mlflow.sklearn.log_model(model, "model")

            # 📌 Sauvegarde locale
            save_model(model, feature_names)

            print("Modèle sauvegardé et loggé dans MLflow")

    # ---------------- EVALUATE ----------------
    if args.evaluate:
        print("Évaluation du modèle...")

        X_train, X_test, y_train, y_test, feature_names = prepare_data(file_path)

        bundle = load_model()
        model = bundle["model"]

        with mlflow.start_run(run_name="decision_tree_evaluate"):

            # 📌 Paramètres
            mlflow.log_param("model_type", "DecisionTreeClassifier")
            mlflow.log_param("dataset", "titanic.csv")

            # 📌 Évaluation
            accuracy = evaluate_model(model, X_test, y_test)

            # 📌 Metric MLflow
            mlflow.log_metric("accuracy", accuracy)

            print("Accuracy loggée dans MLflow :", accuracy)


if __name__ == "__main__":
    main()