"""
main.py
Point d'entrée : exécute les étapes du pipeline depuis le terminal.

Exemples :
    python main.py --prepare
    python main.py --train
    python main.py --evaluate
    python main.py --predict
    python main.py --all
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

# Exemple de client pour tester la prédiction
EXAMPLE_CUSTOMER = {
    "CreditScore": 619,
    "Gender": 0,
    "Age": 42,
    "Tenure": 2,
    "Balance": 0.0,
    "NumOfProducts": 1,
    "HasCrCard": 1,
    "IsActiveMember": 1,
    "EstimatedSalary": 101348.88,
}


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Customer Churn")
    parser.add_argument(
        "--data", default="Churn_Modelling.csv", help="Chemin du dataset"
    )
    parser.add_argument("--model", default="model.joblib", help="Fichier du modèle")
    parser.add_argument("--prepare", action="store_true", help="Préparer les données")
    parser.add_argument("--train", action="store_true", help="Entraîner et sauvegarder")
    parser.add_argument("--evaluate", action="store_true", help="Évaluer le modèle")
    parser.add_argument("--predict", action="store_true", help="Prédire un exemple")
    parser.add_argument("--all", action="store_true", help="Exécuter tout le pipeline")
    args = parser.parse_args()

    if not any([args.prepare, args.train, args.evaluate, args.predict, args.all]):
        parser.print_help()
        return

    if args.predict:
        model = load_model(args.model)
        predict(model, EXAMPLE_CUSTOMER)
        return

    X_train, X_test, y_train, y_test = prepare_data(args.data)

    if args.train or args.all:
        model = train_model(X_train, y_train)
        save_model(model, args.model)

    if args.evaluate or args.all:
        model = load_model(args.model)
        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
