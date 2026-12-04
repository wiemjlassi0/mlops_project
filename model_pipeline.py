"""
model_pipeline.py
Fonctions du pipeline ML (Customer Churn) : préparation, entraînement,
évaluation, sauvegarde et chargement du modèle.
"""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TARGET = "Exited"
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]


def prepare_data(data_path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """Charge le CSV, nettoie, encode et découpe en train/test."""
    df = pd.read_csv(data_path)

    # Nettoyage : suppression des doublons et des valeurs manquantes
    df = df.drop_duplicates().dropna()

    # Encodage de la variable catégorielle Gender (Female=0, Male=1)
    encoder = LabelEncoder()
    df["Gender"] = encoder.fit_transform(df["Gender"])

    # Suppression des colonnes inutiles pour la prédiction
    df = df.drop(columns=COLUMNS_TO_DROP)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    print(f"Données préparées : {X_train.shape[0]} train / {X_test.shape[0]} test")
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """Entraîne un RandomForestClassifier."""
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    print("Modèle entraîné.")
    return model


def evaluate_model(model, X_test, y_test):
    """Affiche l'accuracy, le rapport de classification et la matrice de confusion."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy : {accuracy * 100:.2f} %")
    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred))
    print("Matrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    return accuracy


def save_model(model, filename="model.joblib"):
    """Sauvegarde le modèle avec joblib."""
    joblib.dump(model, filename)
    print(f"Modèle sauvegardé dans {filename}")


def load_model(filename="model.joblib"):
    """Charge un modèle sauvegardé."""
    model = joblib.load(filename)
    print(f"Modèle chargé depuis {filename}")
    return model


def predict(model, features):
    """Prédit le churn d'un client.

    features : dict avec les colonnes CreditScore, Gender (0=Female, 1=Male),
    Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember,
    EstimatedSalary.
    Retourne 1 si le client va partir, 0 sinon.
    """
    data = pd.DataFrame([features])
    prediction = int(model.predict(data)[0])
    label = "va partir (churn)" if prediction == 1 else "va rester"
    print(f"Prédiction : le client {label}")
    return prediction
