"""Tests unitaires du pipeline ML (exécutés avec pytest)."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model_pipeline import (  # noqa: E402
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "Churn_Modelling.csv")


def test_prepare_data():
    """Vérifie le découpage 80/20 et l'absence de colonnes inutiles."""
    X_train, X_test, y_train, y_test = prepare_data(DATA_PATH)
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)
    assert len(X_test) / (len(X_train) + len(X_test)) == 0.2
    for col in ["RowNumber", "CustomerId", "Surname", "Exited"]:
        assert col not in X_train.columns


def test_train_save_load_predict(tmp_path):
    """Entraîne, sauvegarde, recharge le modèle et vérifie une prédiction."""
    X_train, X_test, y_train, _ = prepare_data(DATA_PATH)
    model = train_model(X_train, y_train, n_estimators=10)
    path = tmp_path / "model.joblib"
    save_model(model, path)
    loaded = load_model(path)
    result = predict(loaded, X_test.iloc[0].to_dict())
    assert result in (0, 1)
