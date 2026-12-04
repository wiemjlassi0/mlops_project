"""
pipeline_prefect.py
Orchestration du pipeline ML avec Prefect : tasks + flows.

Lancement :
    python pipeline_prefect.py --flow all
    python pipeline_prefect.py --flow train      (ou --flow entrainement)
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow install
    python pipeline_prefect.py --flow predict
"""

import argparse

# Commandes fixes, sans entrée utilisateur : risque bandit accepté
import subprocess  # nosec B404
import sys

from prefect import flow, get_run_logger, task

from main import EXAMPLE_CUSTOMER
from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "model.joblib"
# Les étapes de qualité/sécurité ne scannent QUE ces fichiers (pas le venv)
PROJECT_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]
PYTHON = sys.executable  # python du venv actif


def run_command(command, blocking=True):
    """Exécute une commande shell, affiche sa sortie dans les logs Prefect."""
    logger = get_run_logger()
    logger.info("Commande : %s", " ".join(command))
    result = subprocess.run(  # nosec B603
        command, capture_output=True, text=True, check=False
    )
    output = (result.stdout + result.stderr).strip()
    if output:
        logger.info(output)
    if result.returncode != 0:
        if blocking:
            raise RuntimeError(f"Échec de : {' '.join(command)}")
        logger.warning("Problèmes détectés (voir ci-dessus), le pipeline continue.")
    return result.returncode


# ---------------------------------------------------------------- Tasks code
@task(name="Récupération du projet (git pull)")
def pull_project():
    """Récupère la dernière version du projet depuis le repo Git distant."""
    run_command(["git", "pull"], blocking=False)


@task(name="Installer les dépendances")
def install_dependencies():
    """Installe les librairies listées dans requirements.txt."""
    run_command([PYTHON, "-m", "pip", "install", "-q", "-r", "requirements.txt"])


@task(name="Formatage du code")
def format_code():
    """Formate automatiquement le code avec black."""
    run_command([PYTHON, "-m", "black", *PROJECT_FILES, "tests/"])


@task(name="Qualité du code")
def check_quality():
    """Analyse le style et les erreurs avec flake8."""
    run_command(
        [PYTHON, "-m", "flake8", "--max-line-length=100", *PROJECT_FILES],
        blocking=False,
    )


@task(name="Sécurité du code")
def check_security():
    """Recherche les failles de sécurité avec bandit."""
    run_command([PYTHON, "-m", "bandit", *PROJECT_FILES], blocking=False)


@task(name="Tests unitaires")
def run_tests():
    """Exécute les tests unitaires du dossier tests/ avec pytest."""
    run_command([PYTHON, "-m", "pytest", "tests/", "-v"])


# ---------------------------------------------------------------- Tasks ML
@task(name="Préparation des données")
def prepare_task(data_path=DATA_PATH):
    """Charge et prétraite les données."""
    return prepare_data(data_path)


@task(name="Entraînement du modèle")
def train_task(X_train, y_train):
    """Entraîne le modèle."""
    return train_model(X_train, y_train)


@task(name="Sauvegarde du modèle")
def save_task(model, path=MODEL_PATH):
    """Sauvegarde le modèle."""
    save_model(model, path)


@task(name="Chargement du modèle")
def load_task(path=MODEL_PATH):
    """Charge le modèle sauvegardé."""
    return load_model(path)


@task(name="Évaluation du modèle")
def evaluate_task(model, X_test, y_test):
    """Évalue le modèle et retourne l'accuracy."""
    return evaluate_model(model, X_test, y_test)


@task(name="Prédiction")
def predict_task(model, features):
    """Prédit le churn d'un client."""
    return predict(model, features)


# ---------------------------------------------------------------- Flows
@flow(name="install")
def install_flow():
    """Installe les dépendances."""
    install_dependencies()


@flow(name="code")
def code_flow():
    """Formatage, qualité, sécurité et tests unitaires."""
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow():
    """Préparation des données, entraînement et sauvegarde du modèle."""
    X_train, _, y_train, _ = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)


@flow(name="evaluate")
def evaluate_flow():
    """Chargement du modèle et évaluation."""
    _, X_test, _, y_test = prepare_task()
    model = load_task()
    evaluate_task(model, X_test, y_test)


@flow(name="predict")
def predict_flow():
    """Chargement du modèle et prédiction sur un client exemple."""
    model = load_task()
    predict_task(model, EXAMPLE_CUSTOMER)


@flow(name="all")
def all_flow():
    """Pipeline complet : dépendances, code, puis préparation, entraînement,
    sauvegarde, évaluation et prédiction."""
    pull_project()
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()
    X_train, X_test, y_train, y_test = prepare_task()
    model = train_task(X_train, y_train)
    save_task(model)
    evaluate_task(model, X_test, y_test)
    predict_task(model, EXAMPLE_CUSTOMER)


FLOWS = {
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "code": code_flow,
    "install": install_flow,
    "predict": predict_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline ML avec Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
