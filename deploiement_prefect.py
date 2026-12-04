"""
deploiement_prefect.py
Déploie les flows sur le serveur Prefect local et planifie le flow "all"
une fois par jour à 02h00.

Avant de lancer (terminal 2) :
    prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
    python deploiement_prefect.py
"""

from prefect import serve

from pipeline_prefect import (
    all_flow,
    code_flow,
    evaluate_flow,
    install_flow,
    predict_flow,
    train_flow,
)

if __name__ == "__main__":
    serve(
        all_flow.to_deployment(
            name="ml-pipeline-all",
            cron="0 2 * * *",  # tous les jours à 02h00
            tags=["mlops", "full-pipeline"],
        ),
        train_flow.to_deployment(name="ml-pipeline-train", tags=["mlops", "training"]),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate", tags=["mlops", "evaluation"]
        ),
        predict_flow.to_deployment(
            name="ml-pipeline-predict", tags=["mlops", "prediction"]
        ),
        code_flow.to_deployment(name="ml-pipeline-code", tags=["mlops", "quality"]),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["mlops", "setup"]),
    )
