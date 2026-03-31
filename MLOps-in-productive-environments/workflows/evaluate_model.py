import argparse
import sys

import mlflow
from loguru import logger
from mlflow.tracking import MlflowClient

from credit_default.config import load_config
from credit_default.utils import setup_logging

setup_logging()

try:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", required=True, type=str)
    parser.add_argument("--job_run_id", required=True, type=str)
    parser.add_argument("--git_sha", required=True, type=str)
    args = parser.parse_args()

    config = load_config(f"{args.root_path}/project_config.yml")

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")
    client = MlflowClient()

    model_name = f"{config.catalog_name}.{config.schema_name}.credit_model_feature"

    # Get run_id from train_model via taskValues
    run_id = dbutils.jobs.taskValues.get(taskKey="train_model", key="run_id")  # noqa: F821

    # AUC of the challenger
    challenger_auc = client.get_metric_history(run_id, "AUC")[-1].value
    logger.info(f"Challenger AUC: {challenger_auc:.4f}")

    # AUC of the current champion (Unity Catalog alias — no stages)
    try:
        champion = client.get_model_version_by_alias(model_name, "champion")
        champion_auc = client.get_metric_history(champion.run_id, "AUC")[-1].value
        logger.info(f"Champion v{champion.version} AUC: {champion_auc:.4f}")
        should_deploy = challenger_auc >= champion_auc
    except Exception:
        logger.info("No champion found — challenger becomes first champion")
        should_deploy = True

    if should_deploy:
        registered = mlflow.register_model(
            model_uri=f"runs:/{run_id}/lightgbm-pipeline-model",
            name=model_name,
        )
        logger.info(f"Registered model version: {registered.version}")
        dbutils.jobs.taskValues.set(key="model_update", value="1")  # noqa: F821
        dbutils.jobs.taskValues.set(key="model_version", value=registered.version)  # noqa: F821
    else:
        dbutils.jobs.taskValues.set(key="model_update", value="0")  # noqa: F821

    logger.info(f"model_update = {'1' if should_deploy else '0'}")

except Exception as e:
    logger.error(f"Evaluation failed: {e}")
    sys.exit(1)
