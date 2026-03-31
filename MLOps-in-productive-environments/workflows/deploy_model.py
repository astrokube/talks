import argparse
import sys

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import ResourceDoesNotExist
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    ServedEntityInput,
)
from loguru import logger
from mlflow.tracking import MlflowClient

from credit_default.config import load_config
from credit_default.utils import setup_logging

setup_logging()

try:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", required=True, type=str)
    args = parser.parse_args()

    config = load_config(f"{args.root_path}/project_config.yml")
    workspace = WorkspaceClient()
    mlflow_client = MlflowClient()

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")

    model_name = f"{config.catalog_name}.{config.schema_name}.credit_model_feature"
    endpoint_name = "credit-default-model-serving"

    # Get version registered by evaluate_model via taskValues
    model_version = dbutils.jobs.taskValues.get(  # noqa: F821
        taskKey="evaluate_model", key="model_version"
    )
    logger.info(f"Deploying model version: {model_version}")

    endpoint_config = EndpointCoreConfigInput(
        served_entities=[
            ServedEntityInput(
                entity_name=model_name,
                entity_version=str(model_version),
                scale_to_zero_enabled=True,
                workload_size="Small",
            )
        ],
    )

    try:
        workspace.serving_endpoints.get(name=endpoint_name)
        workspace.serving_endpoints.update_config(name=endpoint_name, served_entities=endpoint_config.served_entities).result()
        logger.info(f"Updated endpoint: {endpoint_name}")
    except ResourceDoesNotExist:
        workspace.serving_endpoints.create(name=endpoint_name, config=endpoint_config).result()
        logger.info(f"Created endpoint: {endpoint_name}")

    # Promote deployed version to champion alias — source of truth for next evaluation
    mlflow_client.set_registered_model_alias(model_name, "champion", str(model_version))
    logger.info(f"Model v{model_version} set as champion")

    # Enable inference table via REST API (AI Gateway)
    try:
        workspace.api_client.do(
            "PUT",
            f"/api/2.0/serving-endpoints/{endpoint_name}/ai-gateway",
            body={
                "inference_table_config": {
                    "catalog_name": config.catalog_name,
                    "schema_name": config.schema_name,
                    "table_name_prefix": "credit_model_serving",
                    "enabled": True,
                }
            },
        )
        logger.info("Inference table enabled via AI Gateway")
    except Exception as e:
        logger.warning(f"Inference table setup skipped: {e}")

except Exception as e:
    logger.error(f"Deployment failed: {e}")
    sys.exit(1)
