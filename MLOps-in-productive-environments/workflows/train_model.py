import argparse
import sys

import mlflow
from databricks import feature_engineering
from databricks.feature_engineering import FeatureLookup
from databricks.sdk import WorkspaceClient
from lightgbm import LGBMClassifier
from loguru import logger
from mlflow.models import infer_signature
from pyspark.sql import SparkSession
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from credit_default.config import load_config
from credit_default.utils import setup_logging

setup_logging()

try:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", required=True, type=str)
    parser.add_argument("--git_sha", required=True, type=str)
    parser.add_argument("--job_run_id", required=True, type=str)
    args = parser.parse_args()

    config = load_config(f"{args.root_path}/project_config.yml")
    spark = SparkSession.builder.getOrCreate()
    fe = feature_engineering.FeatureEngineeringClient()
    workspace = WorkspaceClient()

    catalog = config.catalog_name
    schema = config.schema_name
    target = config.target[0].new_name
    parameters = config.parameters
    columns = config.features.clean
    columns_wo_id = [c for c in columns if c != "Id"]

    # Gold tables are created and maintained by the SDP pipeline
    feature_table_name = f"{catalog}.{schema}.gold_features"
    columns_to_drop = columns_wo_id + ["Update_timestamp_utc"]
    train_set = spark.table(f"{catalog}.{schema}.gold_train_set").drop(*columns_to_drop)
    test_set = spark.table(f"{catalog}.{schema}.gold_test_set").toPandas()

    mlflow.set_tracking_uri("databricks")
    mlflow.set_registry_uri("databricks-uc")

    training_set = fe.create_training_set(
        df=train_set,
        label=target,
        feature_lookups=[
            FeatureLookup(
                table_name=feature_table_name,
                feature_names=columns_wo_id,
                lookup_key="Id",
            )
        ],
        exclude_columns=["Update_timestamp_utc"],
    )
    training_df = training_set.load_df().toPandas()

    X_train = training_df[columns_wo_id]
    y_train = training_df[target]
    X_test = test_set[columns_wo_id]
    y_test = test_set[target]

    preprocessor = ColumnTransformer(
        transformers=[("robust_scaler", RobustScaler(), config.features.robust)],
        remainder="passthrough",
    )
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", LGBMClassifier(**parameters))])

    mlflow.set_experiment(experiment_name="/Shared/credit-feature")

    with mlflow.start_run(tags={"branch": "bundles", "git_sha": args.git_sha, "job_run_id": args.job_run_id}) as run:
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        auc_test = roc_auc_score(y_test, y_pred)
        logger.info(f"Test AUC: {auc_test:.4f}")

        mlflow.log_param("model_type", "LightGBM with preprocessing")
        mlflow.log_params(parameters)
        mlflow.log_metric("AUC", auc_test)

        input_example = X_train.iloc[:5]
        signature = infer_signature(model_input=input_example, model_output=pipeline.predict(input_example))

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="lightgbm-pipeline-model",
            signature=signature,
            input_example=input_example,
        )
        dbutils.jobs.taskValues.set(key="run_id", value=run.info.run_id)  # noqa: F821
        logger.info(f"Model logged, run_id: {run.info.run_id}")

except Exception as e:
    logger.error(f"Training failed: {e}")
    sys.exit(1)
