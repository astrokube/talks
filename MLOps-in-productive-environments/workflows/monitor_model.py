import argparse
import sys

from databricks.sdk import WorkspaceClient
from databricks.sdk.service.catalog import (
    MonitorInferenceLog,
    MonitorInferenceLogProblemType,
)
from loguru import logger
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from credit_default.config import load_config
from credit_default.utils import setup_logging

setup_logging()

try:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_path", required=True, type=str)
    args = parser.parse_args()

    config = load_config(f"{args.root_path}/project_config.yml")
    spark = SparkSession.builder.getOrCreate()
    workspace = WorkspaceClient()

    catalog = config.catalog_name
    schema = config.schema_name
    inference_table = f"{catalog}.{schema}.credit_model_serving_payload"
    monitoring_table = f"{catalog}.{schema}.credit_model_monitoring"

    # Check if inference table exists and has data
    try:
        count = spark.table(inference_table).count()
        logger.info(f"Inference table found with {count} rows")
    except Exception:
        logger.warning(f"Inference table {inference_table} not found — skipping monitoring")
        sys.exit(0)

    # Schemas for parsing raw JSON request/response
    request_schema = StructType([
        StructField("dataframe_records", ArrayType(StructType([
            StructField("Limit_bal", DoubleType(), True),
            StructField("Age", IntegerType(), True),
            StructField("Pay_0", IntegerType(), True),
            StructField("Pay_2", IntegerType(), True),
            StructField("Pay_3", IntegerType(), True),
            StructField("Pay_4", IntegerType(), True),
            StructField("Pay_5", IntegerType(), True),
            StructField("Pay_6", IntegerType(), True),
            StructField("Bill_amt1", DoubleType(), True),
            StructField("Bill_amt2", DoubleType(), True),
            StructField("Bill_amt3", DoubleType(), True),
            StructField("Bill_amt4", DoubleType(), True),
            StructField("Bill_amt5", DoubleType(), True),
            StructField("Bill_amt6", DoubleType(), True),
            StructField("Pay_amt1", DoubleType(), True),
            StructField("Pay_amt2", DoubleType(), True),
            StructField("Pay_amt3", DoubleType(), True),
            StructField("Pay_amt4", DoubleType(), True),
            StructField("Pay_amt5", DoubleType(), True),
            StructField("Pay_amt6", DoubleType(), True),
            StructField("Sex", StringType(), True),
            StructField("Education", StringType(), True),
            StructField("Marriage", StringType(), True),
        ])), True)
    ])

    response_schema = StructType([
        StructField("predictions", ArrayType(DoubleType()), True)
    ])

    # Parse and flatten the inference table
    monitoring_df = (
        spark.table(inference_table)
        .filter(F.col("status_code") == 200)
        .withColumn("parsed_request", F.from_json(F.col("request"), request_schema))
        .withColumn("parsed_response", F.from_json(F.col("response"), response_schema))
        .withColumn("record", F.explode(F.col("parsed_request.dataframe_records")))
        .select(
            F.col("record.Limit_bal").alias("Limit_bal"),
            F.col("record.Age").alias("Age"),
            F.col("record.Pay_0").alias("Pay_0"),
            F.col("record.Pay_2").alias("Pay_2"),
            F.col("record.Pay_3").alias("Pay_3"),
            F.col("record.Pay_4").alias("Pay_4"),
            F.col("record.Pay_5").alias("Pay_5"),
            F.col("record.Pay_6").alias("Pay_6"),
            F.col("record.Bill_amt1").alias("Bill_amt1"),
            F.col("record.Bill_amt2").alias("Bill_amt2"),
            F.col("record.Bill_amt3").alias("Bill_amt3"),
            F.col("record.Bill_amt4").alias("Bill_amt4"),
            F.col("record.Bill_amt5").alias("Bill_amt5"),
            F.col("record.Bill_amt6").alias("Bill_amt6"),
            F.col("record.Pay_amt1").alias("Pay_amt1"),
            F.col("record.Pay_amt2").alias("Pay_amt2"),
            F.col("record.Pay_amt3").alias("Pay_amt3"),
            F.col("record.Pay_amt4").alias("Pay_amt4"),
            F.col("record.Pay_amt5").alias("Pay_amt5"),
            F.col("record.Pay_amt6").alias("Pay_amt6"),
            F.col("record.Sex").alias("Sex"),
            F.col("record.Education").alias("Education"),
            F.col("record.Marriage").alias("Marriage"),
            F.col("parsed_response.predictions")[0].cast("double").alias("prediction"),
            F.from_unixtime(F.col("timestamp_ms") / 1000).cast("timestamp").alias("timestamp"),
            F.col("model_id"),
        )
    )

    monitoring_df.write.format("delta").mode("overwrite").saveAsTable(monitoring_table)
    logger.info(f"Monitoring table updated: {monitoring_table}")

    # Lakehouse Monitoring — create or refresh
    try:
        workspace.quality_monitors.create(
            table_name=monitoring_table,
            inference_log=MonitorInferenceLog(
                problem_type=MonitorInferenceLogProblemType.PROBLEM_TYPE_CLASSIFICATION,
                model_id_col="model_id",
                timestamp_col="timestamp",
                prediction_col="prediction",
                granularities=["1 day"],
            ),
            assets_dir="/Shared/monitoring/credit-default",
            output_schema_name=f"{catalog}.{schema}",
        )
        logger.info(f"Lakehouse Monitor created for {monitoring_table}")
    except Exception:
        workspace.quality_monitors.run_refresh(table_name=monitoring_table)
        logger.info(f"Lakehouse Monitor refreshed for {monitoring_table}")

except Exception as e:
    logger.error(f"Monitoring failed: {e}")
    sys.exit(1)
