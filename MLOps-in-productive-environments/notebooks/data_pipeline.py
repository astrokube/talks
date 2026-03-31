"""
Lakeflow Spark Declarative Pipeline (SDP) — Medallion Architecture
Credit Card Default Dataset

Bronze → Silver → Gold

- Bronze : Streaming Table   — raw append-only ingestion via Auto Loader
- Silver : Streaming Table   — cleaning, validation, standardisation
- Gold   : Materialized Views — feature table + train/test split (incremental refresh)
"""
from pyspark import pipelines as dp
from pyspark.sql import functions as F

FEATURE_COLS = [
    "Id", "Limit_bal", "Age",
    "Pay_0", "Pay_2", "Pay_3", "Pay_4", "Pay_5", "Pay_6",
    "Bill_amt1", "Bill_amt2", "Bill_amt3", "Bill_amt4", "Bill_amt5", "Bill_amt6",
    "Pay_amt1", "Pay_amt2", "Pay_amt3", "Pay_amt4", "Pay_amt5", "Pay_amt6",
]


# ── BRONZE: Raw ingestion ──────────────────────────────────────────────────────
@dp.table(
    comment="Raw credit card data — append-only, no transformations applied",
    table_properties={
        "quality": "bronze",
        "delta.enableChangeDataFeed": "true",
    },
)
def bronze_credit_default():
    """
    Ingest raw CSV files from the Volume using Auto Loader (cloudFiles).
    Each new file is processed exactly once (streaming semantics).
    Adds _ingestion_timestamp and _source_file audit columns for lineage.
    """
    # spark.conf.get() is called inside the function — safe at pipeline runtime
    catalog = spark.conf.get("catalog", "main")
    schema = spark.conf.get("schema", "masterclass")
    data_path = f"/Volumes/{catalog}/{schema}/data/"

    return (
        spark.readStream.format("cloudFiles")
        .option("cloudFiles.format", "csv")
        .option("cloudFiles.inferColumnTypes", "true")
        .option("header", "true")
        .option("cloudFiles.schemaLocation", f"/Volumes/{catalog}/{schema}/data/_schema")
        .load(data_path)
        # Rename problematic columns here so downstream SDP analysis sees a clean schema:
        .withColumnRenamed("default.payment.next.month", "Default")
        .withColumnRenamed("ID", "Id")
        .withColumn("_ingestion_timestamp", F.to_utc_timestamp(F.current_timestamp(), "UTC"))
        .withColumn("_source_file", F.col("_metadata.file_path"))
    )


# ── SILVER: Cleaning & validation ──────────────────────────────────────────────
@dp.table(
    comment="Cleaned, validated and standardised credit card data",
    table_properties={
        "quality": "silver",
        "delta.enableChangeDataFeed": "true",
    },
)
# Expectations on the OUTPUT schema (after renaming/encoding)
@dp.expect_or_drop("valid_age", "Age > 0")
@dp.expect_or_drop("non_null_limit_bal", "Limit_bal IS NOT NULL")
@dp.expect("valid_default_label", "Default IN (0, 1)")
def silver_credit_default():
    """
    Apply business rules on top of the Bronze streaming table:
      1. Filter invalid categorical integers BEFORE encoding (inside the function,
         while columns are still numeric — avoids the type mismatch that would
         occur if we used @dp.expect_or_drop on post-encoded string columns).
      2. Rename all columns to the project convention.
      3. Encode Sex, Education, Marriage from integer codes to labels.
      4. Drop Bronze audit columns, add Silver timestamp.

    @dp.expect_or_drop decorators run on the returned DataFrame and reference
    the final (renamed) column names, so only numeric/label-safe conditions are used.
    """
    sex_map = F.create_map(
        F.lit(1), F.lit("Male"),
        F.lit(2), F.lit("Female"),
    )
    education_map = F.create_map(
        F.lit(0), F.lit("Others"), F.lit(1), F.lit("Graduate"),
        F.lit(2), F.lit("University"), F.lit(3), F.lit("High School"),
        F.lit(4), F.lit("Others"), F.lit(5), F.lit("Others"), F.lit(6), F.lit("Others"),
    )
    marriage_map = F.create_map(
        F.lit(0), F.lit("Others"), F.lit(1), F.lit("Married"),
        F.lit(2), F.lit("Single"), F.lit(3), F.lit("Others"),
    )

    return (
        spark.readStream.table("bronze_credit_default")
        # 1. Filter invalid rows while categoricals are still integers
        .filter(F.col("AGE") > 0)
        .filter(F.col("EDUCATION").isin(1, 2, 3, 4, 5, 6))
        .filter(F.col("MARRIAGE").isin(1, 2, 3))
        # 2. Standardise column names (Id and Default already handled in Bronze)
        .withColumnRenamed("LIMIT_BAL", "Limit_bal")
        .withColumnRenamed("SEX", "Sex")
        .withColumnRenamed("EDUCATION", "Education")
        .withColumnRenamed("MARRIAGE", "Marriage")
        .withColumnRenamed("AGE", "Age")
        .withColumnRenamed("PAY_0", "Pay_0").withColumnRenamed("PAY_2", "Pay_2")
        .withColumnRenamed("PAY_3", "Pay_3").withColumnRenamed("PAY_4", "Pay_4")
        .withColumnRenamed("PAY_5", "Pay_5").withColumnRenamed("PAY_6", "Pay_6")
        .withColumnRenamed("BILL_AMT1", "Bill_amt1").withColumnRenamed("BILL_AMT2", "Bill_amt2")
        .withColumnRenamed("BILL_AMT3", "Bill_amt3").withColumnRenamed("BILL_AMT4", "Bill_amt4")
        .withColumnRenamed("BILL_AMT5", "Bill_amt5").withColumnRenamed("BILL_AMT6", "Bill_amt6")
        .withColumnRenamed("PAY_AMT1", "Pay_amt1").withColumnRenamed("PAY_AMT2", "Pay_amt2")
        .withColumnRenamed("PAY_AMT3", "Pay_amt3").withColumnRenamed("PAY_AMT4", "Pay_amt4")
        .withColumnRenamed("PAY_AMT5", "Pay_amt5").withColumnRenamed("PAY_AMT6", "Pay_amt6")
        # 4. Encode categoricals to human-readable labels
        .withColumn("Sex", sex_map[F.col("Sex")])
        .withColumn("Education", education_map[F.col("Education")])
        .withColumn("Marriage", marriage_map[F.col("Marriage")])
        # 5. Drop Bronze audit columns, add Silver timestamp
        .drop("_ingestion_timestamp", "_source_file")
        .withColumn("_silver_timestamp", F.to_utc_timestamp(F.current_timestamp(), "UTC"))
    )


# ── GOLD: Feature table — Streaming Table with PRIMARY KEY for Feature Store ───
@dp.table(
    comment=(
        "Gold feature table for ML training and serving. "
        "Only numeric features — ready for RobustScaler. "
        "Streaming Table so Unity Catalog can register the PRIMARY KEY "
        "required by the Feature Engineering client."
    ),
    schema="""
        Id            INT    NOT NULL,
        Limit_bal     DOUBLE,
        Age           INT,
        Pay_0         INT,
        Pay_2         INT,
        Pay_3         INT,
        Pay_4         INT,
        Pay_5         INT,
        Pay_6         INT,
        Bill_amt1     DOUBLE,
        Bill_amt2     DOUBLE,
        Bill_amt3     DOUBLE,
        Bill_amt4     DOUBLE,
        Bill_amt5     DOUBLE,
        Bill_amt6     DOUBLE,
        Pay_amt1      DOUBLE,
        Pay_amt2      DOUBLE,
        Pay_amt3      DOUBLE,
        Pay_amt4      DOUBLE,
        Pay_amt5      DOUBLE,
        Pay_amt6      DOUBLE,
        Default       INT,
        CONSTRAINT gold_features_pk PRIMARY KEY (Id)
    """,
    table_properties={
        "quality": "gold",
        "delta.enableChangeDataFeed": "true",
        "delta.enableRowTracking": "true",
        "delta.enableDeletionVectors": "true",
    },
)
def gold_features():
    """
    Streaming Table over Silver: projects only the numeric feature columns
    used by the ML model. Using readStream (instead of read) makes this a
    real Delta table — required for PRIMARY KEY constraints in Unity Catalog,
    which the Feature Engineering client needs to register it as a Feature Table.
    """
    return (
        spark.readStream.table("silver_credit_default")
        .select(*FEATURE_COLS, "Default")
    )


# ── GOLD: Train / Test split — deterministic Materialized Views ────────────────
@dp.table(
    comment="Training set (~80%). Hash-based split on Id — deterministic and shuffle-free.",
    table_properties={
        "quality": "gold",
        "delta.enableChangeDataFeed": "true",
    },
)
def gold_train_set():
    """
    Deterministic 80% split: MOD(ABS(HASH(Id)), 10) < 8.
    No shuffle, no randomness — same row always goes to the same split.
    """
    return (
        spark.read.table("silver_credit_default")
        .where(F.abs(F.hash(F.col("Id"))) % 10 < 8)
        .withColumn("Update_timestamp_utc", F.to_utc_timestamp(F.current_timestamp(), "UTC"))
    )


@dp.table(
    comment="Test set (~20%). Complement of gold_train_set.",
    table_properties={
        "quality": "gold",
        "delta.enableChangeDataFeed": "true",
    },
)
def gold_test_set():
    return (
        spark.read.table("silver_credit_default")
        .where(F.abs(F.hash(F.col("Id"))) % 10 >= 8)
        .withColumn("Update_timestamp_utc", F.to_utc_timestamp(F.current_timestamp(), "UTC"))
    )
