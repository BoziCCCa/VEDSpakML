"""Train a model for Task A (trip fuel) or Task B (slow traffic).

Reads the appropriate feature table from HDFS, tunes RF or GBT on split='train'
with TrainValidationSplit, evaluates the winner on split='test' against a
baseline, writes the PipelineModel + a metrics JSON to HDFS.

Usage:
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/train.py --task trip_fuel    --model rf
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/train.py --task trip_fuel    --model both
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/train.py --task slow_traffic --model rf
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/train.py --task slow_traffic --model both
"""
import argparse
import json
import time

from pyspark.sql import SparkSession, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import RandomForestRegressor, GBTRegressor
from pyspark.ml.classification import RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import (
    RegressionEvaluator,
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.tuning import TrainValidationSplit, ParamGridBuilder


TRIPS_PATH     = "hdfs://namenode:9000/ved/ml/features/trips"
WINDOWS_PATH   = "hdfs://namenode:9000/ved/ml/features/windows"
MODELS_PREFIX  = "hdfs://namenode:9000/ved/ml/models"
METRICS_PREFIX = "hdfs://namenode:9000/ved/ml/metrics"


# Task A: trip fuel

FUEL_LABEL = "trip_fuel_l"
FUEL_NUMERIC = [
    "duration_s", "distance_km", "idle_frac", "n_stops",
    "max_speed_kmh", "max_accel_ms2", "min_accel_ms2", "std_accel_ms2",
    "start_hour", "start_weekday", "start_month", "is_weekend_int",
    "weight_lb_imp",
]


def load_trips(spark, fraction):
    df = spark.read.parquet(TRIPS_PATH)
    # ICE + fuel=0 means MAF wasn't logged; the engine still burned fuel.
    df = df.filter(~((F.col("engine_type") == "ICE") & (F.col(FUEL_LABEL) == 0.0)))
    # Single-event trips have no speed/accel stats.
    df = df.dropna(subset=["duration_s", "distance_km", "max_accel_ms2"])
    df = df.withColumn("idle_frac", F.col("idle_s") / F.col("duration_s"))
    df = df.withColumn("is_weekend_int", F.col("is_weekend").cast("int"))
    if fraction < 1.0:
        df = df.sample(fraction, seed=42)
    return df


def build_fuel_pipeline(kind):
    prep = _common_prep(FUEL_NUMERIC)
    if kind == "rf":
        model = RandomForestRegressor(featuresCol="features", labelCol=FUEL_LABEL,
                                      seed=42)
        grid = (ParamGridBuilder()
                .addGrid(model.numTrees, [50, 100])
                .addGrid(model.maxDepth, [5, 10])
                .build())
    else:
        model = GBTRegressor(featuresCol="features", labelCol=FUEL_LABEL,
                             seed=42, checkpointInterval=10)
        grid = (ParamGridBuilder()
                .addGrid(model.maxIter, [20, 50])
                .addGrid(model.maxDepth, [5])
                .build())
    return Pipeline(stages=prep + [model]), grid


def evaluate_fuel(preds):
    return {name: float(RegressionEvaluator(labelCol=FUEL_LABEL, metricName=name)
                        .evaluate(preds))
            for name in ("rmse", "mae", "r2")}


def baseline_per_engine(train, test):
    """Predict each test trip with the mean fuel of train trips sharing its
    engine_type. Falls back to the overall mean for unseen engines."""
    per_engine = train.groupBy("engine_type").agg(F.avg(FUEL_LABEL).alias("pred"))
    overall = train.agg(F.avg(FUEL_LABEL)).first()[0]
    scored = (test.join(per_engine, "engine_type", "left")
                  .withColumn("pred", F.coalesce("pred", F.lit(overall))))
    ev = lambda m: float(RegressionEvaluator(labelCol=FUEL_LABEL, predictionCol="pred",
                                             metricName=m).evaluate(scored))
    return {"rmse": ev("rmse"), "mae": ev("mae"), "overall_mean": float(overall)}


def train_fuel_one(spark, kind, train, test):
    pipeline, grid = build_fuel_pipeline(kind)
    tvs = TrainValidationSplit(
        estimator=pipeline, estimatorParamMaps=grid,
        evaluator=RegressionEvaluator(labelCol=FUEL_LABEL, metricName="rmse"),
        trainRatio=0.75, parallelism=2, seed=42,
    )

    t0 = time.time()
    model = tvs.fit(train).bestModel
    train_secs = time.time() - t0

    metrics = {
        "task":        "trip_fuel",
        "model":       kind,
        "train_secs":  round(train_secs, 1),
        "best_params": best_params(model.stages[-1], kind),
        "test":        {"n": test.count(), **evaluate_fuel(model.transform(test))},
        "baseline":    baseline_per_engine(train, test),
    }

    model.write().overwrite().save(f"{MODELS_PREFIX}/trip_fuel_{kind}")
    write_json_to_hdfs(spark, f"{METRICS_PREFIX}/trip_fuel_{kind}.json", metrics)

    print(f"\n[{kind}] best {metrics['best_params']}  train={train_secs:.0f}s")
    print(f"  test     RMSE {metrics['test']['rmse']:.4f}  "
          f"MAE {metrics['test']['mae']:.4f}  R2 {metrics['test']['r2']:.4f}")
    print(f"  baseline RMSE {metrics['baseline']['rmse']:.4f}  "
          f"MAE {metrics['baseline']['mae']:.4f}")


# Task B: slow traffic

SLOW_LABEL = "is_slow"
# Behaviour features (n_stops, duration_s, std_speed_kmh, avg_engine_rpm)
# carry the real within-window signal; scenario mode imputes per-(cell, hour)
# averages for them.
SLOW_NUMERIC = [
    "cell_lat_int", "cell_lon_int",
    "hour", "start_weekday", "is_weekend_int",
    "weight_lb_imp",
    "n_stops", "duration_s",
    "std_speed_kmh_imp", "avg_engine_rpm_imp",
]
SLOW_IMPUTE = ["weight_lb", "std_speed_kmh", "avg_engine_rpm"]


def load_windows(spark, fraction):
    df = spark.read.parquet(WINDOWS_PATH)
    # Windows without a reference speed never got a label.
    df = df.filter(F.col(SLOW_LABEL).isNotNull())
    # cell_id looks like "21114_-41872"; split into numeric lat/lon so trees
    # can learn spatial structure without a 23k-way one-hot.
    df = df.withColumn("cell_lat_int", F.split("cell_id", "_").getItem(0).cast("int"))
    df = df.withColumn("cell_lon_int", F.split("cell_id", "_").getItem(1).cast("int"))
    df = df.withColumn("is_weekend_int", F.col("is_weekend").cast("int"))
    if fraction < 1.0:
        df = df.sample(fraction, seed=42)
    return df


def add_class_weights(train):
    """Inverse-frequency weights so the ~18% slow class isn't drowned out."""
    pos = train.filter(F.col(SLOW_LABEL) == 1).count()
    neg = train.filter(F.col(SLOW_LABEL) == 0).count()
    n = pos + neg
    return train.withColumn(
        "class_weight",
        F.when(F.col(SLOW_LABEL) == 1, F.lit(n / (2.0 * pos)))
         .otherwise(F.lit(n / (2.0 * neg)))
    )


def build_slow_pipeline(kind):
    prep = _common_prep(SLOW_NUMERIC, impute_cols=SLOW_IMPUTE)
    if kind == "rf":
        model = RandomForestClassifier(featuresCol="features", labelCol=SLOW_LABEL,
                                       weightCol="class_weight", seed=42)
        grid = (ParamGridBuilder()
                .addGrid(model.numTrees, [50, 100])
                .addGrid(model.maxDepth, [5, 10])
                .build())
    else:
        model = GBTClassifier(featuresCol="features", labelCol=SLOW_LABEL,
                              weightCol="class_weight", seed=42,
                              checkpointInterval=10)
        grid = (ParamGridBuilder()
                .addGrid(model.maxIter, [20, 50])
                .addGrid(model.maxDepth, [5])
                .build())
    return Pipeline(stages=prep + [model]), grid


def evaluate_slow(preds):
    bce = BinaryClassificationEvaluator(labelCol=SLOW_LABEL,
                                        rawPredictionCol="rawPrediction")
    out = {m: float(bce.setMetricName(m).evaluate(preds))
           for m in ("areaUnderROC", "areaUnderPR")}
    mce = lambda m: float(MulticlassClassificationEvaluator(
        labelCol=SLOW_LABEL, predictionCol="prediction", metricName=m).evaluate(preds))
    out["accuracy"] = mce("accuracy")
    out["f1"]       = mce("f1")
    return out


def baseline_majority(train, test):
    """Always predict the majority class from train. Anchors accuracy."""
    majority = (train.groupBy(SLOW_LABEL).count()
                     .orderBy(F.desc("count")).first()[SLOW_LABEL])
    n = test.count()
    correct = test.filter(F.col(SLOW_LABEL) == majority).count()
    return {"majority_class": int(majority), "accuracy": correct / n if n else 0.0}


def train_slow_one(spark, kind, train, test):
    pipeline, grid = build_slow_pipeline(kind)
    tvs = TrainValidationSplit(
        estimator=pipeline, estimatorParamMaps=grid,
        evaluator=BinaryClassificationEvaluator(labelCol=SLOW_LABEL,
                                                metricName="areaUnderROC"),
        trainRatio=0.75, parallelism=2, seed=42,
    )

    t0 = time.time()
    model = tvs.fit(train).bestModel
    train_secs = time.time() - t0

    metrics = {
        "task":        "slow_traffic",
        "model":       kind,
        "train_secs":  round(train_secs, 1),
        "best_params": best_params(model.stages[-1], kind),
        "test":        {"n": test.count(), **evaluate_slow(model.transform(test))},
        "baseline":    baseline_majority(train, test),
    }

    model.write().overwrite().save(f"{MODELS_PREFIX}/slow_traffic_{kind}")
    write_json_to_hdfs(spark, f"{METRICS_PREFIX}/slow_traffic_{kind}.json", metrics)

    t = metrics["test"]
    b = metrics["baseline"]
    print(f"\n[{kind}] best {metrics['best_params']}  train={train_secs:.0f}s")
    print(f"  test     ROC {t['areaUnderROC']:.4f}  PR {t['areaUnderPR']:.4f}  "
          f"acc {t['accuracy']:.4f}  F1 {t['f1']:.4f}")
    print(f"  baseline (always {b['majority_class']})  acc {b['accuracy']:.4f}")


# Shared helpers

def _common_prep(numeric_cols, impute_cols=("weight_lb",)):
    """Median-impute the listed columns (producing `<col>_imp` outputs),
    one-hot engine_type, assemble into `features`."""
    impute_in  = list(impute_cols)
    impute_out = [f"{c}_imp" for c in impute_in]
    return [
        Imputer(inputCols=impute_in, outputCols=impute_out, strategy="median"),
        StringIndexer(inputCol="engine_type", outputCol="engine_type_idx",
                      handleInvalid="keep"),
        OneHotEncoder(inputCol="engine_type_idx", outputCol="engine_type_vec",
                      handleInvalid="keep"),
        VectorAssembler(inputCols=numeric_cols + ["engine_type_vec"],
                        outputCol="features"),
    ]


def best_params(fitted_stage, kind):
    wanted = {"numTrees", "maxDepth"} if kind == "rf" else {"maxIter", "maxDepth"}
    return {p.name: v
            for p, v in fitted_stage.extractParamMap().items()
            if p.name in wanted}


def write_json_to_hdfs(spark, path, obj):
    """Write one JSON file via the Hadoop FS API (Spark would write a dir)."""
    jvm = spark.sparkContext._jvm
    conf = spark.sparkContext._jsc.hadoopConfiguration()
    fs = jvm.org.apache.hadoop.fs.FileSystem.get(jvm.java.net.URI(path), conf)
    out = fs.create(jvm.org.apache.hadoop.fs.Path(path), True)
    try:
        out.write(bytearray(json.dumps(obj, indent=2), "utf-8"))
    finally:
        out.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task",     required=True, choices=["trip_fuel", "slow_traffic"])
    ap.add_argument("--model",    required=True, choices=["rf", "gbt", "both"])
    ap.add_argument("--fraction", type=float, default=1.0)
    args = ap.parse_args()

    spark = (SparkSession.builder
             .appName(f"ved-ml-train-{args.task}-{args.model}")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    kinds = ["rf", "gbt"] if args.model == "both" else [args.model]

    if args.task == "trip_fuel":
        df = load_trips(spark, args.fraction)
        train = df.filter(F.col("split") == "train").cache()
        test  = df.filter(F.col("split") == "test").cache()
        print(f"train rows: {train.count():,}   test rows: {test.count():,}")
        for kind in kinds:
            train_fuel_one(spark, kind, train, test)
    else:
        df = load_windows(spark, args.fraction)
        train = add_class_weights(df.filter(F.col("split") == "train")).cache()
        test  = df.filter(F.col("split") == "test").cache()
        print(f"train rows: {train.count():,}   test rows: {test.count():,}")
        for kind in kinds:
            train_slow_one(spark, kind, train, test)

    spark.stop()


if __name__ == "__main__":
    main()
