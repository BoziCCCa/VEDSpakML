"""Predict slow-traffic probability per cell for a chosen scenario.

What-if generator for Task B: given a weekday, engine type, and (optionally)
hour of day, produce one row per cell_id in the reference table with the
model's predicted slow probability. Feeds the per-hour Folium heatmap in the
results notebook.

The behaviour features the model needs (n_stops, duration_s, std_speed_kmh,
avg_engine_rpm) aren't known at prediction time - there are no live sensors.
We impute them with per-(cell_id, hour) averages from training windows, so
each cell gets its own "typical driving" baseline.

Usage:
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/scenario.py --model gbt
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/scenario.py --model gbt --hour 17
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/scenario.py --model rf  --hour 8 --weekday 2 --engine-type HEV
"""
import argparse

from pyspark.sql import SparkSession, functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array

from train import MODELS_PREFIX, load_windows


CELL_SPEEDS_PATH = "hdfs://namenode:9000/ved/ml/ref/cell_speeds"
PREDS_PREFIX     = "hdfs://namenode:9000/ved/ml/predictions"


def cell_hour_behaviour(spark):
    """Per-(cell_id, hour) averages of the behaviour features, from train
    windows. Used as imputed defaults for scenario predictions."""
    train = load_windows(spark, fraction=1.0).filter(F.col("split") == "train")
    return (train.groupBy("cell_id", "hour").agg(
        F.avg("n_stops").alias("n_stops"),
        F.avg("duration_s").alias("duration_s"),
        F.avg("std_speed_kmh").alias("std_speed_kmh"),
        F.avg("avg_engine_rpm").alias("avg_engine_rpm"),
    ))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",       required=True, choices=["rf", "gbt"])
    ap.add_argument("--hour",        type=int, default=None,
                    help="limit to one hour of day; omit to score all 0-23")
    ap.add_argument("--weekday",     type=int, default=5,
                    help="1=Sun..7=Sat (Spark's dayofweek); default 5 = Thursday")
    ap.add_argument("--engine-type", default="ICE",
                    choices=["ICE", "HEV", "PHEV", "EV"])
    args = ap.parse_args()

    spark = (SparkSession.builder
             .appName(f"ved-ml-scenario-{args.model}")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    behaviour = cell_hour_behaviour(spark)

    # Start from every (cell_id, hour) in the reference table.
    scenario = spark.read.parquet(CELL_SPEEDS_PATH).select("cell_id", "hour")
    if args.hour is not None:
        scenario = scenario.filter(F.col("hour") == args.hour)

    scenario = (
        scenario.join(behaviour, ["cell_id", "hour"], "left")
                .withColumn("cell_lat_int",   F.split("cell_id", "_").getItem(0).cast("int"))
                .withColumn("cell_lon_int",   F.split("cell_id", "_").getItem(1).cast("int"))
                .withColumn("start_weekday",  F.lit(args.weekday))
                .withColumn("is_weekend_int", F.lit(1 if args.weekday in (1, 7) else 0))
                .withColumn("engine_type",    F.lit(args.engine_type))
                # weight_lb left null; the pipeline's Imputer fills with the
                # training-time median.
                .withColumn("weight_lb",      F.lit(None).cast("int"))
    )

    model = PipelineModel.load(f"{MODELS_PREFIX}/slow_traffic_{args.model}")
    preds = model.transform(scenario)

    out = preds.select(
        "cell_id", "cell_lat_int", "cell_lon_int",
        "hour", "start_weekday", "engine_type",
        vector_to_array("probability").getItem(1).alias("prob_slow"),
        F.col("prediction").alias("predicted_slow"),
    )

    # Suffix encodes the scenario filters so multiple runs don't overwrite.
    parts = [f"wkd{args.weekday}", args.engine_type.lower()]
    if args.hour is not None:
        parts.insert(0, f"h{args.hour:02d}")
    suffix = "_".join(parts)
    out_path = f"{PREDS_PREFIX}/scenario_{args.model}_{suffix}"

    out.write.mode("overwrite").parquet(out_path)
    (out.coalesce(1)
        .write.mode("overwrite")
        .option("header", "true")
        .csv(out_path + "_csv"))

    print(f"\n[scenario {args.model}] weekday={args.weekday}  "
          f"engine_type={args.engine_type}  "
          f"{'hour='+str(args.hour) if args.hour is not None else 'hours=0-23'}")
    print(f"  cells scored: {out.count():,}")
    print(f"  wrote parquet -> {out_path}")
    print(f"  wrote csv     -> {out_path}_csv/")

    spark.stop()


if __name__ == "__main__":
    main()
