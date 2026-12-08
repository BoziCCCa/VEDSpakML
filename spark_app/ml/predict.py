"""Load a saved model and score it on the holdout split.

Reuses the data-prep from train.py so the holdout gets exactly the same
filters and derived columns the model was trained on. Writes per-row
predictions (parquet) + a metrics JSON for the results notebook to pull.

For what-if predictions (slow probability per cell at a given hour/weekday/
engine), see scenario.py.

Usage:
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/predict.py --task trip_fuel    --model rf
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/predict.py --task slow_traffic --model gbt
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/predict.py --task slow_traffic --model both
"""
import argparse

from pyspark.sql import SparkSession, functions as F
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array

from train import (
    MODELS_PREFIX, METRICS_PREFIX,
    FUEL_LABEL, SLOW_LABEL,
    load_trips, load_windows,
    evaluate_fuel, evaluate_slow,
    baseline_per_engine, baseline_majority,
    write_json_to_hdfs,
)


PREDS_PREFIX = "hdfs://namenode:9000/ved/ml/predictions"


def evaluate_trip_fuel(spark, kind):
    df = load_trips(spark, fraction=1.0)
    train   = df.filter(F.col("split") == "train")
    holdout = df.filter(F.col("split") == "holdout").cache()

    model = PipelineModel.load(f"{MODELS_PREFIX}/trip_fuel_{kind}")
    preds = model.transform(holdout)

    metrics = {
        "task":     "trip_fuel",
        "model":    kind,
        "mode":     "evaluate",
        "n":        holdout.count(),
        "holdout":  evaluate_fuel(preds),
        "baseline": baseline_per_engine(train, holdout),
    }

    # Keep context columns so the results notebook can slice errors.
    rows = preds.select(
        "veh_id", "trip", "engine_type", "weight_lb", "split",
        "start_hour", "start_weekday", "start_month", "is_weekend",
        "duration_s", "distance_km", FUEL_LABEL,
        F.col("prediction").alias("predicted_fuel_l"),
    )
    rows.write.mode("overwrite").parquet(f"{PREDS_PREFIX}/trip_fuel_{kind}_holdout")
    write_json_to_hdfs(spark, f"{METRICS_PREFIX}/trip_fuel_{kind}_holdout.json", metrics)

    h = metrics["holdout"]
    b = metrics["baseline"]
    print(f"\n[{kind} holdout]  n={metrics['n']:,}")
    print(f"  model    RMSE {h['rmse']:.4f}  MAE {h['mae']:.4f}  R2 {h['r2']:.4f}")
    print(f"  baseline RMSE {b['rmse']:.4f}  MAE {b['mae']:.4f}")


def evaluate_slow_traffic(spark, kind):
    df = load_windows(spark, fraction=1.0)
    train   = df.filter(F.col("split") == "train")
    holdout = df.filter(F.col("split") == "holdout").cache()

    model = PipelineModel.load(f"{MODELS_PREFIX}/slow_traffic_{kind}")
    preds = model.transform(holdout)

    metrics = {
        "task":     "slow_traffic",
        "model":    kind,
        "mode":     "evaluate",
        "n":        holdout.count(),
        "holdout":  evaluate_slow(preds),
        "baseline": baseline_majority(train, holdout),
    }

    # prob_slow = probability of the positive class, pulled out of the Vector.
    rows = preds.select(
        "veh_id", "trip", "win_in_trip", "cell_id", "hour",
        "start_weekday", "is_weekend", "engine_type", "split",
        SLOW_LABEL,
        F.col("prediction").alias("predicted_slow"),
        vector_to_array("probability").getItem(1).alias("prob_slow"),
    )
    rows.write.mode("overwrite").parquet(f"{PREDS_PREFIX}/slow_traffic_{kind}_holdout")
    write_json_to_hdfs(spark, f"{METRICS_PREFIX}/slow_traffic_{kind}_holdout.json", metrics)

    h = metrics["holdout"]
    b = metrics["baseline"]
    print(f"\n[{kind} holdout]  n={metrics['n']:,}")
    print(f"  model    ROC {h['areaUnderROC']:.4f}  PR {h['areaUnderPR']:.4f}  "
          f"acc {h['accuracy']:.4f}  F1 {h['f1']:.4f}")
    print(f"  baseline (always {b['majority_class']})  acc {b['accuracy']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task",  required=True, choices=["trip_fuel", "slow_traffic"])
    ap.add_argument("--model", required=True, choices=["rf", "gbt", "both"])
    args = ap.parse_args()

    spark = (SparkSession.builder
             .appName(f"ved-ml-predict-{args.task}-{args.model}")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")

    kinds = ["rf", "gbt"] if args.model == "both" else [args.model]
    for kind in kinds:
        if args.task == "trip_fuel":
            evaluate_trip_fuel(spark, kind)
        else:
            evaluate_slow_traffic(spark, kind)

    spark.stop()


if __name__ == "__main__":
    main()
