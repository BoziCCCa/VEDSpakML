"""Collapse the event-level dynamic table into 60-second windows, label each
window as slow / not-slow relative to that cell-hour's reference speed, and
write both the windows and the reference-speed table to HDFS.

One row per (veh_id, trip, window_in_trip) with:
  - window aggregates (speed stats, stops, duration, distance, avg MAF)
  - spatial context (cell_id = coarse ~200 m lat-lon grid)
  - temporal context (hour, weekday, is_weekend)
  - static-table join (engine_type, vehicle_class, weight_lb)
  - label: is_slow (1 if avg window speed < 0.6 * ref speed for its cell-hour)
  - split: carried from the parent trip

Reference speeds (/ved/ml/ref/cell_speeds):
  one row per (cell_id, hour) computed from train windows only:
    ref_speed_kmh  = median avg window speed in that cell-hour
    ref_n_windows  = support (small = less reliable)
  Also used by scenario.py.

Windows without a matching ref (an unseen cell-hour at train time) get
is_slow = null and are excluded downstream.

Usage:
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/build_window_features.py --dry-run --month 2017-11
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/build_window_features.py
"""
import argparse
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from common import add_dt, add_week_idx, add_split

DYN_PATH        = "hdfs://namenode:9000/ved/cleaned/dynamic"
STATIC_PATH     = "hdfs://namenode:9000/ved/cleaned/static"
WINDOWS_OUT     = "hdfs://namenode:9000/ved/ml/features/windows"
CELL_SPEEDS_OUT = "hdfs://namenode:9000/ved/ml/ref/cell_speeds"

# 60 s at ~1 Hz sampling = a handful of events per window.
WINDOW_MS = 60_000

# lat/lon * 500 then floor() gives ~220 m rows and ~165 m columns at Ann
# Arbor's latitude. Good enough as a traffic-density proxy.
CELL_SCALE = 500

# Transition thresholds for a "stop" event (km/h).
STOP_FROM_KMH = 3.0
STOP_TO_KMH   = 1.0

# A window is slow if its avg speed is below SLOW_FRACTION * its cell-hour ref.
SLOW_FRACTION = 0.6


def enrich_events(dyn):
    """Per-event derivations before the window group-by."""
    w = Window.partitionBy("veh_id", "trip").orderBy("event_time")
    dyn = dyn.withColumn("speed_prev", F.lag("speed_kmh").over(w))
    dyn = dyn.withColumn(
        "stop_event",
        F.when((F.col("speed_prev") >= STOP_FROM_KMH) &
               (F.col("speed_kmh")  <  STOP_TO_KMH), 1).otherwise(0)
    )
    # ts_ms is ms since trip_start_time; floor-div to get a 60-s window index.
    dyn = dyn.withColumn("win_in_trip",
                         (F.col("ts_ms") / F.lit(WINDOW_MS)).cast("int"))
    # Coarse lat-lon cell id.
    dyn = dyn.withColumn("cell_lat", F.floor(F.col("lat") * CELL_SCALE).cast("int"))
    dyn = dyn.withColumn("cell_lon", F.floor(F.col("lon") * CELL_SCALE).cast("int"))
    dyn = dyn.withColumn("cell_id", F.concat_ws("_", "cell_lat", "cell_lon"))
    dyn = dyn.withColumn("hour", F.hour("event_time"))
    return dyn


def build_windows(dyn, sta):
    """One row per (veh_id, trip, win_in_trip). No label yet."""
    windows = (
        dyn.groupBy("veh_id", "trip", "win_in_trip").agg(
            F.first("trip_start_time").alias("trip_start_time"),
            F.first("week_idx").alias("week_idx"),
            F.first("split").alias("split"),
            F.count("*").alias("n_events"),
            F.sum("dt_s").alias("duration_s"),
            F.sum(F.col("speed_kmh") * F.col("dt_s") / 3600.0).alias("distance_km"),
            F.avg("speed_kmh").alias("avg_speed_kmh"),
            F.stddev("speed_kmh").alias("std_speed_kmh"),
            F.max("speed_kmh").alias("max_speed_kmh"),
            F.sum("stop_event").alias("n_stops"),
            F.avg("maf_g_s").alias("avg_maf_g_s"),
            F.avg("engine_rpm").alias("avg_engine_rpm"),
            F.min("event_time").alias("window_start_time"),
            # A 60 s window rarely crosses a 200 m cell (needs > 12 m/s mean).
            F.first("cell_id").alias("cell_id"),
            F.first("hour").alias("hour"),
        )
        .withColumn("start_weekday", F.dayofweek("trip_start_time"))
        .withColumn("is_weekend",    F.dayofweek("trip_start_time").isin([1, 7]))
        .join(sta.select("veh_id", "engine_type", "vehicle_class", "weight_lb"),
              "veh_id", "left")
    )
    return windows


def compute_ref_speeds(windows):
    """Median avg window speed per (cell_id, hour), from train windows only."""
    return (
        windows.filter(F.col("split") == "train")
               .filter(F.col("avg_speed_kmh").isNotNull())
               .groupBy("cell_id", "hour")
               .agg(
                   F.expr("approx_percentile(avg_speed_kmh, 0.5)")
                     .alias("ref_speed_kmh"),
                   F.count("*").alias("ref_n_windows"),
               )
    )


def label_windows(windows, ref):
    """Left-join ref speeds and compute is_slow. Null ref -> null label."""
    labeled = windows.join(ref, ["cell_id", "hour"], "left")
    labeled = labeled.withColumn(
        "is_slow",
        F.when(F.col("ref_speed_kmh").isNull() | F.col("avg_speed_kmh").isNull(),
               F.lit(None).cast("int"))
         .otherwise((F.col("avg_speed_kmh") < SLOW_FRACTION * F.col("ref_speed_kmh"))
                    .cast("int"))
    )
    return labeled


def print_sanity(windows, ref, labeled):
    windows.cache(); labeled.cache(); ref.cache()

    print(f"\nwindows produced: {windows.count():,}")
    print(f"cell_id x hour ref entries: {ref.count():,}")

    print("\n--- split distribution (windows) ---")
    windows.groupBy("split").count().orderBy("split").show(truncate=False)

    print("--- window duration stats (expect many around 60 s) ---")
    windows.selectExpr(
        "min(duration_s) as min",
        "approx_percentile(duration_s, 0.5) as median",
        "avg(duration_s) as mean",
        "max(duration_s) as max",
    ).show(truncate=False)

    print("--- avg_speed_kmh overall ---")
    windows.selectExpr(
        "approx_percentile(avg_speed_kmh, 0.1) as p10",
        "approx_percentile(avg_speed_kmh, 0.5) as median",
        "approx_percentile(avg_speed_kmh, 0.9) as p90",
        "max(avg_speed_kmh) as max",
    ).show(truncate=False)

    print("--- ref_speed distribution (train only) ---")
    ref.selectExpr(
        "approx_percentile(ref_speed_kmh, 0.1) as p10",
        "approx_percentile(ref_speed_kmh, 0.5) as median",
        "approx_percentile(ref_speed_kmh, 0.9) as p90",
        "avg(ref_n_windows) as avg_support",
    ).show(truncate=False)

    print("--- labelled windows: is_slow distribution ---")
    labeled.groupBy("is_slow").count().orderBy("is_slow").show(truncate=False)

    print("--- label coverage per split ---")
    labeled.groupBy("split").agg(
        F.count("*").alias("windows"),
        F.sum(F.col("is_slow").isNotNull().cast("int")).alias("labelled"),
        F.sum(F.when(F.col("is_slow") == 1, 1).otherwise(0)).alias("slow"),
    ).orderBy("split").show(truncate=False)

    print("--- feature null counts ---")
    exprs = [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in labeled.columns]
    labeled.agg(*exprs).show(vertical=True, truncate=False)

    print("--- 5 sample rows ---")
    labeled.select("veh_id", "trip", "win_in_trip", "cell_id", "hour",
                   "avg_speed_kmh", "ref_speed_kmh", "is_slow",
                   "engine_type", "split") \
           .show(5, truncate=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", help="restrict to one event_month partition (e.g. 2017-11)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print sanity stats, do not write to HDFS")
    ap.add_argument("--windows-out",     default=WINDOWS_OUT)
    ap.add_argument("--cell-speeds-out", default=CELL_SPEEDS_OUT)
    args = ap.parse_args()

    spark = SparkSession.builder.appName("ved-ml-build-windows").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    dyn = spark.read.parquet(DYN_PATH)
    if args.month:
        dyn = dyn.filter(F.col("event_month") == args.month)
    dyn = add_split(add_week_idx(add_dt(dyn)))
    dyn = enrich_events(dyn)
    sta = spark.read.parquet(STATIC_PATH)

    windows = build_windows(dyn, sta)
    ref     = compute_ref_speeds(windows)
    labeled = label_windows(windows, ref)

    print_sanity(windows, ref, labeled)

    if args.dry_run:
        print("\n[dry-run] no output written")
    else:
        ref.write.mode("overwrite").parquet(args.cell_speeds_out)
        print(f"\nwrote cell-speed reference to {args.cell_speeds_out}")
        (labeled.write.mode("overwrite")
                .partitionBy("split")
                .parquet(args.windows_out))
        print(f"wrote windows to {args.windows_out}  (partitioned by split)")

    spark.stop()


if __name__ == "__main__":
    main()
