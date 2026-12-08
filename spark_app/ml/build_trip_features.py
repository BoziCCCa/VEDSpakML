"""Collapse the event-level dynamic table down to one row per trip.

One row per (veh_id, trip) with drive-shape aggregates, trip-start context,
static-table join, a MAF-derived fuel label, and the carried split.

The label needs care. `fuel_rate_l_h` is only populated for PHEVs (~25% of
their rows), unusable fleet-wide. MAF is populated for 80-99% of engine-
equipped rows, so we derive fuel from MAF via stoichiometry:
    fuel_L/h = maf_g_s * 3600 / (AFR * fuel_density)
with AFR = 14.7 (gasoline), density = 737 g/L. When MAF is null (engine off
in a hybrid) the per-event contribution is 0. EVs come out with trip_fuel_l
= 0 by design; they stay in the table so engine_type teaches the model to
predict 0 for them.

Usage:
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/build_trip_features.py --dry-run --month 2017-11
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/build_trip_features.py
"""
import argparse
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from common import add_dt, add_week_idx, add_split

DYN_PATH    = "hdfs://namenode:9000/ved/cleaned/dynamic"
STATIC_PATH = "hdfs://namenode:9000/ved/cleaned/static"
TRIPS_OUT   = "hdfs://namenode:9000/ved/ml/features/trips"

# Transition from moving (>= STOP_FROM) to not moving (< STOP_TO) = one stop.
STOP_FROM_KMH = 3.0
STOP_TO_KMH   = 1.0
# Anything below this counts as idle time.
IDLE_KMH = 1.0

# MAF -> fuel: AFR_STOICH * FUEL_DENSITY_G_PER_L grams of air per litre of fuel.
AFR_STOICH           = 14.7
FUEL_DENSITY_G_PER_L = 737.0
FUEL_L_PER_G_AIR = 1.0 / (AFR_STOICH * FUEL_DENSITY_G_PER_L)


def build_trip_table(dyn, sta):
    """Enriched dynamic table + static table -> one row per (veh_id, trip)."""
    # Per-event derivations before the group-by.
    w = Window.partitionBy("veh_id", "trip").orderBy("event_time")
    dyn = dyn.withColumn("speed_prev", F.lag("speed_kmh").over(w))
    dyn = dyn.withColumn(
        "accel_ms2",
        F.when(F.col("dt_s") > 0,
               ((F.col("speed_kmh") - F.col("speed_prev")) / 3.6) / F.col("dt_s"))
         .otherwise(F.lit(None).cast("double"))
    )
    dyn = dyn.withColumn(
        "stop_event",
        F.when((F.col("speed_prev") >= STOP_FROM_KMH) &
               (F.col("speed_kmh")  <  STOP_TO_KMH), 1).otherwise(0)
    )
    # fuel_L = maf_g/s * dt_s * (1 L / (AFR * density_g/L))
    dyn = dyn.withColumn(
        "fuel_l_evt",
        F.coalesce(F.col("maf_g_s"), F.lit(0.0)) * F.col("dt_s") * FUEL_L_PER_G_AIR
    )

    # Aggregate per trip.
    trips = (
        dyn.groupBy("veh_id", "trip").agg(
            F.first("trip_start_time").alias("trip_start_time"),
            F.first("week_idx").alias("week_idx"),
            F.first("split").alias("split"),
            F.count("*").alias("n_events"),
            F.sum("dt_s").alias("duration_s"),
            F.sum(F.col("speed_kmh") * F.col("dt_s") / 3600.0).alias("distance_km"),
            F.avg("speed_kmh").alias("avg_speed_kmh"),
            F.max("speed_kmh").alias("max_speed_kmh"),
            F.sum(F.when(F.col("speed_kmh") < IDLE_KMH, F.col("dt_s"))
                   .otherwise(0.0)).alias("idle_s"),
            F.sum("stop_event").alias("n_stops"),
            F.max("accel_ms2").alias("max_accel_ms2"),
            F.min("accel_ms2").alias("min_accel_ms2"),   # heaviest braking
            F.stddev("accel_ms2").alias("std_accel_ms2"),
            F.sum("fuel_l_evt").alias("trip_fuel_l"),
        )
        # Trip-start context.
        .withColumn("start_hour",    F.hour("trip_start_time"))
        .withColumn("start_weekday", F.dayofweek("trip_start_time"))  # 1=Sun..7=Sat
        .withColumn("start_month",   F.month("trip_start_time"))
        .withColumn("is_weekend",    F.dayofweek("trip_start_time").isin([1, 7]))
        # Static-table join.
        .join(sta.select("veh_id", "engine_type", "vehicle_class", "weight_lb"),
              "veh_id", "left")
    )
    return trips


def print_sanity(trips):
    trips.cache()
    print(f"\ntrips produced: {trips.count():,}")

    print("\n--- split distribution (trips) ---")
    trips.groupBy("split").count().orderBy("split").show(truncate=False)

    print("--- trip_fuel_l distribution overall ---")
    trips.selectExpr(
        "min(trip_fuel_l) as min",
        "approx_percentile(trip_fuel_l, 0.5) as median",
        "avg(trip_fuel_l) as mean",
        "approx_percentile(trip_fuel_l, 0.95) as p95",
        "max(trip_fuel_l) as max",
        "sum(case when trip_fuel_l = 0.0 then 1 else 0 end) as zero_label",
        "sum(case when trip_fuel_l is null then 1 else 0 end) as null_label",
    ).show(truncate=False)

    print("--- trip_fuel_l by engine_type (EVs == 0, ICE > 0) ---")
    trips.groupBy("engine_type").agg(
        F.count("*").alias("trips"),
        F.avg("trip_fuel_l").alias("avg_fuel_l"),
        F.expr("approx_percentile(trip_fuel_l, 0.5)").alias("median_fuel_l"),
        F.sum(F.when(F.col("trip_fuel_l") == 0, 1).otherwise(0)).alias("zero_label"),
    ).orderBy("engine_type").show(truncate=False)

    print("--- feature null counts (per column) ---")
    exprs = [F.sum(F.col(c).isNull().cast("int")).alias(c) for c in trips.columns]
    trips.agg(*exprs).show(vertical=True, truncate=False)

    print("--- 5 sample rows ---")
    trips.select("veh_id", "trip", "engine_type", "duration_s", "distance_km",
                 "avg_speed_kmh", "n_stops", "idle_s", "trip_fuel_l", "split") \
         .show(5, truncate=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", help="restrict to one event_month partition (e.g. 2017-11)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print sanity stats, do not write to HDFS")
    ap.add_argument("--out", default=TRIPS_OUT, help="output path (overrides default)")
    args = ap.parse_args()

    spark = SparkSession.builder.appName("ved-ml-build-trips").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    dyn = spark.read.parquet(DYN_PATH)
    if args.month:
        dyn = dyn.filter(F.col("event_month") == args.month)

    dyn = add_split(add_week_idx(add_dt(dyn)))
    sta = spark.read.parquet(STATIC_PATH)

    trips = build_trip_table(dyn, sta)
    print_sanity(trips)

    if args.dry_run:
        print("\n[dry-run] no output written")
    else:
        (trips.write.mode("overwrite")
              .partitionBy("split")
              .parquet(args.out))
        print(f"\nwrote trip table to {args.out}  (partitioned by split)")

    spark.stop()


if __name__ == "__main__":
    main()
