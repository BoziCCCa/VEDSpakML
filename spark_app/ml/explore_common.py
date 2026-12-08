"""Compute summary aggregates of the common transformations across all months
and write them as single-file CSVs to /ved/ml/analysis/.

Everything the analysis notebook reads is derived here, so the notebook only
needs pandas (no PySpark, no cluster).

Outputs (each is a HDFS directory with a single part-*.csv):
  splits_overall   split -> rows, trips, vehicles
  weeks            week_idx x split -> rows, trips, week_start
  dt_bins          dt_bin x split -> count
  veh_stats        veh_id -> trips, rows, median_dt, zero_frac + static join
  engine_split     engine_type x split -> trip count

Usage:
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/explore_common.py
"""
from pyspark.sql import SparkSession, DataFrame
from pyspark.sql import functions as F

from common import add_dt, add_week_idx, add_split

DYN_PATH    = "hdfs://namenode:9000/ved/cleaned/dynamic"
STATIC_PATH = "hdfs://namenode:9000/ved/cleaned/static"
OUT_PREFIX  = "hdfs://namenode:9000/ved/ml/analysis"


def save_csv(df: DataFrame, name: str) -> None:
    (df.coalesce(1)
       .write.mode("overwrite")
       .option("header", "true")
       .csv(f"{OUT_PREFIX}/{name}"))


spark = SparkSession.builder.appName("ved-ml-explore-common").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

dyn = spark.read.parquet(DYN_PATH)
sta = spark.read.parquet(STATIC_PATH)
dyn = add_split(add_week_idx(add_dt(dyn)))
dyn.cache()

# Overall split sizes.
splits_overall = (
    dyn.groupBy("split")
       .agg(F.count("*").alias("rows"),
            F.countDistinct("veh_id", "trip").alias("trips"),
            F.countDistinct("veh_id").alias("vehicles"))
       .orderBy("split")
)
save_csv(splits_overall, "splits_overall")

# Weeks timeline.
weeks = (
    dyn.groupBy("week_idx", "split")
       .agg(F.count("*").alias("rows"),
            F.countDistinct("veh_id", "trip").alias("trips"),
            F.min("event_date").alias("week_start"))
       .orderBy("week_idx")
)
save_csv(weeks, "weeks")

# dt_s distribution, bucketed, per split.
dt_bins = (
    dyn.withColumn("dt_bin",
        F.when(F.col("dt_s") == 0.0, "0 (first event)")
         .when(F.col("dt_s") <  0.1, "(0, 0.1)")
         .when(F.col("dt_s") <  0.5, "[0.1, 0.5)")
         .when(F.col("dt_s") <  1.0, "[0.5, 1)")
         .when(F.col("dt_s") <  2.0, "[1, 2)")
         .when(F.col("dt_s") <  5.0, "[2, 5)")
         .otherwise("5 (capped)"))
       .groupBy("dt_bin", "split")
       .agg(F.count("*").alias("count"))
       .orderBy("dt_bin", "split")
)
save_csv(dt_bins, "dt_bins")

# Per-vehicle characteristics, joined with the static table.
veh_stats = (
    dyn.groupBy("veh_id")
       .agg(F.countDistinct("trip").alias("trips"),
            F.count("*").alias("rows"),
            F.expr("approx_percentile(dt_s, 0.5)").alias("median_dt"),
            (F.sum(F.when(F.col("dt_s") == 0, 1).otherwise(0)) / F.count("*"))
                .alias("zero_frac"),
            (F.sum(F.when(F.col("dt_s") == 5.0, 1).otherwise(0)) / F.count("*"))
                .alias("capped_frac"))
       .join(sta.select("veh_id", "engine_type", "vehicle_class", "weight_lb"),
             "veh_id", "left")
       .orderBy("veh_id")
)
save_csv(veh_stats, "veh_stats")

# engine_type x split cross-tab at trip grain.
trip_grain = (
    dyn.select("veh_id", "trip", "split").distinct()
       .join(sta.select("veh_id", "engine_type"), "veh_id", "left")
)
engine_split = (
    trip_grain.groupBy("engine_type", "split")
              .agg(F.count("*").alias("trips"))
              .orderBy("engine_type", "split")
)
save_csv(engine_split, "engine_split")

print("DONE - wrote 5 CSV directories under", OUT_PREFIX)
spark.stop()
