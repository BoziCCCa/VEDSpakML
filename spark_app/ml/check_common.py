"""Apply the common transformations on one month partition and print sanity
stats. Writes nothing. Used to validate dt / week_idx / split before the
full feature tables get built.

Usage:
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/check_common.py          # 2017-11
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/check_common.py 2018-03
"""
import sys
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from common import add_dt, add_week_idx, add_split, DT_CAP_S

MONTH = sys.argv[1] if len(sys.argv) > 1 else "2017-11"
DYN_PATH = "hdfs://namenode:9000/ved/cleaned/dynamic"

spark = SparkSession.builder.appName(f"ved-ml-check-common-{MONTH}").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

dyn = (
    spark.read.parquet(DYN_PATH)
         .filter(F.col("event_month") == MONTH)
)
dyn = add_split(add_week_idx(add_dt(dyn)))
dyn.cache()

n_rows  = dyn.count()
n_trips = dyn.select("veh_id", "trip").distinct().count()

# Header
print("=" * 60)
print(f"MONTH            {MONTH}")
print(f"rows             {n_rows:,}")
print(f"unique trips     {n_trips:,}")
print(f"dt cap           {DT_CAP_S} s")

# Split sizes
print()
print("--- split distribution (rows + trips) ---")
(dyn.groupBy("split")
    .agg(F.count("*").alias("rows"),
         F.countDistinct("veh_id", "trip").alias("trips"))
    .orderBy("split")
    .show(truncate=False))

# dt_s stats
print("--- dt_s stats ---")
row = dyn.selectExpr(
    "count(*) as n",
    "sum(case when dt_s = 0.0 then 1 else 0 end) as zero",
    "sum(case when dt_s = cast({cap} as double) then 1 else 0 end) as capped".format(cap=DT_CAP_S),
    "approx_percentile(dt_s, array(0.5, 0.9, 0.99)) as pcts",
).collect()[0]
print(f"  rows   {row['n']:,}")
print(f"  zero   {row['zero']:,}  ({row['zero']/row['n']:.2%})  (first event of each trip)")
print(f"  capped {row['capped']:,}  ({row['capped']/row['n']:.2%})")
print(f"  p50/p90/p99 = {row['pcts']}")

# Week coverage
print()
print("--- week_idx coverage in this month ---")
dyn.agg(
    F.min("week_idx").alias("min"),
    F.max("week_idx").alias("max"),
    F.countDistinct("week_idx").alias("distinct"),
).show()

# Sample rows
print("--- 5 sample rows with the new columns ---")
dyn.select("veh_id", "trip", "event_time", "trip_start_time",
           "dt_s", "week_idx", "split").show(5, truncate=False)

spark.stop()
