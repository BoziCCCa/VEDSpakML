"""Print schema + 5 rows for the cleaned dynamic and static tables.

Usage:
    MSYS_NO_PATHCONV=1 ./run.sh /app/ml/inspect_schema.py
"""
from pyspark.sql import SparkSession

DYN_PATH    = "hdfs://namenode:9000/ved/cleaned/dynamic"
STATIC_PATH = "hdfs://namenode:9000/ved/cleaned/static"

spark = SparkSession.builder.appName("ved-ml-inspect-schema").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

print("=" * 60)
print("DYNAMIC   ", DYN_PATH)
print("=" * 60)
dyn = spark.read.parquet(DYN_PATH)
dyn.printSchema()
# One month partition keeps this cheap.
dyn.filter("event_month = '2017-11'").show(5, truncate=False)

print("=" * 60)
print("STATIC    ", STATIC_PATH)
print("=" * 60)
sta = spark.read.parquet(STATIC_PATH)
sta.printSchema()
print("rows:", sta.count())
sta.show(5, truncate=False)

spark.stop()
