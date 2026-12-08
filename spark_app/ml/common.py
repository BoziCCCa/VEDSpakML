"""Shared transformations for the feature-building scripts.

Three helpers used by both the trip-level and window-level feature tables:
  add_dt         per-event seconds delta within a trip, capped
  add_week_idx   absolute week number of the trip's first event
  add_split      deterministic train/test/holdout assignment per trip

The split expression is purely a function of (veh_id, trip, trip_start_time),
so applying it at the event grain and at the window grain assigns the same
trip to the same bucket with no join.
"""
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Any fixed Monday works; only the modulo matters.
_EPOCH_MONDAY = "1970-01-05"

DT_CAP_S = 5.0


def add_dt(df: DataFrame, cap_s: float = DT_CAP_S) -> DataFrame:
    """Seconds between consecutive events within a trip, capped.
    First event of each trip gets dt_s = 0."""
    # Cast timestamp -> double keeps sub-second precision; long would truncate.
    w = Window.partitionBy("veh_id", "trip").orderBy("event_time")
    raw = F.col("event_time").cast("double") - F.lag("event_time").over(w).cast("double")
    return df.withColumn(
        "dt_s",
        F.when(raw.isNull(), F.lit(0.0))
         .when(raw < 0, F.lit(0.0))
         .when(raw > cap_s, F.lit(cap_s))
         .otherwise(raw),
    )


def add_week_idx(df: DataFrame) -> DataFrame:
    """Absolute week number of the trip's first event. Uses trip_start_time
    directly so no window function is needed."""
    return df.withColumn(
        "week_idx",
        F.floor(
            F.datediff(F.col("trip_start_time").cast("date"),
                       F.lit(_EPOCH_MONDAY).cast("date")) / 7
        ).cast("int"),
    )


def add_split(df: DataFrame) -> DataFrame:
    """Train / test / holdout label, deterministic per (veh_id, trip).

    - holdout : week_idx % 4 == 3           (every 4th week, time-separated)
    - test    : hash(veh_id, trip) % 5 == 0 (~20% of remaining trips)
    - train   : otherwise
    """
    split = (
        F.when(F.col("week_idx") % 4 == 3, F.lit("holdout"))
         .when(F.abs(F.hash("veh_id", "trip")) % 5 == 0, F.lit("test"))
         .otherwise(F.lit("train"))
    )
    return df.withColumn("split", split)
