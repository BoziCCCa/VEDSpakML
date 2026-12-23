# VED-SparkML

End-to-end ML pipeline over the **Vehicle Energy Dataset (VED)**. Two tasks:

- **Task A** — regression: predict total trip fuel consumption (`trip_fuel_l`).
- **Task B** — binary classification: predict slow traffic in a 60-second window (`is_slow`).

Spark + HDFS stack for training (MLlib) and a local pandas notebook for result analysis.

**Data source**: https://github.com/gsoh/VED

This project starts from the **cleaned Parquet tables** produced by the first project (`VedSparkBatchAnalysis/spark_app/clean.py`) — the dynamic table (OBD events) and the static table (vehicle metadata).

---

## Static table — `/ved/cleaned/static`

One row per vehicle. **384 vehicles** total. After cleaning: snake_case names, empty strings become `null`, `weight_lb` cast to int.

| veh_id | engine_type | vehicle_class | engine_config        | transmission    | drive_wheels | weight_lb |
|-------:|-------------|---------------|----------------------|-----------------|--------------|----------:|
| 2      | ICE         | Car           | 4-FI 2.0L T/C        | null            | null         | 3500      |
| 5      | HEV         | Car           | 4-GAS/ELECTRIC 2.0L  | null            | null         | 3500      |
| 7      | ICE         | SUV           | 6-FI 3.6L            | AUTOMATIC       | null         | 4500      |
| 8      | ICE         | Car           | 4-FI 1.5L            | 5-SP MANUAL     | null         | 2500      |
| 9      | PHEV        | Car           | 4-GAS/ELECTRIC 1.4L  | null            | FWD          | 4000      |
| 12     | ICE         | Car           | 4-FI 1.8L            | null            | null         | 2500      |
| 108    | ICE         | null          | 8-4V/FI 6.0L         | 6-SP AUTOMATIC  | null         | 6000      |
| 110    | ICE         | null          | 6-FI 3.6L            | null            | null         | 4500      |
| 115    | HEV         | null          | 4-GAS/ELECTRIC 2.5L  | null            | null         | 3500      |
| 119    | ICE         | null          | 8-DSL 6.7L T/C       | null            | null         | 6500      |

**Columns**
- `veh_id` (int) — join key to the dynamic table
- `engine_type` — `ICE` (58%), `HEV` (29%), `PHEV` (11%), `EV` (2%)
- `vehicle_class` — vehicle class, ~87% null (dropped from the feature list)
- `engine_config`, `transmission`, `drive_wheels` — technical attributes, often null
- `weight_lb` — vehicle mass in pounds, median-imputed in the model

---

## Dynamic table — `/ved/cleaned/dynamic`

One row per OBD event, ~1 Hz sampling. Partitioned by `event_month` in HDFS. A subset of key columns is shown (the full table has **26 columns** after derived fields).

| veh_id | trip | ts_ms  | lat        | lon         | speed_kmh | maf_g_s | engine_rpm | abs_load_pct | event_month |
|-------:|-----:|-------:|-----------:|------------:|----------:|--------:|-----------:|-------------:|-------------|
| 8      | 706  | 0      | 42.27756   | -83.69875   | 40.0      | 22.13   | 2285       | 49.02        | 2017-11     |
| 8      | 706  | 200    | 42.27756   | -83.69875   | 40.0      | 22.13   | 2285       | 67.45        | 2017-11     |
| 8      | 706  | 1100   | 42.27756   | -83.69875   | 45.0      | 22.13   | 2285       | 67.45        | 2017-11     |
| 8      | 706  | 2100   | 42.27756   | -83.69875   | 47.0      | 6.15    | 2744       | 67.45        | 2017-11     |
| 8      | 706  | 4200   | 42.27756   | -83.69875   | 48.0      | 21.44   | 1982       | 67.45        | 2017-11     |
| 8      | 706  | 5200   | 42.27826   | -83.69880   | 52.0      | 21.44   | 1982       | 78.04        | 2017-11     |
| 8      | 706  | 6300   | 42.27826   | -83.69880   | 55.0      | 26.51   | 2230       | 78.04        | 2017-11     |
| 8      | 706  | 7400   | 42.27826   | -83.69880   | 59.0      | 26.51   | 2230       | 78.04        | 2017-11     |
| 8      | 706  | 8400   | 42.27826   | -83.69880   | 59.0      | 11.66   | 2297       | 78.04        | 2017-11     |
| 8      | 706  | 10600  | 42.27901   | -83.69890   | 60.0      | 13.39   | 1841       | 49.02        | 2017-11     |

**Remaining columns in the cleaned Parquet table** (not shown above for width):
`day_num`, `oat_c` (outside air temperature),
`fuel_rate_l_h`, `ac_power_w`, `heater_power_w`,
`hv_batt_i_a`, `hv_batt_soc_pct`, `hv_batt_v`,
`fuel_trim_st_b1/b2`, `fuel_trim_lt_b1/b2`,
`trip_start_time`, `event_time`, `event_date`, `hour_of_day`.

**Notes on the data and models**
- The trip key is `(veh_id, trip)`. The 10 rows shown are the first ~11 seconds of VehId=8 Trip=706.
- `fuel_rate_l_h` is filled on ~3 % of rows (practically unusable). For Task A we therefore derive fuel from `maf_g_s` via stoichiometry:  `fuel_L/h ≈ maf × 0.332`.
- `MAF` is filled on **80–99 %** of rows for engine-equipped vehicles — that's where the training label comes from.
- `hv_batt_soc_pct` is populated only for HEV/PHEV/EV; it is not used as a feature in these tasks.
- Train/test/holdout split by trip is deterministic: `holdout` if `week_idx % 4 == 3`, otherwise `test` if `hash(veh_id, trip) % 5 == 0`, otherwise `train`.

---

## Running

```bash
./start.sh 2                                                           # HDFS + Spark (2 workers)

# Feature engineering
MSYS_NO_PATHCONV=1 ./run.sh /app/ml/build_trip_features.py              # Task A table
MSYS_NO_PATHCONV=1 ./run.sh /app/ml/build_window_features.py            # Task B table + speed reference

# Training (both models, both tasks)
MSYS_NO_PATHCONV=1 ./run.sh /app/ml/train.py --task trip_fuel    --model both
MSYS_NO_PATHCONV=1 ./run.sh /app/ml/train.py --task slow_traffic --model both

# Holdout evaluation + what-if scenario for Task B
MSYS_NO_PATHCONV=1 ./run.sh /app/ml/predict.py --task trip_fuel    --model both
MSYS_NO_PATHCONV=1 ./run.sh /app/ml/predict.py --task slow_traffic --model both
MSYS_NO_PATHCONV=1 ./run.sh /app/ml/scenario.py --model gbt

./stop.sh                                                              # stops the cluster, keeps the data
```

Analysis and charts in `notebooks/04_results.ipynb`, interactive map in `data/predictions/scenario_map.html`.
