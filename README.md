# VED-SparkML

End-to-end ML pipeline nad **Vehicle Energy Dataset (VED)**. Dva zadatka:

- **Zadatak A** — regresija: predikcija ukupne potrošnje goriva po vožnji (`trip_fuel_l`).
- **Zadatak B** — binarna klasifikacija: predikcija sporog saobraćaja u 60-sekundnom prozoru (`is_slow`).

Spark + HDFS stek za trening (MLlib) i lokalni pandas notebook za analizu rezultata.

**Izvor podataka**: https://github.com/gsoh/VED

Ovaj projekat kreće od **čistih Parquet tabela** koje je proizveo prvi projekat (`VedSparkBatchAnalysis/spark_app/clean.py`) — dinamičku tabelu (OBD događaji) i statičku tabelu (metapodatke vozila).

---

## Statička tabela — `/ved/cleaned/static`

Jedan red po vozilu. Ukupno **384 vozila**. Posle čišćenja: snake_case imena, prazni stringovi postali `null`, `weight_lb` cast u int.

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

**Kolone**
- `veh_id` (int) — ključ za join sa dinamičkom tabelom
- `engine_type` — `ICE` (58%), `HEV` (29%), `PHEV` (11%), `EV` (2%)
- `vehicle_class` — klasa vozila, ~87% null (odbačena iz feature liste)
- `engine_config`, `transmission`, `drive_wheels` — tehničke karakteristike, često null
- `weight_lb` — masa vozila u funtama, imputira se medijanom u modelu

---

## Dinamička tabela — `/ved/cleaned/dynamic`

Jedan red po OBD događaju, ~1 Hz uzorkovanje. Particionisano po `event_month` u HDFS-u. Prikazan je podskup ključnih kolona (originalna tabela ima **26 kolona** posle derived polja).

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

**Preostale kolone u čistoj Parquet tabeli** (ne prikazane iznad zbog širine):
`day_num`, `oat_c` (spoljašnja temperatura),
`fuel_rate_l_h`, `ac_power_w`, `heater_power_w`,
`hv_batt_i_a`, `hv_batt_soc_pct`, `hv_batt_v`,
`fuel_trim_st_b1/b2`, `fuel_trim_lt_b1/b2`,
`trip_start_time`, `event_time`, `event_date`, `hour_of_day`.

**Napomene o podacima i modelima**
- Ključ vožnje je `(veh_id, trip)`. Prikazanih 10 redova su prvih ~11 sekundi vožnje VehId=8 Trip=706.
- `fuel_rate_l_h` je popunjen na ~3 % redova (praktično neupotrebljivo). Zato gorivo za Zadatak A izvodimo iz `maf_g_s` preko stehiometrije:  `fuel_L/h ≈ maf × 0.332`.
- `MAF` je popunjen na **80–99 %** redova motorom opremljenih vozila — otud dolazi label za trening.
- `hv_batt_soc_pct` popunjen samo za HEV/PHEV/EV; nije korišteno kao feature u ovim zadacima.
- Split train/test/holdout po vožnji je deterministički: `holdout` ako je `week_idx % 4 == 3`, inače `test` ako je `hash(veh_id, trip) % 5 == 0`, inače `train`.

---

## Pokretanje

```bash
./start.sh 2                                                           # HDFS + Spark (2 workera)

# Feature engineering
MSYS_NO_PATHCONV=1 ./run.sh /app/ml/build_trip_features.py              # Zadatak A tabela
MSYS_NO_PATHCONV=1 ./run.sh /app/ml/build_window_features.py            # Zadatak B tabela + ref brzine

# Trening (oba modela, oba zadatka)
MSYS_NO_PATHCONV=1 ./run.sh /app/ml/train.py --task trip_fuel    --model both
MSYS_NO_PATHCONV=1 ./run.sh /app/ml/train.py --task slow_traffic --model both

# Ocena na holdout-u + what-if scenario za Zadatak B
MSYS_NO_PATHCONV=1 ./run.sh /app/ml/predict.py --task trip_fuel    --model both
MSYS_NO_PATHCONV=1 ./run.sh /app/ml/predict.py --task slow_traffic --model both
MSYS_NO_PATHCONV=1 ./run.sh /app/ml/scenario.py --model gbt

./stop.sh                                                              # zaustavlja cluster, čuva podatke
```

Analize i grafove pogledati u `notebooks/04_results.ipynb` i interaktivnu mapu u `data/predictions/scenario_map.html`.
