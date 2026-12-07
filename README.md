# A Daily Intercity Tourism Flow Dataset for China (2012–2021)

This repository contains the code used to build a daily intercity tourism flow dataset for China. The dataset covers **339 cities** (prefecture level and above, including Hong Kong and Macau; Laiwu is merged into Jinan) over **3,653 days** (1 January 2012 – 31 December 2021).

The main script is `01_构建逐日旅游流.py`. It produces:

- the daily number of tourists received by each city; and
- daily origin–destination (OD) tourism flows between cities.

All values are in units of 10,000 person-trips.

## Workflow

| Step | Purpose | Method |
|---|---|---|
| **0** | Tourism resource endowment | Each 2023 A-level scenic spot is assigned to the city polygon it falls in. Score = 5×5A + 4×4A + 3×3A + 2×2A + 1×1A. |
| **1** | Annual tourist arrivals | Log-linear OLS: `ln(tourists) ~ ln(1 + scenic score) + province × year FE`, with Duan (1983) smearing correction. This fills missing city-years; official statistics are kept wherever they exist. |
| **2** | Daily fluctuation signal | Baidu Migration inflow is regressed on year × month effects, Spring Festival travel-day effects and calendar variables. This gives each city's calendar fluctuation pattern *g*. For 2020–2021, a COVID-19 shock term is added. |
| **3** | Daily allocation | LightGBM learns daily weights from travel-diary trip counts, using climate, calendar, city attributes and seasonal profiles. Each weight is multiplied by exp(λ·*g*); λ is estimated by multinomial maximum likelihood with a city bootstrap 95% CI. Daily values are then rescaled so that each city-year sums to its annual total. |
| **4** | OD allocation | A LightGBM push–pull–resistance model with 29 features (distance, destination pull, origin push, climate, calendar) and 1:5 negative sampling predicts relative OD intensity. Predictions are rescaled to each destination's daily arrivals from Step 3. |

## Requirements

Python ≥ 3.9 and the following packages:

```bash
pip install pandas numpy scipy statsmodels lightgbm openpyxl
```

## Input data

Put all input files in a `研究数据/` (research data) folder inside the project folder:

| File | Description |
|---|---|
| `城市维表.csv` | 339 study units with administrative codes |
| `国内旅游人数.xlsx` | Annual domestic tourist arrivals from statistical yearbooks and bulletins |
| `全国A级景区数据2025矢量版/` | A-level scenic spot points and city boundary polygons (shapefiles) |
| `Edges_City_By_Departure_Date.csv` | Travel-diary trip records (origin, destination, departure date) |
| `逐日日历_2012-2021.csv` | Daily calendar: holidays and adjusted working days |
| `city_distance_matrix_339.csv` | Great-circle distances between cities |
| `中国城市数据面板数据（2000-2024年）.xlsx` | City socioeconomic panel |
| `城市逐日气候_{year}.csv` | Daily city climate (mean temperature, precipitation) |
| `{year}/{city_code}.csv` | Baidu Migration data, one file per origin city, in folders by year |

## Usage

```bash
python 01_构建逐日旅游流.py
```

All paths are relative. The script can sit in the project folder or any subfolder: it searches upward for the first folder containing `研究数据/`. Results are written to `旅游流结果_迁徙波动/`.

By default (`SKIP_PREDICT_IF_EXISTS = True`), Step 4 prediction is skipped if all annual OD files already exist. Set it to `False` to rebuild the whole dataset, so that every output file stays consistent with the others.

## Outputs

| File | Content |
|---|---|
| `annual_tourism_panel_339x10.csv` | Annual tourist arrivals (339 cities × 10 years) |
| `daily_tourism_panel_339_v2.csv` | Daily tourist arrivals per city |
| `od_tourism_flow_{year}.csv` | Daily OD tourism flows, 2012–2021 (`origin, dest, date, flow_10k`) |
| `city_scenic_A_2023.csv` | A-level scenic spot counts and endowment scores |
| `ols_model_summary.txt` | Step 1 OLS results |
| `migration_fluctuation_lambda.txt` | Estimated λ and its 95% CI |
| `step3_model_metrics.csv`, `step4_model_metrics.csv` | LightGBM training and validation RMSE |
| `od_flow_lgbm_model.txt` | Trained OD model |
| `*_feature_importance.csv` | Feature importance (gain) |

## Notes

- Hong Kong and Macau have no A-level scenic spot ratings and no annual arrival statistics in the source data, so their inbound flows are zero.
- Random seeds are fixed at 42. Multithreaded LightGBM training may still produce very small differences between runs.

## Citation

If you use this code or dataset, please cite:

> *A daily intercity tourism flow dataset for China from 2012 to 2021.* Scientific Data (under review).
