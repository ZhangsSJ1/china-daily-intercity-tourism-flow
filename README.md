[README.md](https://github.com/user-attachments/files/36075454/README.md)
# A Daily Intercity Tourism Flow Dataset for China (2012–2021)

This repository contains the code used to build a daily intercity tourism flow dataset for mainland China.

- **Spatial coverage:** all 337 prefecture-level and higher cities in mainland China.
  - 4 municipalities directly under the central government;
  - 333 prefecture-level divisions: 293 prefecture-level cities, 30 autonomous prefectures, 7 prefectures and 3 leagues.
  - Laiwu is merged into Jinan. Hong Kong, Macao and Taiwan are not included.
- **Temporal coverage:** 3,653 days, from 1 January 2012 to 31 December 2021.
- **Output:** estimated daily tourist arrivals for each city, and estimated daily tourism flows for all 113,232 directed city pairs (337 × 336). All values are in units of 10,000 person-trips.

The dataset is available on Figshare: https://doi.org/10.6084/m9.figshare.33459775

## Workflow

The whole pipeline is in one script, `构建旅游流.py`.

| Step | Purpose | Method |
|---|---|---|
| 0 | Tourism resource endowment | Each 2023 A-rated tourist attraction is assigned to the city it falls in. Endowment score = 5×5A + 4×4A + 3×3A + 2×2A + 1×1A. |
| 1 | Annual tourist arrivals | Log-linear OLS: `ln(arrivals) ~ ln(1 + endowment score) + province × year fixed effects`, with Duan (1983) smearing correction. Used to fill missing city-years; official statistics are kept wherever available. |
| 2 | Daily fluctuation signal | Daily AMap migration inflow is regressed on year × month effects, Spring Festival travel-day effects and calendar variables, giving each city's calendar fluctuation pattern *g*. For 2020–2021, a COVID-19 deviation term is added. |
| 3 | Daily arrivals per city | LightGBM learns relative daily intensity from travel-blog arrival counts, using climate, calendar, city attributes and seasonal profiles. Each intensity is multiplied by exp(λ·*g*); λ is estimated by multinomial maximum likelihood with a city bootstrap 95% CI. Daily values are then rescaled so that each city-year sums to its annual total. |
| 4 | Intercity OD flows | A LightGBM push–pull–impedance model with 29 predictors and 1:5 negative sampling predicts the relative strength of each OD link. Each destination's daily arrivals from Step 3 are allocated to origin cities in proportion to these strengths. |

## Requirements

Python ≥ 3.9 and the following packages:

```bash
pip install pandas numpy scipy statsmodels lightgbm openpyxl
```

## Input data

Put the input files in a `研究数据/` (research data) folder inside the project folder.

| File or folder | Description | Source |
|---|---|---|
| `Edges_City_By_Departure_Date.csv` | City-level travel-blog trips (origin, destination, departure date) | Zheng et al., derived from Qunar.com travel blogs ([Figshare](https://figshare.com/articles/dataset/A_dataset_of_tourist_mobility_networks_across_China_derived_from_online_travel_blogs/30184726)) |
| `国内旅游人数.xlsx` | Annual domestic tourist arrivals by city | Compiled from provincial statistical yearbooks ([CSDN](https://blog.csdn.net/PPdata_Academy/article/details/152120707)) |
| `中国城市数据面板数据（2000-2024年）.xlsx` | City socioeconomic panel: GDP, tertiary sector, registered population, GDP per capita | China City Statistical Yearbook ([Sydatalab](https://www.sydatalab.cn/content/7baab134-55c3-49df-ad5d-e3b3377593f4/)) |
| `全国A级景区数据2023矢量版/` | A-rated tourist attraction points and city boundary polygons (shapefiles) | 2023 national A-rated attraction dataset ([CSDN](https://blog.csdn.net/weixin_63042008/article/details/130662768)) |
| `{year}/{city_code}.csv` | AMap migration index, one file per origin city, in folders by year | [CSDN](https://blog.csdn.net/2301_78627004/article/details/161773563) |
| `城市逐日气候_{year}.csv` | Daily city mean temperature and precipitation | ERA5-Land, aggregated to city boundaries in Google Earth Engine |
| `逐日日历_2012-2021.csv` | Daily calendar: weekends, public holidays, adjusted working days | Holiday arrangements issued by the General Office of the State Council |
| `城市维表.csv` | City names, administrative codes and types | — |
| `city_distance_matrix_339.csv` | Great-circle distances between cities | — |

The city table and the distance matrix also contain Hong Kong and Macao. The script drops them when it reads the files.

## Usage

```bash
python 构建旅游流.py
```

All paths are relative. The script can be placed in the project folder or any of its subfolders: it searches upward for the first folder that contains `研究数据/`. Results are written to `旅游流结果_337城市/` in the project folder.

`SKIP_PREDICT_IF_EXISTS = False` (the default) rebuilds the whole dataset on every run, so that all output files stay consistent with each other. Step 4 is the slowest part, writing about 41 million rows per year.

Random seeds are fixed at 42. Multithreaded LightGBM training may still produce very small differences between runs.

## Outputs

| File | Content |
|---|---|
| `od_tourism_flow_{year}.csv` | Daily OD tourism flows for each year from 2012 to 2021 |
| `daily_tourism_panel.csv` | Daily tourist arrivals per city |
| `annual_tourism_panel.csv` | Annual tourist arrivals per city: official value, model estimate and final value used |
| `city_scenic_A_2023.csv` | A-rated attraction counts and endowment score per city |
| `ols_model_summary.txt` | Step 1 regression results |
| `mig_city_inflow_daily.csv` | Daily AMap migration inflow per city |
| `migration_fluctuation_lambda.txt` | Estimated λ and its 95% CI |
| `step3_model_metrics.csv`, `step4_model_metrics.csv` | Training and validation RMSE of the two LightGBM models |
| `step3_feature_importance.csv`, `od_flow_feature_importance.csv` | Feature importance (gain) |
| `od_flow_lgbm_model.txt` | Trained OD model |

### OD file format

| Field | Description |
|---|---|
| `origin` | Origin city (Chinese name) |
| `dest` | Destination city (Chinese name) |
| `date` | Date (YYYY-MM-DD) |
| `flow_10k` | Estimated tourism flow, in 10,000 person-trips |

The files released on Figshare also include `origin_EN` and `dest_EN`, the English city names, placed after `date`.

## Notes on use

- **Estimates, not observations.** The flows are model-based estimates, not observed counts.
- **Domestic tourism only.** The dataset describes domestic tourism within mainland China. Only trips between the 337 study cities are used.
- **Absolute magnitudes.** City reception statistics count one multi-destination trip once at each city visited. Summed flows are therefore larger than the national number of domestic trips. For network structure, spatial linkages and temporal patterns, relative strengths or shares are recommended.
- **Daily timing.** Each trip in the travel blogs is indexed by its departure date. Some movements in multi-destination trips may therefore be assigned to dates slightly earlier than when they actually happened.

## Citation

If you use this code or dataset, please cite:

> Zhang, B. & Zhao, P. A daily intercity tourism flow dataset for China from 2012 to 2021. *Scientific Data* (under review).
>
> Dataset: https://doi.org/10.6084/m9.figshare.33459775
