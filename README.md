# Predicting dirty-air days in Tashkent

Forecasting the amount of tiny dust and smoke particles (PM2.5) in Tashkent's air 1 hour, 1 day and 3 days ahead, and testing whether the forecasts can warn about very bad hours.

University AI course mini project (2026). Built with Python, pandas, scikit-learn and XGBoost.

## In plain words
- **PM2.5** means dust and smoke particles much thinner than a human hair. They can get deep into the lungs. The number is micrograms per cubic meter of air (µg/m³): a bigger number means dirtier air.
- In our data, Tashkent's average is **66 µg/m³ in December** and **21 µg/m³ in May**. The World Health Organization suggests a daily average below 15.
- We trained five forecasting methods on hourly data from a U.S. Embassy air sensor (2018-2025) plus weather, and tested them on four winters they had never seen.

## Key results
Average miss (MAE, µg/m³; smaller is better), all test hours:

| Method | 1 h ahead | 24 h ahead | 72 h ahead |
|---|---|---|---|
| Same as now (persistence) | **7.8** | 19.6 | 24.0 |
| Seasonal average (climatology) | 21.3 | 21.7 | 22.5 |
| Linear regression | 7.9 | **17.5** | **20.6** |
| Random forest | **7.8** | 17.6 | 21.3 |
| XGBoost | 8.1 | 18.4 | 22.0 |

- Winter air is about 3 times dirtier than spring.
- **Tomorrow (24 h):** linear regression and random forest miss about 11% less than "same as now" and about 19% less than the seasonal average. The gain holds in all four test winters, and block-bootstrap 95% ranges exclude zero.
- **1 hour ahead:** nothing beats "same as now". **3 days ahead in winter:** no significant gain over the seasonal average.
- XGBoost with fixed, untuned settings did not beat the simple linear formula.
- **Warnings:** the forecasts are well calibrated, but catching about 80% of very bad hours (PM2.5 above 100, our own threshold) means roughly 4 in 5 alarms are false.

![Monthly average PM2.5 by year and month](reports/fig1_year_month.png)
*Winter months are usually much dirtier than spring.*

![Average miss of each method](reports/fig4_model_comparison.png)
*Shorter bar is better. Left: all hours. Right: winter only.*

![Alert trade-off for hours above 100](reports/fig8_alert_tradeoff.png)
*Further right: more bad hours caught. Higher up: more alarms are real.*

More figures: [hour of day](reports/fig2_hourly_profile.png), [temperature](reports/fig3_temperature.png), [smog episode](reports/fig5_episode_forecast.png), [which inputs matter](reports/fig6_group_importance.png), [calibration](reports/fig7_calibration.png). Result tables are in `reports/*.csv`.

## Data
- **Air data:** hourly PM2.5 from the U.S. Embassy monitor in Tashkent via OpenAQ (location 8881, sensor 25916), 27 Nov 2018 to 4 Mar 2025. 80% of hours have a reading.
- **Weather:** hourly temperature, humidity, pressure, wind, rain and cloud cover from the Open-Meteo Historical Weather API.
- Data files are not stored in this repository. The scripts download them (OpenAQ needs a free API key).

## Method
- **Cleaning:** zero readings and isolated spikes set to missing; gaps up to 6 hours interpolated; longer gaps left empty.
- **Inputs:** 34 features known at forecast time (recent pollution, weather, hour, season, weekend).
- **Validation:** walk-forward by season (July-June). For each test winter 2021/22 to 2024/25, models learn only from earlier data, with a 72-hour gap.
- **Methods:** persistence, seasonal average, linear regression, random forest, XGBoost (fixed settings, no tuning).
- **Scoring:** MAE and RMSE; weekly block bootstrap for 95% ranges; permutation importance by feature group; precision and recall for alerts.

## Repository structure
| Script (src/) | What it does |
|---|---|
| find_station.py | Lists OpenAQ stations around Tashkent |
| download_pm25.py | Downloads hourly PM2.5, month by month |
| download_weather.py | Downloads hourly weather |
| check_quality.py | Gap, zero and spike report |
| clean_merge.py | Cleaning rules and merge into one table |
| eda_figures.py | Figures 1-3 |
| splits.py | Walk-forward season splits |
| features.py | Builds 34 features and targets, with leakage checks |
| model_compare.py | Trains and tests the five methods |
| bootstrap_ci.py | Block-bootstrap confidence ranges |
| step7_analysis.py | Figures 4-5 and group importance |
| replot_fig6.py | Redraws Figure 6 |
| make_tables.py | Result tables (table1, table2) |
| peak_analysis.py | Errors at high pollution, exceedance table |
| diagnostics.py | Calibration and low-value checks |
| alert_analysis.py | Figures 7-8 and alert-threshold table |

## Run it
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    copy .env.example .env      (then put your OpenAQ API key into .env)
    python src\download_pm25.py
    python src\download_weather.py
    python src\clean_merge.py
    python src\eda_figures.py
    python src\features.py
    python src\model_compare.py
    python src\bootstrap_ci.py
    python src\step7_analysis.py
    python src\replot_fig6.py
    python src\make_tables.py
    python src\peak_analysis.py
    python src\diagnostics.py
    python src\alert_analysis.py

## Limitations
- One air sensor, and its data ends in March 2025.
- About 20% of hours are missing, including about 116 days in 2022.
- Summer levels differ between years; we could not tell real change from sensor drift.
- Weather inputs are observed values, not weather forecasts.
- Alert results have no confidence ranges, and the 100 µg/m³ line is our own choice.

## Team
- Yusufjon Tolibjonov  
- Abdurahmonjon Abdullajonov
- Abduqodirxon Qosimjonov
- Abduazim Abduvohidov

## Credits and AI use
Weather data by Open-Meteo.com (CC BY 4.0). PM2.5 from the U.S. Embassy monitor in Tashkent, distributed via OpenAQ. Code and analysis design were developed with assistance from Claude (Anthropic); the team ran, checked and understood all results.
