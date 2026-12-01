# Tashkent PM2.5 forecasting

Forecasting hourly PM2.5 in Tashkent 1, 24 and 72 hours ahead, and analysing winter smog.
University AI course mini project (2026). Status: work in progress.

## Research question
Which model forecasts Tashkent's PM2.5 best at 1, 24 and 72 hours ahead, and how does performance change in the cold season (Nov-Mar)?

## Data
- PM2.5: hourly, US Embassy monitor in Tashkent via OpenAQ (location 8881, sensor 25916), 2018-11 to 2025-03.
- Weather: Open-Meteo Historical Weather API.
- Data files are not stored in this repo; the scripts download them (OpenAQ needs a free API key).

## Method
- Cleaning: zeros and isolated spikes set to NaN, gaps up to 6 h interpolated, longer gaps left missing.
- Features: PM2.5 lags and rolling statistics, weather at forecast time, calendar features (Tashkent time).
- Validation: walk-forward by season (Jul-Jun), test seasons 2021/22 to 2024/25, 72 h gap between train and test.
- Models: persistence, climatology, linear regression, random forest, XGBoost (fixed hyperparameters, no tuning).

## Run it
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    copy .env.example .env      (then put your OpenAQ API key into .env)
    python src\find_station.py
    python src\download_pm25.py
    python src\download_weather.py
    python src\check_quality.py
    python src\clean_merge.py
    python src\eda_figures.py
    python src\features.py
    python src\model_compare.py

## Limitations
- Single monitoring station; the OpenAQ record ends in March 2025.
- About 20% of hours are missing, including a gap of roughly 116 days in 2022.
- Possible sensor drift between years.
- Weather is used as observed at forecast time (no weather forecasts).

## Team
- <Name> - <role>

## Credits and AI use
Weather data by Open-Meteo.com (CC BY 4.0). PM2.5 from the U.S. Embassy monitor in Tashkent, distributed via OpenAQ.
Code and analysis design were developed with assistance from Claude (Anthropic); the team ran, checked and understood all results.
