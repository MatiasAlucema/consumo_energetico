# Voltix — Smart Short-Term Energy Predictor

Forecasting pipeline for 48-hour energy consumption prediction using XGBoost, real-time weather data (OpenWeather API), and IoT energy meters (eGauge). Built for a residential installation in Costa Rica.

## Architecture

```
voltix-energy-analytics/
├── config/
│   └── config.yaml          # All configurable parameters
├── src/voltix/
│   ├── data_loader.py        # Phase 1: Load & merge energy + weather data
│   ├── feature_engineering.py # Phase 2-4: Features, preprocessing, splits
│   ├── model.py              # Phase 5-6: XGBoost training & evaluation
│   ├── forecasting.py        # Phase 7: 48h ahead prediction
│   └── gcs_uploader.py       # Phase 8: GCS upload utilities
├── notebooks/
│   └── exploration.ipynb     # Interactive exploration notebook
├── tests/                    # Unit tests
├── main.py                   # CLI entrypoint
├── Makefile                  # Quick commands
└── requirements.txt
```

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/MatiasAlucema/voltix-energy-analytics.git
cd voltix-energy-analytics
pip install -r requirements.txt

# 2. Configure secrets
cp .env.example .env
# Edit .env with your API keys

# 3. Place data files in data/
#    - residencial_2020_2025.csv
#    - residencial_clima_2020_2025.json

# 4. Run pipeline
python main.py train       # Train model (phases 1-6)
python main.py forecast    # 48h forecast (phase 7)
python main.py full        # Complete pipeline
```

## Pipeline Phases

| Phase | Description | Module |
|-------|-------------|--------|
| 1 | Data loading & cleaning | `data_loader.py` |
| 2 | Feature engineering (temporal, lag, rolling, cyclic) | `feature_engineering.py` |
| 3 | Preprocessing (NaN removal, feature matrix) | `feature_engineering.py` |
| 4 | Time-based train/test split (2020-2023 / 2024) | `feature_engineering.py` |
| 5 | XGBoost training with GridSearchCV + TimeSeriesSplit | `model.py` |
| 6 | Monthly evaluation (MAE, RMSE per month) | `model.py` |
| 7 | 48h rolling forecast with live weather | `forecasting.py` |
| 8 | Upload to Google Cloud Storage (Parquet) | `gcs_uploader.py` |

## Tech Stack

- **ML**: XGBoost, scikit-learn
- **Data**: pandas, NumPy, PyArrow
- **APIs**: OpenWeather 3.0, eGauge WebAPI
- **Cloud**: Google Cloud Storage (GCS), BigQuery
- **Viz**: matplotlib, Power BI

## Configuration

All parameters are externalized in `config/config.yaml`. Secrets go in `.env` (never committed).
