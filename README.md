# 🌧️ Nepal Heavy Rainfall Prediction System

A machine-learning-based rainfall prediction system designed to estimate heavy-rainfall probability and expected rainfall across Nepal's seven provinces and three ecological regions: Terai, Hill, and Mountain.

**🚀 Live Demo:** [Nepal Heavy Rainfall Prediction – Streamlit](https://nepal-heavy-rainfall-prediction-5tpm8lakdcsdqmlh469zpn.streamlit.app/)

---

## 📌 Project Overview

The Nepal Heavy Rainfall Prediction System combines weather forecasts from multiple numerical weather prediction models with machine-learning techniques to estimate heavy-rainfall risk.

The application covers 24 predefined geographical locations across Nepal. Users can filter locations by province and ecological region, select forecast dates, view expected rainfall, and explore regional risk through an interactive map.

The system uses a 50 mm daily rainfall threshold to identify potential heavy-rainfall events.

## 🌍 Geographical Coverage

The system covers all seven provinces of Nepal and categorizes locations into three ecological regions.

### Provinces and Locations

| Province | Locations |
|---|---|
| Koshi | Biratnagar, Bhadrapur, Ilam, Taplejung |
| Madhesh | Janakpur, Birgunj, Rajbiraj |
| Bagmati | Kathmandu, Hetauda, Bharatpur, Charikot |
| Gandaki | Pokhara, Kawasoti, Jomsom |
| Lumbini | Butwal, Nepalgunj, Ghorahi, Tansen |
| Karnali | Birendranagar, Jumla, Simikot |
| Sudurpashchim | Dhangadhi, Dipayal, Darchula |

### Ecological Regions

- **Terai:** Lowland geographical regions.
- **Hill:** Hilly geographical regions.
- **Mountain:** High-altitude geographical regions.

Each location is associated with geographical coordinates (latitude and longitude), allowing the application to retrieve location-specific weather forecasts.

## 🤖 Machine Learning Methodology

The project uses two machine-learning models for different prediction tasks.

### 1. Logistic Regression – Classification

Used to estimate the probability of heavy rainfall reaching or exceeding 50 mm per day.

Output:
- Probability of heavy rainfall.
- WATCH, ADVISORY, or WARNING risk classification.

### 2. Ridge Regression – Rainfall Estimation

Used to estimate the expected daily rainfall amount in millimeters.

Output:
- Expected rainfall (mm).

### Prediction Threshold

Heavy rainfall is defined as:

**Daily rainfall ≥ 50 mm**

The application uses the following probability-based alert levels:

| Alert Level | Probability |
|---|---|
| Normal | Below 15% |
| WATCH | 15% or higher |
| ADVISORY | 35% or higher |
| WARNING | 50% or higher |

## 🌦️ Weather Data Sources

The application integrates three numerical weather prediction models through the Open-Meteo API.

| Weather Model | Description |
|---|---|
| ECMWF | European Centre for Medium-Range Weather Forecasts |
| GFS | Global Forecast System |
| ICON | Icosahedral Nonhydrostatic Model |

The application retrieves weather information such as:

- Precipitation
- Temperature
- Relative humidity
- Dew point
- Wind speed
- Convective Available Potential Energy (CAPE)
- Maximum three-hour rainfall

The three weather models provide forecast inputs that are combined to generate an ensemble forecast.

## 📊 Dataset Description

The training dataset is:

`data/multimodel_nepal_rain.csv`

It combines archived weather forecast information with historical rainfall reference data.

### Dataset Components

- Archived ECMWF forecast data.
- Archived GFS forecast data.
- Archived ICON forecast data.
- Historical rainfall reference (`actual_era5_mm`).
- Heavy-rainfall classification (`heavy_rain_50mm`).

### Feature Engineering

The project creates additional features from the original weather data, including:

- Three-model average rainfall.
- Average maximum three-hour rainfall.
- Average dew point.
- Average rainfall across other locations.
- Previous-day rainfall.
- Location-specific rainfall calibration.

### Target Variables

| Variable | Purpose |
|---|---|
| `heavy_rain_50mm` | Classification target |
| `actual_era5_mm` | Rainfall estimation target |

*The exact dataset size, date coverage, and number of heavy-rainfall events are not published here because they should be verified directly from the training dataset.*

## ⚙️ Model Training and Evaluation

The training pipeline follows a chronological evaluation strategy.

1. Load the archived multi-model rainfall dataset.
2. Prepare and engineer weather features.
3. Use records before 2025 for initial model training.
4. Evaluate the models on the 2025 holdout dataset.
5. Calculate classification and regression evaluation metrics.
6. Retrain the final production models using all available records.
7. Save the trained models and supporting metadata.

### Evaluation Metrics

The training script calculates:

- Precision-Recall AUC (PR-AUC)
- ROC-AUC
- Brier Score
- Mean Absolute Error (MAE)
- Precision and Recall

No numerical performance claims are included until verified against the training output.

## ✨ Application Features

- Coverage of seven provinces in Nepal.
- 24 predefined geographical locations.
- Three ecological region categories.
- Province-based location filtering.
- Ecological region filtering.
- Location-specific weather forecasts.
- Four-day forecast outlook.
- Multi-model weather forecast integration.
- Heavy-rainfall probability estimation.
- Expected rainfall estimation in millimeters.
- WATCH, ADVISORY, and WARNING alerts.
- Interactive Nepal regional risk map.
- Province-level risk summaries.
- Comparison of ECMWF, GFS, and ICON forecasts.
- Manual forecast refresh.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine-learning models |
| Streamlit | Web application |
| Open-Meteo API | Weather forecast data |
| Joblib | Model serialization |
| Matplotlib | Data visualization |

## 🏗️ Project Structure

```text
nepal-heavy-rainfall-prediction/
│
├── app.py
│
├── src/
│   ├── nepal_regions.py
│   ├── train_production_model.py
│   └── predict_live.py
│
├── models/
│   └── nepal_heavy_rain_mos.joblib
│
├── data/
│   └── multimodel_nepal_rain.csv
│
├── screenshots/
│
├── requirements.txt
│
├── inspect_app_model.py
│
├── test_live_forecast.py
│
└── README.md
```

*Some training data and model artifacts may need to be obtained or generated separately.*

## 🚀 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/safal010/nepal-heavy-rainfall-prediction.git
```

### 2. Navigate to the project directory

```bash
cd nepal-heavy-rainfall-prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Prepare the training data and model

Place the training dataset at:

```text
data/multimodel_nepal_rain.csv
```

To train and generate the production model:

```bash
python src/train_production_model.py
```

This generates:

```text
models/nepal_heavy_rain_mos.joblib
```

### 7. Run the application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit, usually:

```text
http://localhost:8501
```

## 🔮 Future Improvements

- Integrate additional reliable historical rainfall observations.
- Improve heavy-rainfall probability calibration.
- Expand geographical coverage.
- Improve model performance through further experimentation.
- Compare predictions with observed rainfall measurements.
- Improve the user interface and regional visualization.
- Add more comprehensive model evaluation and monitoring.

## ⚠️ Limitations

- Weather forecasts may differ from actual observed rainfall.
- Model predictions are subject to uncertainty.
- Historical rainfall reference data may not perfectly represent local rain-gauge observations.
- Heavy-rainfall events may be relatively uncommon in the training dataset.
- Prediction probabilities are estimates, not guarantees.

This project is an educational and research prototype, not an official meteorological warning system. Always consult official weather forecasts and warnings for safety-related decisions.

## 👨‍💻 Author

**Safal K.C.**

BCSIT Undergraduate | Aspiring Software Developer | AI/ML Enthusiast

- GitHub: [safal010](https://github.com/safal010)
- Portfolio: [My Portfolio](https://my-portfolio-xi-three-80.vercel.app/)

---

⭐ If you find this project interesting, consider giving the repository a star!
