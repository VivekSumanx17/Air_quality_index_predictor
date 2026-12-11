# Air Quality Index (AQI) Prediction System

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Machine%20Learning-orange)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Regression-green)

## Overview

A machine learning-based Air Quality Index (AQI) prediction system designed to estimate air pollution levels using atmospheric pollutant concentrations and historical air quality data.

The system uses an XGBoost regression model combined with data preprocessing, time-series feature engineering, and statistical analysis to estimate AQI values.

An interactive Streamlit dashboard allows users to enter pollutant concentrations, generate AQI estimates, understand pollution categories, and view general health advisories.

The project demonstrates an end-to-end machine learning workflow, from raw data preprocessing to model training and cloud deployment.

## Live Demo

[Launch Air Quality Index Predictor](https://airqualityindexpredictor-kwange4watd2ktsthevfz4.streamlit.app/)

## Problem Statement

Air pollution is a major environmental challenge affecting public health, quality of life, and urban development.

Understanding air quality levels is important for:

- Monitoring environmental pollution.
- Understanding potential health risks.
- Planning outdoor activities.
- Supporting environmental research.
- Analyzing pollution trends.

Traditional air quality monitoring depends on specialized monitoring stations and pollutant measurements.

This project explores how machine learning can estimate AQI values using historical air quality data and pollutant concentrations.

## Proposed Solution

The proposed system processes historical air pollution data, generates relevant statistical and temporal features, and trains an XGBoost regression model to predict AQI values.

The trained model is integrated into an interactive Streamlit application that provides numerical AQI estimates, pollution categories, and general health recommendations.

A simplified calculation mechanism is also available when machine learning prediction is unavailable.

## Key Features

### Data Preprocessing

- Historical air quality dataset processing.
- City-specific data filtering.
- Missing value handling.
- Forward and backward filling.
- Median-based missing value replacement.
- Statistical outlier removal.
- Dataset summary statistics.

### Feature Engineering

- Date and time-based features.
- Seasonal pattern representation.
- Historical pollutant lag features.
- Rolling averages and standard deviations.
- Pollutant interaction features.
- Cyclical encoding of temporal information.
- Chronological dataset splitting.

### Machine Learning

- XGBoost regression model.
- Experimental XGBoost classification implementation.
- Early stopping during model training.
- Model performance evaluation.
- Feature importance analysis.
- Model serialization using Joblib.
- Experimental 24-hour prediction functionality.

### Interactive Dashboard

- Manual pollutant concentration input.
- AQI estimation.
- Color-coded pollution categories.
- General health advisories.
- Example pollution scenarios.
- Model availability indicators.
- Simplified AQI calculation fallback.
- Interactive Streamlit interface.

## Technology Stack

| Technology | Purpose |
|------------|---------|
| Python | Core programming language |
| XGBoost | Machine learning regression and classification |
| Scikit-Learn | Model evaluation |
| Pandas | Data processing and manipulation |
| NumPy | Numerical computations |
| SciPy | Scientific computing |
| Matplotlib | Data visualization |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| Git & GitHub | Version control |
| Streamlit Community Cloud | Application deployment |

## System Architecture

```mermaid
flowchart TD
    A[Historical Air Quality Dataset] --> B[Data Preprocessing]
    B --> C[City Filtering]
    C --> D[Missing Value and Outlier Handling]
    D --> E[Feature Engineering]
    E --> F[Chronological Dataset Splitting]
    F --> G[XGBoost Regression Model]
    G --> H[Model Evaluation]
    H --> I[Saved Model and Metadata]
    J[User Pollutant Inputs] --> K[Streamlit Dashboard]
    I --> K
    K --> L{ML Prediction Available?}
    L -->|Yes| M[Model-Based AQI Estimate]
    L -->|No| N[Simplified AQI Calculation]
    M --> O[AQI Category]
    N --> O
    O --> P[Result and Health Advisory]
```

## Dataset

The project uses historical city-level air quality data containing atmospheric pollutant measurements and recorded AQI values.

The preprocessing pipeline is configured to process data for Delhi by default.

### Dataset Attributes

| Attribute | Description |
|-----------|-------------|
| City | City associated with the observation |
| Date | Date of air quality measurement |
| PM2.5 | Fine particulate matter |
| PM10 | Coarse particulate matter |
| NO2 | Nitrogen dioxide |
| CO | Carbon monoxide |
| SO2 | Sulfur dioxide |
| O3 | Ground-level ozone |
| AQI | Recorded Air Quality Index |
| AQI_Bucket | Air quality category |

Historical pollutant measurements are processed to create suitable input features for machine learning.

## Input Parameters

The Streamlit application accepts six major air pollutant concentrations.

| Pollutant | Description | Input Unit |
|-----------|-------------|------------|
| PM2.5 | Particles with diameter up to 2.5 micrometers | µg/m³ |
| PM10 | Particles with diameter up to 10 micrometers | µg/m³ |
| NO2 | Nitrogen dioxide | µg/m³ |
| CO | Carbon monoxide | mg/m³ |
| SO2 | Sulfur dioxide | µg/m³ |
| O3 | Ground-level ozone | µg/m³ |

The application processes these values to estimate the Air Quality Index.

## Feature Engineering

Feature engineering is used to capture historical pollution behavior, temporal patterns, and relationships between pollutants.

### 1. Temporal Features

- Month.
- Day of the week.
- Weekend indicator.
- Date-derived features.
- Cyclical encoding using sine and cosine transformations.

Cyclical encoding helps represent repeating seasonal and weekly patterns.

### 2. Lag Features

Historical pollutant values are incorporated using the following lag periods:

```text
1, 2, 3, 7, and 14 observations
```

For daily datasets, these represent previous daily measurements.

Lag features help the model learn relationships between previous and current pollution levels.

### 3. Rolling Statistical Features

Rolling statistics are calculated using:

```text
3, 7, and 14 observation windows
```

The generated statistics include:

- Rolling mean.
- Rolling standard deviation.

These features capture short-term pollution trends and variations.

### 4. Pollutant Interaction Features

Pairwise pollutant relationships are represented using:

- Multiplication of pollutant concentrations.
- Addition of pollutant concentrations.

These features allow the model to explore combined pollutant effects.

### 5. Dataset Splitting

The dataset is divided chronologically instead of using random shuffling.

| Dataset | Percentage |
|---------|------------|
| Training | 70% |
| Validation | 10% |
| Testing | 20% |

Chronological splitting is intended to better represent time-dependent prediction scenarios.

## Machine Learning Approach

### Primary Algorithm: XGBoost Regressor

XGBoost is a gradient boosting algorithm that combines multiple decision trees to generate predictions.

It is particularly useful for structured datasets containing complex and nonlinear relationships.

### Why XGBoost?

- Captures nonlinear relationships between pollutants.
- Supports complex engineered features.
- Provides feature importance scores.
- Supports regularization and early stopping.
- Performs efficiently on structured numerical datasets.

### Regression Model Configuration

| Parameter | Value |
|-----------|-------|
| Algorithm | XGBRegressor |
| Number of Estimators | 300 |
| Maximum Depth | 7 |
| Learning Rate | 0.05 |
| Subsample | 0.8 |
| Column Sampling | 0.8 |
| Random State | 42 |
| Early Stopping Rounds | 20 |
| Evaluation Metric | MAE |

The regression model generates a continuous numerical AQI estimate.

### Experimental Classification Model

The repository also contains an XGBoost classification implementation for predicting AQI categories.

| Parameter | Value |
|-----------|-------|
| Algorithm | XGBClassifier |
| Number of Estimators | 200 |
| Maximum Depth | 6 |
| Learning Rate | 0.05 |
| Evaluation Metric | Multiclass Log Loss |

The classification implementation is experimental. The primary application uses numerical AQI estimation and threshold-based category assignment.

## AQI Categories

The application uses the following AQI category thresholds.

| AQI Range | Category | Indicator |
|-----------|----------|-----------|
| 0–50 | Good | 🟢 |
| 51–100 | Satisfactory | 🟡 |
| 101–200 | Moderate | 🟠 |
| 201–300 | Poor | 🔴 |
| 301–400 | Very Poor | 🟣 |
| Above 400 | Severe | 🟤 |

These categories help users interpret the estimated AQI value.

## Model Evaluation

The regression model is evaluated using the following metrics:

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted AQI values.

Lower MAE indicates smaller average prediction errors.

### Root Mean Squared Error (RMSE)

Measures prediction error while assigning greater importance to larger errors.

### R-Squared Score (R²)

Measures how well the regression model explains variation in the target AQI values.

### Classification Evaluation

The experimental classification implementation includes:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Classification report.

## Data Visualization

The training pipeline includes visualization functions for understanding model behavior.

### Actual vs Predicted AQI

Compares predicted values with actual AQI observations.

### Prediction Scatter Plot

Visualizes the relationship between actual and predicted AQI values.

### Residual Analysis

Examines prediction errors to identify potential systematic patterns.

### Feature Importance

Identifies the pollutant and engineered features that contribute most strongly to model predictions.

### Training History

A visualization function is available for analyzing validation MAE across boosting rounds.

## Project Structure

```text
Air_quality_index_predictor/
│
├── datasets/
│
├── models/
│
├── data_preprocessing.py
├── feature_engineering.py
├── train_modal.py
├── predict_future.py
├── prediction_demo.py
├── web_app.py
├── requirements.txt
├── .gitattributes
├── .gitignore
└── README.md
```

## File Description

| File | Description |
|------|-------------|
| data_preprocessing.py | Dataset loading, cleaning, city filtering, and outlier removal |
| feature_engineering.py | Temporal, lag, rolling, and interaction feature generation |
| train_modal.py | XGBoost model training and evaluation |
| predict_future.py | Experimental future AQI prediction |
| prediction_demo.py | Prediction demonstration script |
| web_app.py | Interactive Streamlit application |
| datasets/ | Dataset storage directory |
| models/ | Trained models, metadata, and generated visualizations |
| requirements.txt | Python package dependencies |

## Installation and Setup

### Prerequisites

- Python.
- pip package manager.
- Git.

### 1. Clone the Repository

```bash
git clone https://github.com/VivekSumanx17/Air_quality_index_predictor.git
```

### 2. Navigate to the Project Directory

```bash
cd Air_quality_index_predictor
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## Dependencies

The project requires the following Python libraries:

```text
streamlit
pandas
numpy
scikit-learn
matplotlib
scipy
xgboost
joblib
```

## Running the Application

Launch the Streamlit dashboard directly using:

```bash
streamlit run web_app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

If the trained model is unavailable or prediction fails, the application can use its simplified AQI calculation mechanism.

## Training the Machine Learning Model

Model training is optional when launching the dashboard.

### Step 1: Prepare the Dataset

The training scripts currently reference the following input path:

```text
dataset/city_day.csv
```

Ensure the required dataset exists at this location before running the preprocessing pipeline.

Note: The repository contains a folder named `datasets/`, while the training scripts reference `dataset/`. These paths must be made consistent before training.

### Step 2: Data Preprocessing

```bash
python data_preprocessing.py
```

This step performs:

- Dataset loading.
- Missing value handling.
- City-specific filtering.
- Outlier removal.
- Statistical analysis.
- Cleaned dataset generation.

### Step 3: Feature Engineering

```bash
python feature_engineering.py
```

This step generates:

- Temporal features.
- Lag features.
- Rolling statistics.
- Pollutant interaction features.
- Training, validation, and testing datasets.

### Step 4: Train the Model

```bash
python train_modal.py
```

The primary model and metadata are saved as:

```text
models/aqi_regression_model.pkl
models/model_metadata.pkl
```

The training pipeline also generates model evaluation visualizations.

### Step 5: Run Experimental Future Prediction

```bash
python predict_future.py
```

The script demonstrates AQI estimation using simulated pollutant measurements and generates a timestamped 24-hour prediction output.

The generated output is saved to:

```text
models/forecast_24h.csv
```

The current forecasting implementation is experimental and does not independently predict changing future pollutant concentrations.

## How It Works

1. The user opens the Streamlit dashboard.
2. The user enters six pollutant concentrations.
3. The application prepares input features.
4. The trained XGBoost model is used when compatible and available.
5. A simplified calculation is used if model prediction fails.
6. The numerical AQI estimate is generated.
7. The AQI category is determined.
8. The application displays the result and general health advisory.

## Example Use Case

### Sample Input

| Pollutant | Concentration |
|-----------|---------------|
| PM2.5 | 120 µg/m³ |
| PM10 | 180 µg/m³ |
| NO2 | 45 µg/m³ |
| CO | 1.2 mg/m³ |
| SO2 | 15 µg/m³ |
| O3 | 35 µg/m³ |

### Expected Output

The application displays:

- Estimated AQI value.
- Air quality category.
- Color-coded pollution indicator.
- General health advisory.
- Summary of the provided pollutant concentrations.

The numerical result depends on the prediction method and available model.

## Real-World Applications

- Environmental pollution analysis.
- Air quality monitoring research.
- Smart city development.
- Environmental data analytics.
- Pollution awareness applications.
- Historical air quality trend analysis.
- Educational machine learning projects.

## Technical Highlights

- End-to-end machine learning pipeline.
- Gradient boosting-based regression.
- Time-series feature engineering.
- Chronological dataset splitting.
- Statistical data preprocessing.
- Model evaluation and visualization.
- Model serialization and reuse.
- Interactive Streamlit dashboard development.
- Cloud-based machine learning application deployment.
- Fallback calculation mechanism.

## Deployment

The application is hosted on Streamlit Community Cloud.

### Deploy Your Own Version

1. Fork or clone the repository.
2. Sign in to Streamlit Community Cloud.
3. Connect your GitHub account.
4. Select this repository.
5. Select the `main` branch.
6. Set the main application file to:

```text
web_app.py
```

7. Ensure `requirements.txt` is available.
8. Include compatible trained model files if required.
9. Deploy the application.

## Limitations

- Prediction quality depends on the availability and quality of historical data.
- The default preprocessing pipeline focuses on Delhi.
- The dashboard does not automatically retrieve live sensor data.
- Training and dashboard feature schemas require alignment for reliable model inference.
- The fallback AQI calculation is simplified and is not an official regulatory AQI calculation.
- The experimental 24-hour prediction uses repeated input concentrations rather than independently forecasted pollutant values.
- Missing value imputation and preprocessing should be reviewed for potential temporal data leakage.
- Extreme pollution events may be affected by outlier removal.
- The system does not replace certified environmental monitoring stations.
- General health advisories are informational and not personalized medical advice.

## Future Improvements

- Real-time air quality API integration.
- Multi-city AQI prediction.
- Automatic location-based pollution monitoring.
- Improved training and inference feature alignment.
- Weather data integration.
- Temperature, humidity, and wind speed analysis.
- Independent future pollutant forecasting.
- LSTM and GRU-based time-series forecasting.
- Comparison with Random Forest and LightGBM.
- Interactive historical pollution charts.
- Geographical pollution heatmaps.
- AQI-based notification system.
- Explainable AI using SHAP.
- Automated model retraining.
- IoT-based air quality sensor integration.

## Disclaimer

This project is developed for educational and research purposes.

The AQI estimates generated by the application should not be considered official environmental measurements or certified air quality forecasts.

Users should refer to authorized environmental monitoring agencies for official air quality information and follow appropriate public health guidance.

## Author

**Vivek Suman**

Passionate about Artificial Intelligence, Machine Learning, Data Science, Software Development, and building practical technology solutions.

- GitHub: [VivekSumanx17](https://github.com/VivekSumanx17)
- Portfolio: [Developer Portfolio](https://portfolio-zeta-mauve-y8av122bey.vercel.app/)

---

If you find this project useful, consider giving the repository a star.

**Designed and Developed by Vivek Suman**
