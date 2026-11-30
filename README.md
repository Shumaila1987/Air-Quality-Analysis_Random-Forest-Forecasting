# Air-Quality-Analysis_Random-Forest-Forecasting
Project Overview
 
This project analyses air quality data from Birmingham A4540 Roadside monitoring station and builds a machine learning model to forecast NO₂ concentrations using meteorological and time-based features.
 
## Dataset
 
- Source: Birmingham A4540 Roadside — Automatic Urban and Rural Network (AURN)
​
- File:  Birmingham_Air_Quality_Clean.csv ( The full csv file is hosted on Kaggle_too large to store directly on github
- Download here []
​
- Variables:
​
-  no2 : Nitrogen Dioxide concentration (µg/m³)
​
-  ws : Wind speed (m/s)
​
-  air_temp : Air temperature (°C)
​
- Timestamp information
 
## Project Structure

AirQuality_project/
│
├── Birmingham_Air_Quality_Clean.csv    ← Raw dataset (download from Kaggle)
├── project_start.py                     ← Complete Python code
├── no2_levels.png                       ← NO₂ time-series plot
├── air_temperature.png                  ← Temperature time-series plot
├── model_results.txt                    ← Model performance metrics
└── README.md                            ← This file


## Requirements

pandas
matplotlib
scikit-learn

## Install dependencies:

pip install pandas matplotlib scikit-learn

## How to Run

1. Place  Birmingham_Air_Quality_Clean.csv  in your project folder

2. Run the script:

python project_start.py

3. Output files will be created automatically

## Methodology
 
1. Data Loading & Preparation — Load CSV, parse datetime index, handle missing values using time-based interpolation
​
2. Exploratory Data Analysis — Monthly average trends for NO₂ and air temperature visualised
​
3. Feature Engineering — Time features extracted: hour, month, day of week
​
4. Model Training — Random Forest Regressor (100 trees), 80/20 train-test split
​
5. Evaluation — Root Mean Squared Error (RMSE) and Coefficient of Determination (R²)

## Model Performance

RMSE:     17.1946
R² Score: 0.2844

Training samples: 331,288
Test samples:     82,823

## Key Findings
 
- NO₂ levels show clear seasonal patterns — higher in winter months
​
- Wind speed and temperature alone explain approximately 28% of NO₂ variation
​
- Model establishes a baseline; future work would incorporate additional features and algorithm comparison
 
## Future Work
 
- Test model robustness under simulated sensor noise and missing data
​
- Compare performance with other algorithms (XGBoost, Linear Regression)
​
- Incorporate additional pollutants and meteorological variables
​
- Explore explainable AI approaches for sensor fault detection
 
 
 
## Author: Shumaila
Date: November 2026
