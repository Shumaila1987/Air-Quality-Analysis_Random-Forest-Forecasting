# Birmingham-Air-Quality-NO2-Forecasting-Random-Forest
Project Overview
 
This project analyses air quality data from Birmingham A4540 Roadside monitoring station and builds a machine learning model to forecast NO₂ concentrations using meteorological and time-based features.
 
## Dataset
 
- Source: Birmingham A4540 Roadside — Automatic Urban and Rural Network (AURN)
​
- File:  Birmingham_Air_Quality_Clean.csv ( The full csv file is hosted on Kaggle_too large to store directly on github
- Download here [https://www.kaggle.com/datasets/shumailazubair/birmingham-air-quality-no-and-meteorological-data]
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

| File | Description |
|------|-------------|
| `Birmingham_Air_Quality_Clean.csv` | Raw dataset — download from Kaggle |
| `project_start.py` | Complete Python code |
| `no2_levels.png` | NO₂ time-series plot |
| `air_temperature.png` | Temperature time-series plot |
| `model_results.txt` | Model performance metrics |
| `README.md` | Project documentation |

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
 
1. Data Loading & Preparation — Load CSV file, parse datetime column and set as index, handle missing values using time-based interpolation
​

2. Exploratory Data Analysis — Visualise monthly average trends for NO₂ concentrations and air temperature

​
3. Feature Engineering — Extract time-based features: hour, month, and day of week

​
4. Data Splitting — Split data into 80% training and 20% test sets

​
5. Model Training — Train Random Forest Regressor with 100 decision trees

​
6. Model Evaluation — Assess performance using Root Mean Squared Error (RMSE) and Coefficient of Determination (R²)
 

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
