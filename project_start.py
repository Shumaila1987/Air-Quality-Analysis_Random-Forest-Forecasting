# Air Quality — Random Forest Forecasting Model

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ----------------------
# 1. Load and prepare data
# ----------------------
df = pd.read_csv('Birmingham_Air_Quality_Clean.csv')

# Find the date column automatically
date_col = None
for col in df.columns:
    if 'date' in col.lower() or 'time' in col.lower():
        date_col = col
        break

if date_col is None:
    date_col = df.columns[0]  # use first column as fallback

# Convert to datetime and set as index
df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
df = df.set_index(date_col)

# Handle missing values — use simple interpolation if time method fails
try:
    df_clean = df.interpolate(method='time')
except:
    df_clean = df.interpolate()  # fallback method

df_model = df_clean.dropna(subset=['no2', 'ws', 'air_temp']).copy()

print("Missing values handled")
print(f"Date column used: {date_col}")
print(f"Original rows: {len(df)}")
print(f"Rows ready for modeling: {len(df_model)}")
print("\nRemaining missing values in key columns:")
print(df_model[['no2', 'ws', 'air_temp']].isna().sum())

# ----------------------
# 2. Create and save plots
# ----------------------

# NO2 Plot
plt.figure(figsize=(12, 5))
df['no2'].resample('M').mean().plot(label='NO2 Monthly Average', color='blue')
plt.title('Birmingham — NO2 Levels (Monthly Average)')
plt.xlabel('Year')
plt.ylabel('NO2 Concentration')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('no2_levels.png', dpi=300, bbox_inches='tight')
plt.close()
print("\nNO2 plot saved as: no2_levels.png")

# Temperature Plot
plt.figure(figsize=(12, 5))
df['air_temp'].resample('M').mean().plot(label='Air Temperature', color='orange')
plt.title('Birmingham — Air Temperature (Monthly Average)')
plt.xlabel('Year')
plt.ylabel('Temperature (C)')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('air_temperature.png', dpi=300, bbox_inches='tight')
plt.close()
print("Temperature plot saved as: air_temperature.png")

# ----------------------
# 3. Prepare features and run model
# ----------------------

# Create time-based features
df_model['hour'] = df_model.index.hour
df_model['month'] = df_model.index.month
df_model['day_of_week'] = df_model.index.dayofweek

# Select complete data
df_ready = df_model[['no2', 'ws', 'air_temp', 'hour', 'month', 'day_of_week']].dropna()

# Define input features and target
X = df_ready[['ws', 'air_temp', 'hour', 'month', 'day_of_week']]
y = df_ready['no2']

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nData split — Training: {len(X_train)}, Test: {len(X_test)}")

# Train Random Forest model
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Make predictions and evaluate
y_pred = rf.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

# Display results
print("\nRandom Forest Results:")
print(f"RMSE:     {rmse:.4f}")
print(f"R2 Score: {r2:.4f}")
print("\nModel complete.")

# ----------------------
# 4. Save results to file
# ----------------------
with open('model_results.txt', 'w') as f:
    f.write("Random Forest Results\n")
    f.write("=====================\n")
    f.write(f"RMSE:     {rmse:.4f}\n")
    f.write(f"R2 Score: {r2:.4f}\n")
    f.write(f"\nTraining samples: {len(X_train)}\n")
    f.write(f"Test samples:     {len(X_test)}\n")

print("Results saved to: model_results.txt")