# ==========================================
# Time Series Analysis - Air Passengers Dataset
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_squared_error

# ------------------------------------------
# Step 1: Load Dataset
# ------------------------------------------
df = pd.read_csv(
    "airline-passengers.csv",
    parse_dates=["Month"],
    index_col="Month"
)

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
print(df.info())

# ------------------------------------------
# Step 2: Plot Original Time Series
# ------------------------------------------
plt.figure(figsize=(12,5))
plt.plot(df["Passengers"], color="blue")
plt.title("Monthly Airline Passengers")
plt.xlabel("Year")
plt.ylabel("Passengers")
plt.grid(True)
plt.show()

# ------------------------------------------
# Step 3: Resample to Quarterly
# ------------------------------------------
quarterly = df.resample("Q").mean()

print("\nQuarterly Average:")
print(quarterly.head())

# ------------------------------------------
# Step 4: Trend & Seasonality Decomposition
# ------------------------------------------
decomposition = seasonal_decompose(
    df["Passengers"],
    model="multiplicative",
    period=12
)

fig = decomposition.plot()
fig.set_size_inches(12,8)
plt.show()

# ------------------------------------------
# Step 5: Moving Averages
# ------------------------------------------
df["MA_6"] = df["Passengers"].rolling(window=6).mean()
df["MA_12"] = df["Passengers"].rolling(window=12).mean()

plt.figure(figsize=(12,6))

plt.plot(df["Passengers"], label="Actual")
plt.plot(df["MA_6"], "--", label="6-Month MA")
plt.plot(df["MA_12"], color="red", label="12-Month MA")

plt.title("Moving Average Smoothing")
plt.xlabel("Year")
plt.ylabel("Passengers")
plt.legend()
plt.grid(True)
plt.show()

# ------------------------------------------
# Step 6: Split Data
# ------------------------------------------
train = df["Passengers"][:-12]
test = df["Passengers"][-12:]

# ------------------------------------------
# Step 7: Build SARIMA Model
# ------------------------------------------
model = SARIMAX(
    train,
    order=(2,1,1),
    seasonal_order=(1,1,1,12)
)

result = model.fit()

print("\nModel Summary:")
print(result.summary())

# ------------------------------------------
# Step 8: Forecast Next 12 Months
# ------------------------------------------
forecast = result.forecast(steps=12)

print("\nForecasted Values:")
print(forecast)

# ------------------------------------------
# Step 9: Calculate RMSE
# ------------------------------------------
rmse = np.sqrt(mean_squared_error(test, forecast))

print("\nRMSE =", round(rmse,2))

# ------------------------------------------
# Step 10: Plot Forecast
# ------------------------------------------
plt.figure(figsize=(12,6))

plt.plot(train.index, train, label="Training Data")
plt.plot(test.index, test, label="Actual Data", color="blue")
plt.plot(test.index, forecast, label="Forecast", color="red", linestyle="--")

plt.fill_between(
    test.index,
    forecast * 0.8,
    forecast * 1.2,
    alpha=0.2
)

plt.title(f"SARIMA Forecast (RMSE = {rmse:.2f})")
plt.xlabel("Year")
plt.ylabel("Passengers")
plt.legend()
plt.grid(True)
plt.show()

# ------------------------------------------
# Step 11: Business Insights
# ------------------------------------------
print("\n========== Business Insights ==========")
print("1. Passenger traffic shows a strong upward trend from 1949 to 1960.")
print("2. Passenger numbers peak every year during July-August.")
print("3. The 12-month moving average clearly shows the long-term growth trend.")
print("4. SARIMA successfully captures both trend and seasonality.")
print(f"5. Model RMSE: {rmse:.2f}")
print("6. Forecasting helps airlines plan staffing, scheduling, and capacity.")
print("=======================================")