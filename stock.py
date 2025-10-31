# ======================================
# 📦 STEP 1: INSTALL REQUIRED LIBRARIES
# ======================================
!pip uninstall -y prophet fbprophet cmdstanpy pystan
!pip install prophet==1.1.5 cmdstanpy==1.2.2 pystan==3.7.0
!pip install yfinance tensorflow statsmodels scikit-learn plotly

# ======================================
# 📚 STEP 2: IMPORT LIBRARIES
# ======================================
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from math import sqrt
from prophet import Prophet
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
plt.style.use("seaborn-v0_8")

# ======================================
# 💾 STEP 3: LOAD DATA
# ======================================
ticker = "RELIANCE.NS"  # Example: 'AAPL', 'TSLA', 'INFY.NS'
data = yf.download(ticker, start="2018-01-01", end="2025-01-01")
data = data[["Close"]].dropna()
print(data.head())

# ======================================
# 📊 STEP 4: VISUALIZE PRICE TREND
# ======================================
plt.figure(figsize=(12,5))
plt.plot(data["Close"], label=f"{ticker} Closing Price")
plt.title(f"{ticker} Stock Price Trend (2018–2025)")
plt.xlabel("Date")
plt.ylabel("Close Price (INR)")
plt.legend()
plt.show()

# ======================================
# 🔀 STEP 5: TRAIN-TEST SPLIT
# ======================================
train_size = int(len(data) * 0.8)
train, test = data[:train_size], data[train_size:]

# ======================================
# 📈 STEP 6: ARIMA MODEL
# ======================================
model_arima = ARIMA(train, order=(5,1,0))
model_fit = model_arima.fit()
pred_arima = model_fit.forecast(steps=len(test))
mae_arima = mean_absolute_error(test, pred_arima)
print(f"✅ ARIMA MAE: {mae_arima:.2f}")

# ======================================
# 📉 STEP 7: SARIMA MODEL
# ======================================
model_sarima = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,12))
model_sarima_fit = model_sarima.fit(disp=False)
pred_sarima = model_sarima_fit.forecast(steps=len(test))
mae_sarima = mean_absolute_error(test, pred_sarima)
print(f"✅ SARIMA MAE: {mae_sarima:.2f}")

# ======================================
# 🔮 STEP 8: PROPHET MODEL (FIXED)
# ======================================
df_prophet = data.reset_index()
df_prophet.columns = ["ds", "y"]
train_prophet = df_prophet.iloc[:train_size]
test_prophet = df_prophet.iloc[train_size:]

model_prophet = Prophet()
model_prophet.fit(train_prophet)

future = model_prophet.make_future_dataframe(periods=len(test_prophet))
forecast = model_prophet.predict(future)

pred_prophet = forecast["yhat"].iloc[-len(test_prophet):].values
mae_prophet = mean_absolute_error(test_prophet["y"], pred_prophet)
print(f"✅ Prophet MAE: {mae_prophet:.2f}")

model_prophet.plot(forecast)
plt.title("Prophet Forecast")
plt.show()

# ======================================
# 🧠 STEP 9: LSTM MODEL
# ======================================
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

train_lstm = scaled_data[:train_size]
test_lstm = scaled_data[train_size:]

def create_dataset(dataset, look_back=60):
    X, y = [], []
    for i in range(look_back, len(dataset)):
        X.append(dataset[i-look_back:i, 0])
        y.append(dataset[i, 0])
    return np.array(X), np.array(y)

look_back = 60
X_train, y_train = create_dataset(train_lstm, look_back)
X_test, y_test = create_dataset(test_lstm, look_back)

X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

model_lstm = Sequential([
    LSTM(50, return_sequences=True, input_shape=(X_train.shape[1], 1)),
    Dropout(0.2),
    LSTM(50, return_sequences=False),
    Dense(25),
    Dense(1)
])

model_lstm.compile(optimizer="adam", loss="mean_squared_error")
model_lstm.fit(X_train, y_train, epochs=10, batch_size=32, verbose=1)

pred_lstm = model_lstm.predict(X_test)
pred_lstm = scaler.inverse_transform(pred_lstm)
real_price = scaler.inverse_transform(y_test.reshape(-1, 1))
mae_lstm = mean_absolute_error(real_price, pred_lstm)
print(f"✅ LSTM MAE: {mae_lstm:.2f}")

# ======================================
# 📊 STEP 10: COMPARE MODEL PERFORMANCE
# ======================================
print("\n📘 MODEL COMPARISON (Lower MAE = Better)")
print(f"ARIMA  : {mae_arima:.2f}")
print(f"SARIMA : {mae_sarima:.2f}")
print(f"Prophet: {mae_prophet:.2f}")
print(f"LSTM   : {mae_lstm:.2f}")

# ======================================
# 🧩 STEP 11: VISUALIZE FORECASTS
# ======================================
plt.figure(figsize=(12,6))
plt.plot(data.index[-len(test):], test["Close"], label="Actual")
plt.plot(data.index[-len(test):], pred_arima, label="ARIMA Forecast")
plt.plot(data.index[-len(test):], pred_sarima, label="SARIMA Forecast")
plt.plot(test_prophet["ds"], pred_prophet, label="Prophet Forecast")
plt.plot(data.index[-len(pred_lstm):], pred_lstm, label="LSTM Forecast")
plt.legend()
plt.title(f"{ticker} — Forecast Comparison")
plt.show()
