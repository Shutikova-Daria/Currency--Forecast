import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import os
import certifi

# --- SSL сертифікати ---
os.environ['SSL_CERT_FILE'] = certifi.where()

# --- ML / Time Series ---
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

# --- Джерело даних: Alpha Vantage ---
from alpha_vantage.foreignexchange import ForeignExchange

# --- Конфігурація Streamlit ---
st.set_page_config(layout="wide", page_title="Currency Forecasting")
st.title("Система прогнозування курсу валют")
st.markdown("Виберіть валютну пару, період, модель та параметри прогнозу. Джерело даних: Alpha Vantage.")

# --- Sidebar controls ---
st.sidebar.header("Налаштування даних")
from_symbol = st.sidebar.text_input("Валюта FROM", value="EUR")
to_symbol = st.sidebar.text_input("Валюта TO", value="USD")
api_key = st.sidebar.text_input("Alpha Vantage API Key", value="")

start_date = st.sidebar.date_input("Початкова дата", value=datetime.today() - timedelta(days=365))
end_date = st.sidebar.date_input("Кінцева дата", value=datetime.today() - timedelta(days=1))

st.sidebar.header("Модель/Прогноз")
model_type = st.sidebar.selectbox("Модель", options=["Lagged RandomForest", "SARIMAX"])
horizon = st.sidebar.number_input("Горизонт прогнозу (днів)", min_value=1, max_value=365, value=14)
test_size_days = st.sidebar.number_input("Розмір тесту (днів)", min_value=30, max_value=365, value=90)

# --- Завантаження даних ---
@st.cache_data
def load_data_alpha(from_symbol, to_symbol, api_key):
    if not api_key or api_key == "YOUR_API_KEY":
        return pd.DataFrame(), "Введіть коректний API ключ Alpha Vantage"
    try:
        fx = ForeignExchange(key=api_key)
        data, _ = fx.get_currency_exchange_daily(from_symbol=from_symbol, to_symbol=to_symbol, outputsize='full')
        df = pd.DataFrame.from_dict(data, orient='index').astype(float)
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        df = df[['4. close']].rename(columns={'4. close': 'price'})
        df = df.loc[(df.index >= pd.to_datetime(start_date)) & (df.index <= pd.to_datetime(end_date))]
        return df, None
    except Exception as e:
        return pd.DataFrame(), f"Помилка при завантаженні: {e}"

df, error_msg = load_data_alpha(from_symbol, to_symbol, api_key)

if error_msg:
    st.error(error_msg)
    st.stop()

st.subheader("Дані")
st.write(df.tail(10))

# --- Lag features ---
def create_lag_features(series, lags=14):
    df_feat = pd.DataFrame(series).copy()
    for lag in range(1, lags + 1):
        df_feat[f'lag_{lag}'] = df_feat['price'].shift(lag)
    df_feat['roll_mean_7'] = df_feat['price'].shift(1).rolling(window=7).mean()
    df_feat['roll_std_7'] = df_feat['price'].shift(1).rolling(window=7).std().fillna(0)
    df_feat = df_feat.dropna()
    return df_feat

# --- Train/Test split ---
train_df = df.iloc[:-test_size_days]
test_df = df.iloc[-test_size_days:]

st.markdown(f"**Тренувальний період:** {train_df.index[0].date()} — {train_df.index[-1].date()}")
st.markdown(f"**Тестовий період:** {test_df.index[0].date()} — {test_df.index[-1].date()}")

# --- Lagged RandomForest ---
if model_type == "Lagged RandomForest":
    st.header("Lagged RandomForest — прогноз")
    lags = 30
    df_feat = create_lag_features(df['price'], lags=lags)
    train_feat = df_feat.loc[train_df.index.intersection(df_feat.index)]
    test_feat = df_feat.loc[test_df.index.intersection(df_feat.index)]

    if len(train_feat) < 10 or len(test_feat) < 5:
        st.error("Недостатньо даних для RandomForest.")
    else:
        X_train = train_feat.drop(columns=['price']).values
        y_train = train_feat['price'].values
        X_test = test_feat.drop(columns=['price']).values
        y_test = test_feat['price'].values

        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(X_train, y_train)
        preds_test = rf.predict(X_test)

        mae = mean_absolute_error(y_test, preds_test)
        mse = mean_squared_error(y_test, preds_test)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((y_test - preds_test) / y_test)) * 100

        st.write(f"MAE: {mae:.6f}, RMSE: {rmse:.6f}, MAPE: {mape:.2f}%")

        fig1, ax1 = plt.subplots(figsize=(10, 4))
        ax1.plot(test_df.index, y_test, label='Actual')
        ax1.plot(test_df.index, preds_test, label='Predicted', linestyle='--')
        ax1.set_title("Прогноз на тестовому періоді")
        ax1.legend()
        st.pyplot(fig1)

        # Прогноз на майбутнє
        last_row = df_feat.drop(columns=['price']).iloc[-1].values.reshape(1, -1)
        future_preds = []
        cur_features = last_row.copy()
        for _ in range(horizon):
            p_next = rf.predict(cur_features)[0]
            future_preds.append(p_next)
            lag_cols = cur_features[0][:lags].tolist()
            new_lags = [p_next] + lag_cols[:-1]
            tmp_series = np.array(lag_cols[:7])
            tmp_series = np.concatenate(([p_next], tmp_series))[:7]
            roll_mean_7 = tmp_series.mean()
            roll_std_7 = tmp_series.std()
            cur_features = np.array(new_lags + [roll_mean_7, roll_std_7]).reshape(1, -1)

        forecast_index = pd.date_range(df.index[-1] + timedelta(days=1), periods=horizon, freq='D')
        forecast_series = pd.Series(future_preds, index=forecast_index)

        fig2, ax2 = plt.subplots(figsize=(10, 5))
        ax2.plot(df['price'].iloc[-200:], label='Actual')
        ax2.plot(forecast_series, label='Forecast', linestyle='--', marker='o')
        ax2.set_title("Прогноз на майбутнє")
        ax2.legend()
        st.pyplot(fig2)

        st.subheader("Прогнозовані значення")
        st.write(forecast_series)

# --- SARIMAX ---
else:
    st.header("SARIMAX — прогноз")
    series = df['price'].asfreq('D').fillna(method='ffill')
    train_s = series.iloc[:-test_size_days]
    test_s = series.iloc[-test_size_days:]

    order = (1, 1, 1)
    seasonal_order = (1, 0, 1, 12)

    try:
        model = SARIMAX(train_s, order=order, seasonal_order=seasonal_order,
                        enforce_stationarity=False, enforce_invertibility=False)
        model_res = model.fit(disp=False)
        pred_test = model_res.predict(start=test_s.index[0], end=test_s.index[-1])

        mae = mean_absolute_error(test_s, pred_test)
        mse = mean_squared_error(test_s, pred_test)
        rmse = np.sqrt(mse)
        mape = np.mean(np.abs((test_s - pred_test) / test_s)) * 100

        st.write(f"MAE: {mae:.6f}, RMSE: {rmse:.6f}, MAPE: {mape:.2f}%")

        fig1, ax1 = plt.subplots(figsize=(10, 4))
        ax1.plot(test_s.index, test_s.values, label='Actual')
        ax1.plot(test_s.index, pred_test.values, label='Predicted', linestyle='--')
        ax1.set_title("SARIMAX — тестовий прогноз")
        ax1.legend()
        st.pyplot(fig1)

        # Прогноз на майбутнє
        fc = model_res.get_forecast(steps=horizon)
        fc_mean = fc.predicted_mean
        fc_ci = fc.conf_int()

        fig2, ax2 = plt.subplots(figsize=(10, 5))
        ax2.plot(series[-200:], label='Actual')
        ax2.plot(fc_mean.index, fc_mean.values, label='Forecast', linestyle='--', marker='o')
        ax2.fill_between(fc_ci.index, fc_ci.iloc[:, 0], fc_ci.iloc[:, 1], color='gray', alpha=0.2)
        ax2.set_title("SARIMAX — прогноз на майбутнє")
        ax2.legend()
        st.pyplot(fig2)

        st.subheader("Прогнозовані значення (майбутнє)")
        st.write(fc_mean)

    except Exception as e:
        st.error(f"Помилка при тренуванні SARIMAX: {e}")

