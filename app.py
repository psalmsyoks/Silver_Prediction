import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from prophet import Prophet
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Silver Price Forecast", layout="wide")

st.title("📈 Silver Price Forecasting Dashboard")
st.markdown("---")

# Sidebar configuration
st.sidebar.header("Configuration")
forecast_days = st.sidebar.slider("Forecast days into future:", 30, 730, 365)
test_period = st.sidebar.slider("Test period (months):", 1, 12, 6)

@st.cache_data
def fetch_silver_data(years=10):
    """Fetch silver price data from yfinance"""
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*years)
    
    silver_data = yf.download('SI=F', start=start_date, end=end_date, progress=False)
    
    if isinstance(silver_data.columns, pd.MultiIndex):
        close_prices = silver_data['Close', 'SI=F']
    else:
        close_prices = silver_data['Close']
    
    return close_prices

@st.cache_data
def train_prophet_model(df, test_period_months):
    """Train Prophet model and return predictions"""
    # Prepare data for Prophet
    df_prophet = pd.DataFrame({
        'ds': df.index,
        'y': df.values
    })
    df_prophet.reset_index(drop=True, inplace=True)
    
    # Split data
    total_days = len(df_prophet)
    test_days = int(365 * (test_period_months / 12))
    train_end_idx = total_days - test_days
    
    df_train = df_prophet.iloc[:train_end_idx].copy()
    df_test = df_prophet.iloc[train_end_idx:].copy()
    
    # Scale data
    scaler = MinMaxScaler(feature_range=(0, 1))
    df_train['y_scaled'] = scaler.fit_transform(df_train[['y']])
    df_test['y_scaled'] = scaler.transform(df_test[['y']])
    
    # Train Prophet
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        interval_width=0.95,
        changepoint_prior_scale=0.05
    )
    df_train_prophet = df_train[['ds', 'y_scaled']].copy()
    df_train_prophet.columns = ['ds', 'y']
    model.fit(df_train_prophet)
    
    # Test predictions
    df_test_forecast = model.make_future_dataframe(periods=len(df_test))
    df_test_forecast = df_test_forecast.iloc[-len(df_test):]
    forecast_test = model.predict(df_test_forecast)
    forecast_test_values = forecast_test['yhat'].values
    forecast_test_original = scaler.inverse_transform(forecast_test_values.reshape(-1, 1)).flatten()
    test_actual = df_test['y'].values
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(test_actual, forecast_test_original))
    mape = np.mean(np.abs((test_actual - forecast_test_original) / test_actual)) * 100
    
    # Future forecast
    future_dates = model.make_future_dataframe(periods=365)
    future_dates = future_dates.iloc[-365:]
    forecast_future = model.predict(future_dates)
    forecast_future_values = forecast_future['yhat'].values
    forecast_future_original = scaler.inverse_transform(forecast_future_values.reshape(-1, 1)).flatten()
    forecast_future_lower = scaler.inverse_transform(forecast_future['yhat_lower'].values.reshape(-1, 1)).flatten()
    forecast_future_upper = scaler.inverse_transform(forecast_future['yhat_upper'].values.reshape(-1, 1)).flatten()
    
    return {
        'scaler': scaler,
        'model': model,
        'df_train': df_train,
        'df_test': df_test,
        'forecast_test': forecast_test_original,
        'test_actual': test_actual,
        'rmse': rmse,
        'mape': mape,
        'forecast_future': forecast_future_original,
        'forecast_lower': forecast_future_lower,
        'forecast_upper': forecast_future_upper,
        'future_dates': future_dates['ds'].values
    }

# Main content
col1, col2, col3 = st.columns(3)

# Fetch data
close_prices = fetch_silver_data()

# Calculate statistics
current_price = close_prices.iloc[-1]
max_price = close_prices.max()
min_price = close_prices.min()
avg_price = close_prices.mean()

with col1:
    st.metric("Current Price", f"${current_price:.2f}")
with col2:
    st.metric("Highest (10Y)", f"${max_price:.2f}")
with col3:
    st.metric("Average (10Y)", f"${avg_price:.2f}")

st.markdown("---")

# Train model
model_results = train_prophet_model(close_prices, test_period)

# Display metrics
col1, col2 = st.columns(2)
with col1:
    st.metric("Test RMSE", f"${model_results['rmse']:.2f}")
with col2:
    st.metric("Test MAPE", f"{model_results['mape']:.2f}%")

st.markdown("---")

# Plot 1: Historical Data with Train/Test Split
st.subheader("📊 Historical Silver Prices")
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(model_results['df_train']['ds'], model_results['df_train']['y'], 
        label='Training Data', linewidth=2, color='#4472C4')
ax.plot(model_results['df_test']['ds'], model_results['df_test']['y'], 
        label='Test Data', linewidth=2, color='#ED7D31')
ax.set_title('Silver Price - Historical Data (10 Years)', fontsize=14, fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Price (USD per troy ounce)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
st.pyplot(fig)

# Plot 2: Test Predictions vs Actual
st.subheader("🎯 Test Period: Predictions vs Actual")
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(model_results['df_test']['ds'], model_results['test_actual'], 
        label='Actual', linewidth=2, color='#70AD47', marker='o')
ax.plot(model_results['df_test']['ds'], model_results['forecast_test'], 
        label='Predicted', linewidth=2, color='#FFC000', marker='s')
ax.set_title('Test Period: Predicted vs Actual Prices', fontsize=14, fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Price (USD per troy ounce)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
st.pyplot(fig)

# Plot 3: Future Forecast
st.subheader("🔮 1-Year Price Forecast")
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(close_prices.index, close_prices.values, label='Historical', linewidth=2, color='#4472C4')
ax.plot(model_results['future_dates'], model_results['forecast_future'], 
        label='Forecast', linewidth=2, color='#FF0000')
ax.fill_between(model_results['future_dates'], 
                model_results['forecast_lower'], 
                model_results['forecast_upper'], 
                alpha=0.2, color='#FF0000', label='95% Confidence Interval')
ax.set_title('Silver Price - 1 Year Forecast', fontsize=14, fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Price (USD per troy ounce)')
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
st.pyplot(fig)

# Forecast table
st.subheader("📋 Next 30 Days Forecast")
forecast_df = pd.DataFrame({
    'Date': model_results['future_dates'][:30],
    'Predicted Price': model_results['forecast_future'][:30],
    'Lower Bound': model_results['forecast_lower'][:30],
    'Upper Bound': model_results['forecast_upper'][:30]
})
forecast_df['Date'] = pd.to_datetime(forecast_df['Date']).dt.strftime('%Y-%m-%d')
st.dataframe(forecast_df, use_container_width=True)

st.markdown("---")
st.info("💡 This dashboard uses FBProphet time series forecasting model trained on 10 years of historical silver price data.")
