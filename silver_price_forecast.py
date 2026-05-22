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

print("=" * 80)
print("SILVER PRICE FORECASTING WITH FBPROPHET")
print("=" * 80)

# Download data
print("\n1. Fetching 10 years of daily silver price data...")
end_date = datetime.now()
start_date = end_date - timedelta(days=365*10)
silver_data = yf.download('SI=F', start=start_date, end=end_date, progress=False)

# Extract close prices
if isinstance(silver_data.columns, pd.MultiIndex):
    close_prices = silver_data['Close', 'SI=F']
else:
    close_prices = silver_data['Close']

# Create dataframe for Prophet (requires 'ds' and 'y' columns)
df_prophet = pd.DataFrame({
    'ds': close_prices.index,
    'y': close_prices.values
})
df_prophet.reset_index(drop=True, inplace=True)

print(f"   Total data points: {len(df_prophet)}")
print(f"   Date range: {df_prophet['ds'].min().date()} to {df_prophet['ds'].max().date()}")

# Calculate split point: 4.5 years for training, 6 months for testing
total_days = len(df_prophet)
test_days = int(365 * 0.5)  # 6 months
train_days = int(365 * 4.5)  # 4.5 years
train_end_idx = total_days - test_days

df_train = df_prophet.iloc[:train_end_idx].copy()
df_test = df_prophet.iloc[train_end_idx:].copy()

print(f"\n2. Data Split:")
print(f"   Training data: {len(df_train)} samples ({df_train['ds'].min().date()} to {df_train['ds'].max().date()})")
print(f"   Test data: {len(df_test)} samples ({df_test['ds'].min().date()} to {df_test['ds'].max().date()})")

# Preprocessing: Scale the data using MinMaxScaler
print(f"\n3. Preprocessing with MinMaxScaler:")
scaler = MinMaxScaler(feature_range=(0, 1))
df_train['y_scaled'] = scaler.fit_transform(df_train[['y']])
df_test['y_scaled'] = scaler.transform(df_test[['y']])
print(f"   Scaling range: (0, 1)")
print(f"   Original price range: ${df_train['y'].min():.2f} - ${df_train['y'].max():.2f}")

# Train FBProphet on scaled training data
print(f"\n4. Training FBProphet model...")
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
print("   Model trained successfully!")

# Make predictions on test data
print(f"\n5. Making predictions on test data...")
df_test_forecast = model.make_future_dataframe(periods=len(df_test))
df_test_forecast = df_test_forecast.iloc[-len(df_test):]
forecast_test = model.predict(df_test_forecast)
forecast_test_values = forecast_test['yhat'].values

# Inverse transform predictions and actual values back to original scale
forecast_test_original = scaler.inverse_transform(forecast_test_values.reshape(-1, 1)).flatten()
test_actual_original = df_test['y'].values

# Calculate RMSE
rmse = np.sqrt(mean_squared_error(test_actual_original, forecast_test_original))
mape = np.mean(np.abs((test_actual_original - forecast_test_original) / test_actual_original)) * 100

print(f"   Test RMSE: ${rmse:.2f}")
print(f"   Test MAPE: {mape:.2f}%")

# Make predictions for next 1 year
print(f"\n6. Generating 1-year future forecast...")
future_periods = 365
future_dates = model.make_future_dataframe(periods=future_periods)
future_dates = future_dates.iloc[-future_periods:]
forecast_future = model.predict(future_dates)
forecast_future_values = forecast_future['yhat'].values
forecast_future_original = scaler.inverse_transform(forecast_future_values.reshape(-1, 1)).flatten()
forecast_future_lower = scaler.inverse_transform(
    forecast_future['yhat_lower'].values.reshape(-1, 1)
).flatten()
forecast_future_upper = scaler.inverse_transform(
    forecast_future['yhat_upper'].values.reshape(-1, 1)
).flatten()

print(f"   Future forecast period: {len(forecast_future_values)} days (1 year)")
print(f"   Predicted price range: ${forecast_future_original.min():.2f} - ${forecast_future_original.max():.2f}")

# Display summary
print(f"\n7. SUMMARY STATISTICS:")
print(f"   Current price: ${test_actual_original[-1]:.2f}")
print(f"   Predicted price (1 year ahead): ${forecast_future_original[-1]:.2f}")
print(f"   Expected change: {((forecast_future_original[-1] / test_actual_original[-1]) - 1) * 100:+.2f}%")

# Create comprehensive visualizations
print(f"\n8. Creating visualizations...")

fig = plt.figure(figsize=(18, 12))

# Plot 1: Full historical data with train/test split
ax1 = plt.subplot(3, 2, 1)
ax1.plot(df_train['ds'], df_train['y'], label='Training Data', color='blue', linewidth=1)
ax1.plot(df_test['ds'], df_test['y'], label='Test Data', color='green', linewidth=1)
ax1.axvline(x=df_train['ds'].iloc[-1], color='red', linestyle='--', linewidth=2, label='Train/Test Split')
ax1.set_title('Historical Silver Price with Train/Test Split', fontsize=12, fontweight='bold')
ax1.set_xlabel('Date')
ax1.set_ylabel('Price (USD per troy ounce)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2: Test predictions vs actual
ax2 = plt.subplot(3, 2, 2)
ax2.plot(df_test['ds'], test_actual_original, label='Actual Price', color='green', linewidth=2, marker='o', markersize=3)
ax2.plot(df_test['ds'], forecast_test_original, label='Predicted Price', color='red', linewidth=2, marker='s', markersize=3)
ax2.fill_between(df_test['ds'], test_actual_original, forecast_test_original, alpha=0.2, color='gray')
ax2.set_title(f'Test Data: Actual vs Predicted (RMSE: ${rmse:.2f})', fontsize=12, fontweight='bold')
ax2.set_xlabel('Date')
ax2.set_ylabel('Price (USD per troy ounce)')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Plot 3: Prediction errors on test data
ax3 = plt.subplot(3, 2, 3)
errors = test_actual_original - forecast_test_original
ax3.bar(range(len(errors)), errors, color=['green' if e > 0 else 'red' for e in errors], alpha=0.7)
ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax3.set_title('Prediction Errors on Test Data', fontsize=12, fontweight='bold')
ax3.set_xlabel('Test Sample Index')
ax3.set_ylabel('Error (Actual - Predicted)')
ax3.grid(True, alpha=0.3, axis='y')

# Plot 4: 1-year future forecast with confidence interval
ax4 = plt.subplot(3, 2, 4)
future_ds = forecast_future['ds'].values
ax4.plot(df_prophet['ds'], df_prophet['y'], label='Historical Data', color='blue', linewidth=1.5)
ax4.plot(future_ds, forecast_future_original, label='1-Year Forecast', color='red', linewidth=2)
ax4.fill_between(future_ds, forecast_future_lower, forecast_future_upper, 
                  color='red', alpha=0.2, label='95% Confidence Interval')
ax4.axvline(x=df_prophet['ds'].iloc[-1], color='black', linestyle='--', linewidth=1, label='Forecast Start')
ax4.set_title('1-Year Silver Price Forecast with Confidence Interval', fontsize=12, fontweight='bold')
ax4.set_xlabel('Date')
ax4.set_ylabel('Price (USD per troy ounce)')
ax4.legend()
ax4.grid(True, alpha=0.3)

# Plot 5: Last 1 year of actual + 1 year forecast
ax5 = plt.subplot(3, 2, 5)
last_year_data = df_prophet.iloc[-365:]
ax5.plot(last_year_data['ds'], last_year_data['y'], label='Last Year Data', color='blue', linewidth=2, marker='o', markersize=2)
ax5.plot(future_ds, forecast_future_original, label='1-Year Forecast', color='red', linewidth=2, marker='s', markersize=2)
ax5.fill_between(future_ds, forecast_future_lower, forecast_future_upper, 
                  color='red', alpha=0.2, label='95% CI')
ax5.set_title('Recent & Forecasted Silver Prices', fontsize=12, fontweight='bold')
ax5.set_xlabel('Date')
ax5.set_ylabel('Price (USD per troy ounce)')
ax5.legend()
ax5.grid(True, alpha=0.3)

# Plot 6: Performance metrics and statistics
ax6 = plt.subplot(3, 2, 6)
ax6.axis('off')
metrics_text = f"""
MODEL PERFORMANCE & STATISTICS

Test Set Evaluation:
  • RMSE: ${rmse:.2f}
  • MAPE: {mape:.2f}%
  • Actual Range: ${test_actual_original.min():.2f} - ${test_actual_original.max():.2f}
  • Predicted Range: ${forecast_test_original.min():.2f} - ${forecast_test_original.max():.2f}

Current Status:
  • Current Price: ${test_actual_original[-1]:.2f}
  • Last Training Date: {df_train['ds'].iloc[-1].date()}
  • Last Test Date: {df_test['ds'].iloc[-1].date()}

1-Year Forecast:
  • Start Date: {pd.to_datetime(future_ds[0]).strftime('%Y-%m-%d')}
  • End Date: {pd.to_datetime(future_ds[-1]).strftime('%Y-%m-%d')}
  • Predicted Price (1Y): ${forecast_future_original[-1]:.2f}
  • Expected Change: {((forecast_future_original[-1] / test_actual_original[-1]) - 1) * 100:+.2f}%
  • Forecast Range: ${forecast_future_original.min():.2f} - ${forecast_future_original.max():.2f}

Data Summary:
  • Training Samples: {len(df_train)}
  • Test Samples: {len(df_test)}
  • Total Historical Data: {len(df_prophet)}
  • Model: FBProphet with Preprocessing Scaler
"""
ax6.text(0.1, 0.5, metrics_text, fontsize=10, family='monospace',
         verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
output_file = 'silver_price_forecast_complete.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"   Comprehensive chart saved as '{output_file}'")

# Also save individual plot for just the forecast
fig2, ax = plt.subplots(figsize=(14, 7))
ax.plot(df_prophet['ds'], df_prophet['y'], label='Historical Data', color='blue', linewidth=1.5)
ax.plot(future_ds, forecast_future_original, label='1-Year Forecast', color='red', linewidth=2.5)
ax.fill_between(future_ds, forecast_future_lower, forecast_future_upper, 
                 color='red', alpha=0.2, label='95% Confidence Interval')
ax.axvline(x=df_prophet['ds'].iloc[-1], color='black', linestyle='--', linewidth=2, alpha=0.7)
ax.set_title('Silver Price: Historical Data + 1-Year Forecast', fontsize=14, fontweight='bold')
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Price (USD per troy ounce)', fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
forecast_file = 'silver_price_forecast_1year.png'
plt.savefig(forecast_file, dpi=300, bbox_inches='tight')
print(f"   Forecast-only chart saved as '{forecast_file}'")

print("\n" + "=" * 80)
print("FORECASTING COMPLETE!")
print("=" * 80)
print(f"\nGenerated files:")
print(f"  1. {output_file} - Comprehensive 6-panel visualization")
print(f"  2. {forecast_file} - Focused forecast visualization")
