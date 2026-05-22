import yfinance as yf
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime, timedelta

# Calculate date range for last 10 years
end_date = datetime.now()
start_date = end_date - timedelta(days=365*10)

# Download silver price data (SI=F is NYMEX Silver Futures)
print("Fetching 10 years of daily silver price data...")
silver_data = yf.download('SI=F', start=start_date, end=end_date, progress=False)

# Extract Close prices - handles MultiIndex columns from yfinance
if isinstance(silver_data.columns, pd.MultiIndex):
    close_prices = silver_data['Close', 'SI=F']
else:
    close_prices = silver_data['Close']

# Create the chart
plt.figure(figsize=(14, 7))
plt.plot(close_prices.index, close_prices.values, linewidth=1.5, color='#C0C0C0', label='Silver Price')

plt.title('Silver Price - Last 10 Years (Daily)', fontsize=16, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Price (USD per troy ounce)', fontsize=12)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=10)
plt.tight_layout()

# Save the chart
output_file = 'silver_price_chart.png'
plt.savefig(output_file, dpi=300, bbox_inches='tight')
print(f"Chart saved as '{output_file}'")

# Display summary statistics
print("\n=== Silver Price Statistics (Last 10 Years) ===")
clean_prices = close_prices.dropna()
current_price = clean_prices.iloc[-1] if len(clean_prices) > 0 else 0
max_price = clean_prices.max() if len(clean_prices) > 0 else 0
min_price = clean_prices.min() if len(clean_prices) > 0 else 0
avg_price = clean_prices.mean() if len(clean_prices) > 0 else 0

print(f"Current Price: ${current_price:.2f}")
print(f"Highest Price: ${max_price:.2f}")
print(f"Lowest Price: ${min_price:.2f}")
print(f"Average Price: ${avg_price:.2f}")
print(f"Data Points: {len(clean_prices)}")
print(f"Period: {close_prices.index[0].strftime('%Y-%m-%d')} to {close_prices.index[-1].strftime('%Y-%m-%d')}")

# Show the chart
plt.show()
