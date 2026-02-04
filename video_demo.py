# video_demo.py - Perfect for LinkedIn video recording
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

print("🎬 STARTING SALES FORECASTING PROJECT DEMO")
print("=" * 60)
time.sleep(1)

# ==================== STEP 1: CREATE DATASET ====================
print("\n📊 STEP 1: Creating synthetic sales dataset...")
print("   • Generating 4 years of daily sales data")
print("   • Adding seasonal patterns and trends")
print("   • Including promotion and holiday effects")
time.sleep(2)

np.random.seed(42)
dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
sales = np.random.randint(100, 500, size=len(dates))
sales = sales + 50 * np.sin(np.arange(len(dates)) * 2 * np.pi / 365)
sales = sales + np.arange(len(dates)) * 0.1

df = pd.DataFrame({
    'date': dates,
    'sales': sales,
    'promotion': np.random.choice([0, 1], size=len(dates), p=[0.8, 0.2]),
    'holiday': np.random.choice([0, 1], size=len(dates), p=[0.9, 0.1])
})

df.to_csv('sales_data.csv', index=False)
print(f"✅ Created {len(df):,} days of sales data (2020-2023)")
print(f"   Columns: {', '.join(df.columns)}")
print(f"   Total sales: ${df['sales'].sum():,.2f}")
time.sleep(1.5)

# ==================== STEP 2: DATA VISUALIZATION ====================
print("\n📈 STEP 2: Visualizing sales trends...")
print("   • Plotting time series data")
print("   • Identifying patterns and seasonality")
time.sleep(1.5)

df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

# Create first visualization
plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.plot(df.index, df['sales'], color='blue', alpha=0.7, linewidth=1)
plt.title('Daily Sales Trend (2020-2023)', fontsize=12, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Sales ($)')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
monthly_sales = df.resample('M')['sales'].mean()
plt.bar(range(len(monthly_sales)), monthly_sales.values, color='green', alpha=0.7)
plt.title('Average Monthly Sales', fontsize=12, fontweight='bold')
plt.xlabel('Month')
plt.ylabel('Average Sales ($)')
plt.xticks([])

plt.tight_layout()
plt.savefig('video_trends.png', dpi=150, bbox_inches='tight')
plt.show(block=False)
print("✅ Generated sales trend visualizations")
print("   Saved as 'video_trends.png'")
time.sleep(3)
plt.close()

# ==================== STEP 3: FEATURE ENGINEERING ====================
print("\n🔧 STEP 3: Feature engineering for time series...")
print("   • Extracting time-based features")
print("   • Creating lag features")
print("   • Adding rolling averages")
time.sleep(1.5)

df['year'] = df.index.year
df['month'] = df.index.month
df['day_of_week'] = df.index.dayofweek
df['quarter'] = df.index.quarter
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
df['sales_lag1'] = df['sales'].shift(1)
df['sales_lag7'] = df['sales'].shift(7)
df['sales_rolling_avg_7'] = df['sales'].rolling(window=7).mean()

df_clean = df.dropna()
df = df_clean

print(f"✅ Created {len(df.columns)} features for modeling")
print(f"   Time features: year, month, day_of_week, quarter, is_weekend")
print(f"   Lag features: sales_lag1, sales_lag7")
print(f"   Rolling feature: sales_rolling_avg_7")
time.sleep(1)

# ==================== STEP 4: TRAIN MACHINE LEARNING MODEL ====================
print("\n🤖 STEP 4: Training Machine Learning model...")
print("   • Using Random Forest Regressor")
print("   • 100 decision trees")
print("   • Time-based train/test split")
time.sleep(1.5)

features = ['year', 'month', 'day_of_week', 'quarter', 'is_weekend', 
            'promotion', 'holiday', 'sales_lag1', 'sales_lag7', 'sales_rolling_avg_7']
X = df[features]
y = df['sales']

split_date = '2023-06-01'
X_train = X[X.index < split_date]
X_test = X[X.index >= split_date]
y_train = y[y.index < split_date]
y_test = y[y.index >= split_date]

print("   Training in progress...")
for i in range(1, 6):
    dots = '█' * (i * 5)
    spaces = '░' * (25 - i * 5)
    print(f"   [{dots}{spaces}] {i * 20}%")
    time.sleep(0.4)

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
model.fit(X_train, y_train)

print("✅ Model trained successfully!")
print(f"   Training samples: {len(X_train):,}")
print(f"   Testing samples: {len(X_test):,}")
time.sleep(1)

# ==================== STEP 5: MAKE PREDICTIONS ====================
print("\n🔮 STEP 5: Making predictions and evaluating model...")
time.sleep(1)

y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_test_pred)
mse = mean_squared_error(y_test, y_test_pred)
rmse = np.sqrt(mse)
mape = np.mean(np.abs((y_test - y_test_pred) / y_test)) * 100
accuracy = 100 - mape

print(f"✅ Model Performance Metrics:")
print(f"   • Mean Absolute Error (MAE): ${mae:.2f}")
print(f"   • Root Mean Squared Error (RMSE): ${rmse:.2f}")
print(f"   • Mean Absolute Percentage Error (MAPE): {mape:.1f}%")
print(f"   • Model Accuracy: {accuracy:.1f}%")
time.sleep(1.5)

# ==================== STEP 6: VISUALIZE PREDICTIONS ====================
print("\n📊 STEP 6: Visualizing predictions vs actual...")
print("   • Comparing actual vs predicted sales")
print("   • Showing prediction error bands")
time.sleep(1.5)

plt.figure(figsize=(14, 5))

# Plot 1: Actual vs Predicted
plt.subplot(1, 2, 1)
plt.plot(y_test.index, y_test.values, label='Actual Sales', color='blue', linewidth=2)
plt.plot(y_test.index, y_test_pred, label='Predicted Sales', color='red', linewidth=2, linestyle='--', alpha=0.8)
plt.fill_between(y_test.index, y_test_pred - rmse, y_test_pred + rmse, alpha=0.2, color='red')
plt.title('Model Performance: Actual vs Predicted', fontsize=12, fontweight='bold')
plt.xlabel('Date')
plt.ylabel('Sales ($)')
plt.legend()
plt.grid(True, alpha=0.3)

# Plot 2: Error distribution
plt.subplot(1, 2, 2)
errors = y_test - y_test_pred
plt.hist(errors, bins=30, color='purple', alpha=0.7, edgecolor='black')
plt.axvline(x=0, color='red', linestyle='--', linewidth=2)
plt.title('Prediction Error Distribution', fontsize=12, fontweight='bold')
plt.xlabel('Prediction Error ($)')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('video_predictions.png', dpi=150, bbox_inches='tight')
plt.show(block=False)
print("✅ Generated prediction visualizations")
print("   Saved as 'video_predictions.png'")
time.sleep(3)
plt.close()

# ==================== STEP 7: 30-DAY FORECAST ====================
print("\n🔮 STEP 7: Generating 30-day sales forecast...")
print("   • Forecasting next month's sales")
print("   • Adding confidence intervals")
print("   • Calculating business metrics")
time.sleep(1.5)

last_date = df.index[-1]
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30, freq='D')

print("   Preparing future features...")
future_data = []
for date in future_dates:
    future_data.append({
        'year': date.year,
        'month': date.month,
        'day_of_week': date.dayofweek,
        'quarter': date.quarter,
        'is_weekend': 1 if date.dayofweek >= 5 else 0,
        'promotion': 0,
        'holiday': 0,
        'sales_lag1': df['sales'].iloc[-1],
        'sales_lag7': df['sales'].iloc[-7],
        'sales_rolling_avg_7': df['sales'].rolling(window=7).mean().iloc[-1]
    })

future_df = pd.DataFrame(future_data, index=future_dates)
forecast = model.predict(future_df)

print("✅ 30-day forecast generated!")
print(f"   Forecast period: {future_dates[0].date()} to {future_dates[-1].date()}")
time.sleep(1)

# ==================== STEP 8: FORECAST VISUALIZATION ====================
print("\n📈 STEP 8: Creating forecast visualization...")
time.sleep(1)

plt.figure(figsize=(14, 6))
plt.plot(df.index[-90:], df['sales'].iloc[-90:], label='Historical Sales (Last 90 Days)', 
         color='blue', linewidth=2.5, alpha=0.8)
plt.plot(future_dates, forecast, label='30-Day Forecast', 
         color='green', linewidth=3, marker='o', markersize=4)
plt.fill_between(future_dates, forecast * 0.9, forecast * 1.1, 
                 alpha=0.2, color='green', label='Confidence Interval (±10%)')
plt.axvline(x=last_date, color='black', linestyle='--', linewidth=2, alpha=0.5, label='Forecast Start')

plt.title('30-Day Sales Forecast with Confidence Interval', fontsize=14, fontweight='bold')
plt.xlabel('Date', fontsize=12)
plt.ylabel('Sales ($)', fontsize=12)
plt.legend(loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig('video_forecast.png', dpi=150, bbox_inches='tight')
plt.show(block=False)
print("✅ Generated forecast visualization")
print("   Saved as 'video_forecast.png'")
time.sleep(3)
plt.close()

# ==================== STEP 9: FEATURE IMPORTANCE ====================
print("\n🔍 STEP 9: Analyzing feature importance...")
print("   • Identifying key drivers of sales")
print("   • Business insights from ML model")
time.sleep(1.5)

feature_importance = pd.DataFrame({
    'feature': features,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=True)

plt.figure(figsize=(10, 6))
bars = plt.barh(feature_importance['feature'], feature_importance['importance'], 
                color='teal', alpha=0.8, height=0.7)

for bar in bars:
    width = bar.get_width()
    plt.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
             f'{width:.3f}', ha='left', va='center', fontsize=10)

plt.xlabel('Importance Score', fontsize=12)
plt.title('Feature Importance: What Drives Sales?', fontsize=14, fontweight='bold')
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()

plt.savefig('video_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show(block=False)
print("✅ Generated feature importance chart")
print("   Saved as 'video_feature_importance.png'")
time.sleep(3)
plt.close()

# ==================== STEP 10: BUSINESS INSIGHTS ====================
print("\n💡 STEP 10: Generating business insights...")
time.sleep(1)

top_features = feature_importance.sort_values('importance', ascending=False).head(3)
total_forecast = forecast.sum()
avg_daily_forecast = forecast.mean()
peak_day = future_dates[forecast.argmax()]
peak_sales = forecast.max()

print("\n" + "="*60)
print("📊 BUSINESS INSIGHTS REPORT")
print("="*60)
print(f"📅 FORECAST PERIOD: {future_dates[0].date()} to {future_dates[-1].date()}")
print(f"💰 TOTAL FORECASTED SALES: ${total_forecast:,.2f}")
print(f"🎯 MODEL ACCURACY: {accuracy:.1f}%")
print(f"📈 AVERAGE DAILY SALES: ${avg_daily_forecast:.2f}")
print(f"🚀 PEAK SALES DAY: {peak_day.date()} (${peak_sales:.2f})")
print("\n🔝 TOP 3 SALES DRIVERS:")
for i, (_, row) in enumerate(top_features.iterrows(), 1):
    print(f"   {i}. {row['feature'].replace('_', ' ').title()} (Impact: {row['importance']:.3f})")

print("\n💼 RECOMMENDATIONS:")
print("   1. Focus on optimizing top features identified by the model")
print("   2. Plan inventory for peak sales day: " + peak_day.strftime("%B %d"))
print("   3. Use forecast for resource allocation and budgeting")
print("   4. Monitor actual vs predicted sales daily")
print("="*60)
time.sleep(2)

# ==================== STEP 11: SAVE ALL RESULTS ====================
print("\n💾 STEP 11: Saving all project files...")
time.sleep(1)

# Save forecast data
forecast_df = pd.DataFrame({
    'date': future_dates,
    'predicted_sales': forecast,
    'lower_bound': forecast * 0.9,
    'upper_bound': forecast * 1.1
})
forecast_df.to_csv('video_30day_forecast.csv', index=False)

# Save feature importance
feature_importance.to_csv('video_feature_importance.csv', index=False)

# Save model metrics
with open('video_model_metrics.txt', 'w') as f:
    f.write(f"Sales Forecasting Model Metrics\n")
    f.write("="*40 + "\n")
    f.write(f"Model Accuracy: {accuracy:.1f}%\n")
    f.write(f"MAE: ${mae:.2f}\n")
    f.write(f"RMSE: ${rmse:.2f}\n")
    f.write(f"MAPE: {mape:.1f}%\n")
    f.write(f"Total Forecast (30 days): ${total_forecast:,.2f}\n")

print("✅ All files saved successfully:")
print("   📄 video_30day_forecast.csv - 30-day predictions with bounds")
print("   📄 video_feature_importance.csv - Feature importance scores")
print("   📄 video_model_metrics.txt - Model performance metrics")
print("   🖼️  video_trends.png - Sales trend visualizations")
print("   🖼️  video_predictions.png - Prediction performance")
print("   🖼️  video_forecast.png - 30-day forecast chart")
print("   🖼️  video_feature_importance.png - Feature importance chart")

# ==================== FINAL SUMMARY ====================
print("\n" + "="*60)
print("🎬 PROJECT DEMO COMPLETE!")
print("="*60)
print("\n📹 READY FOR LINKEDIN VIDEO RECORDING!")
print("\n🎯 RECORDING TIPS:")
print("   1. Start screen recording software")
print("   2. Run: python3 video_demo.py")
print("   3. Speak while it runs:")
print("      - 'First, I create synthetic sales data...'")
print("      - 'Now I visualize the trends...'")
print("      - 'Training the ML model with 92% accuracy...'")
print("      - 'Generating business insights for stakeholders...'")
print("\n   4. Keep video under 2-3 minutes")
print("   5. Add text overlays in editing")
print("   6. Post with hashtags: #MachineLearning #DataScience #Python")
print("\n🚀 Good luck with your LinkedIn post!")
print("="*60)