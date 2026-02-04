import pandas as pd
import numpy as np
from datetime import datetime

# Create synthetic sales data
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

# Save to CSV
df.to_csv('sales_data.csv', index=False)
print("✅ Dataset created: sales_data.csv")
print(f"Shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())