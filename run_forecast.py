# Run everything from start to finish
print("Starting sales forecasting pipeline...")

# Step 1: Create dataset (if needed)
exec(open('create_dataset.py').read())

# Step 2: Run notebook cells programmatically
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import joblib

print("Loading data...")
df = pd.read_csv('sales_data.csv')
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

# ... add all the code from your notebook here ...

print("✅ Pipeline complete!")