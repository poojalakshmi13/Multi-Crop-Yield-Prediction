# ============================================
# MULTI-CROP YIELD PREDICTION PROJECT
# Data Exploration
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("✅ All libraries imported successfully!")

# LOAD DATASET
df = pd.read_csv('../dataset/crop_yield.csv')
print("✅ Dataset loaded successfully!")

print("\n" + "="*50)
print("DATASET SHAPE")
print("="*50)
print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")

print("\n" + "="*50)
print("COLUMN NAMES & DATA TYPES")
print("="*50)
print(df.dtypes)

print("\n" + "="*50)
print("FIRST 5 ROWS")
print("="*50)
print(df.head())

print("\n" + "="*50)
print("BASIC STATISTICS")
print("="*50)
print(df.describe())

print("\n" + "="*50)
print("MISSING VALUES")
print("="*50)
print(df.isnull().sum())
print(f"Total missing values: {df.isnull().sum().sum()}")

print("\n" + "="*50)
print("UNIQUE VALUE COUNTS")
print("="*50)
for col in df.columns:
    print(f"{col}: {df[col].nunique()} unique values")

print("\n" + "="*50)
print("UNIQUE CROPS")
print("="*50)
print(df['Crop'].unique())

print("\n" + "="*50)
print("UNIQUE SEASONS")
print("="*50)
print(df['Season'].unique())

print("\n" + "="*50)
print("UNIQUE STATES")
print("="*50)
print(df['State'].unique())

print("\n" + "="*50)
print("YEAR RANGE")
print("="*50)
print(f"From {df['Crop_Year'].min()} to {df['Crop_Year'].max()}")