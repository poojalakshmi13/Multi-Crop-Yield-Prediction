# ============================================
# MULTI-CROP YIELD PREDICTION PROJECT
# Data Cleaning & Preprocessing
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

print("✅ Libraries imported!")

# ============================================
# STEP 1 — LOAD DATASET
# ============================================
df = pd.read_csv('../dataset/crop_yield.csv')
print(f"✅ Dataset loaded — Shape: {df.shape}")
print(f"Original rows: {len(df)}")

# ============================================
# STEP 2 — FIX WHITESPACE ISSUES
# ============================================
print("\n" + "="*50)
print("STEP 2 — FIXING WHITESPACE ISSUES")
print("="*50)

# Strip whitespace from Season column
df['Season'] = df['Season'].str.strip()
print("✅ Season whitespace fixed!")
print("Seasons after fix:", df['Season'].unique())

# Strip whitespace from all Crop names
df['Crop'] = df['Crop'].str.strip()
print("✅ Crop whitespace fixed!")

# Strip whitespace from State column (safety check)
df['State'] = df['State'].str.strip()
print("✅ State whitespace fixed!")

# ============================================
# STEP 3 — REMOVE DUPLICATE ROWS
# ============================================
print("\n" + "="*50)
print("STEP 3 — REMOVING DUPLICATES")
print("="*50)

before = len(df)
df.drop_duplicates(inplace=True)
after = len(df)
print(f"Rows before: {before}")
print(f"Rows after : {after}")
print(f"Duplicates removed: {before - after}")

# ============================================
# STEP 4 — REMOVE OUTLIERS (IQR METHOD)
# ============================================
print("\n" + "="*50)
print("STEP 4 — REMOVING OUTLIERS (IQR METHOD)")
print("="*50)

def remove_outliers(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    before = len(df)
    df = df[(df[column] >= lower) & (df[column] <= upper)]
    after = len(df)
    print(f"{column}: removed {before - after} outliers | Range: [{lower:.2f} to {upper:.2f}]")
    return df

# Apply outlier removal on numerical columns
numerical_cols = ['Yield', 'Area', 'Production', 'Fertilizer', 'Pesticide', 'Annual_Rainfall']
for col in numerical_cols:
    df = remove_outliers(df, col)

print(f"\n✅ Rows after outlier removal: {len(df)}")

# ============================================
# STEP 5 — ENCODE CATEGORICAL COLUMNS
# ============================================
print("\n" + "="*50)
print("STEP 5 — ENCODING CATEGORICAL COLUMNS")
print("="*50)

le = LabelEncoder()

df['Crop_Encoded'] = le.fit_transform(df['Crop'])
print("✅ Crop encoded!")

df['Season_Encoded'] = le.fit_transform(df['Season'])
print("✅ Season encoded!")

df['State_Encoded'] = le.fit_transform(df['State'])
print("✅ State encoded!")

# ============================================
# STEP 6 — NORMALIZE NUMERICAL COLUMNS
# ============================================
print("\n" + "="*50)
print("STEP 6 — NORMALIZING NUMERICAL COLUMNS")
print("="*50)

scaler = MinMaxScaler()

cols_to_scale = ['Area', 'Production', 'Annual_Rainfall', 
                 'Fertilizer', 'Pesticide',
                 'Avg_Temperature', 'Max_Temperature', 'Min_Temperature']

df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
print(f"✅ Normalized columns: {cols_to_scale}")

# ============================================
# STEP 7 — FINAL CLEANED DATASET SUMMARY
# ============================================
print("\n" + "="*50)
print("STEP 7 — FINAL CLEANED DATASET SUMMARY")
print("="*50)
print(f"Final Shape     : {df.shape}")
print(f"Total Rows      : {len(df)}")
print(f"Total Columns   : {len(df.columns)}")
print(f"Missing Values  : {df.isnull().sum().sum()}")
print("\nColumn List:")
print(df.columns.tolist())
print("\nFirst 5 rows of cleaned dataset:")
print(df.head())

# ============================================
# STEP 8 — SAVE CLEANED DATASET
# ============================================
df.to_csv('../outputs/cleaned_crop_yield.csv', index=False)
print("\n✅ Cleaned dataset saved to outputs/cleaned_crop_yield.csv!")
print("\n🎉 DATA CLEANING COMPLETE!")