# ============================================
# MULTI-CROP YIELD PREDICTION PROJECT
# Feature Engineering
# ============================================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

print("✅ Libraries imported!")

# ============================================
# STEP 1 — LOAD CLEANED DATASET
# ============================================
df = pd.read_csv('../outputs/cleaned_crop_yield.csv')
print(f"✅ Cleaned dataset loaded — Shape: {df.shape}")

# ============================================
# STEP 2 — SELECT FEATURES & TARGET
# ============================================
print("\n" + "="*50)
print("STEP 2 — SELECTING FEATURES & TARGET")
print("="*50)

# Input Features (X)
feature_cols = [
    'Crop_Encoded',
    'Crop_Year',
    'Season_Encoded',
    'State_Encoded',
    'Area',
    'Annual_Rainfall',
    'Fertilizer',
    'Pesticide',
    'Avg_Temperature',
    'Max_Temperature',
    'Min_Temperature'
]

# Target Variable (y)
target_col = 'Yield'

X = df[feature_cols]
y = df[target_col]

print(f"Input Features (X) shape : {X.shape}")
print(f"Target Variable (y) shape: {y.shape}")
print(f"\nFeatures selected: {feature_cols}")
print(f"Target variable  : {target_col}")

# ============================================
# STEP 3 — CHECK FEATURE STATISTICS
# ============================================
print("\n" + "="*50)
print("STEP 3 — FEATURE STATISTICS")
print("="*50)
print(X.describe())

# ============================================
# STEP 4 — TRAIN TEST SPLIT (80% Train, 20% Test)
# ============================================
print("\n" + "="*50)
print("STEP 4 — TRAIN TEST SPLIT")
print("="*50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print(f"Total samples    : {len(X)}")
print(f"Training samples : {len(X_train)} (80%)")
print(f"Testing samples  : {len(X_test)} (20%)")

# ============================================
# STEP 5 — SAVE TRAIN & TEST SETS
# ============================================
print("\n" + "="*50)
print("STEP 5 — SAVING TRAIN & TEST SETS")
print("="*50)

# Combine X and y for saving
train_data = X_train.copy()
train_data['Yield'] = y_train

test_data = X_test.copy()
test_data['Yield'] = y_test

train_data.to_csv('../outputs/train_data.csv', index=False)
test_data.to_csv('../outputs/test_data.csv', index=False)

print("✅ Training data saved to outputs/train_data.csv")
print("✅ Testing data saved  to outputs/test_data.csv")

# ============================================
# STEP 6 — FINAL SUMMARY
# ============================================
print("\n" + "="*50)
print("FEATURE ENGINEERING SUMMARY")
print("="*50)
print(f"Total Features     : {len(feature_cols)}")
print(f"Target Variable    : {target_col}")
print(f"Training Set Size  : {len(X_train)} rows")
print(f"Testing Set Size   : {len(X_test)} rows")
print(f"Train/Test Split   : 80% / 20%")
print("\n🎉 FEATURE ENGINEERING COMPLETE!")