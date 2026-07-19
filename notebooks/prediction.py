# ============================================
# MULTI-CROP YIELD PREDICTION PROJECT
# Crop Yield Prediction Script
# ============================================

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

print("="*55)
print("🌾 MULTI-CROP YIELD PREDICTION SYSTEM")
print("="*55)
print("Using Best Model: Gradient Boosting (R² = 0.7418)")
print("="*55)

# ============================================
# STEP 1 — LOAD BEST MODEL
# ============================================
gb_model = pickle.load(open('../models/gradient_boosting.pkl', 'rb'))
print("✅ Model loaded successfully!")

# ============================================
# STEP 2 — CROP & STATE ENCODINGS
# ============================================
# These are the exact encodings from LabelEncoder
crop_encoding = {
    'Arecanut': 0, 'Arhar/Tur': 1, 'Bajra': 2, 'Banana': 3,
    'Barley': 4, 'Black pepper': 5, 'Cardamom': 6, 'Cashewnut': 7,
    'Castor seed': 8, 'Coconut': 9, 'Coriander': 10, 'Cotton(lint)': 11,
    'Cowpea(Lobia)': 12, 'Dry chillies': 13, 'Garlic': 14, 'Ginger': 15,
    'Gram': 16, 'Groundnut': 17, 'Guar seed': 18, 'Horse-gram': 19,
    'Jowar': 20, 'Jute': 21, 'Khesari': 22, 'Linseed': 23,
    'Maize': 24, 'Masoor': 25, 'Mesta': 26, 'Moong(Green Gram)': 27,
    'Moth': 28, 'Niger seed': 29, 'Oilseeds total': 30, 'Onion': 31,
    'Other Cereals': 32, 'Other Kharif pulses': 33, 'Other Summer Pulses': 34,
    'Other  Rabi pulses': 35, 'Peas & beans (Pulses)': 36,
    'Potato': 37, 'Ragi': 38, 'Rapeseed &Mustard': 39, 'Rice': 40,
    'Safflower': 41, 'Sannhamp': 42, 'Sesamum': 43, 'Small millets': 44,
    'Soyabean': 45, 'Sugarcane': 46, 'Sunflower': 47, 'Sweet potato': 48,
    'Tapioca': 49, 'Tobacco': 50, 'Turmeric': 51, 'Urad': 52,
    'Wheat': 53, 'other oilseeds': 54
}

season_encoding = {
    'Autumn': 0, 'Kharif': 1, 'Rabi': 2,
    'Summer': 3, 'Whole Year': 4, 'Winter': 5
}

state_encoding = {
    'Andhra Pradesh': 0, 'Arunachal Pradesh': 1, 'Assam': 2,
    'Bihar': 3, 'Chhattisgarh': 4, 'Delhi': 5, 'Goa': 6,
    'Gujarat': 7, 'Haryana': 8, 'Himachal Pradesh': 9,
    'Jammu and Kashmir': 10, 'Jharkhand': 11, 'Karnataka': 12,
    'Kerala': 13, 'Madhya Pradesh': 14, 'Maharashtra': 15,
    'Manipur': 16, 'Meghalaya': 17, 'Mizoram': 18, 'Nagaland': 19,
    'Odisha': 20, 'Puducherry': 21, 'Punjab': 22, 'Sikkim': 23,
    'Tamil Nadu': 24, 'Telangana': 25, 'Tripura': 26,
    'Uttar Pradesh': 27, 'Uttarakhand': 28, 'West Bengal': 29
}

# ============================================
# STEP 3 — SHOW AVAILABLE OPTIONS
# ============================================
print("\n📋 AVAILABLE OPTIONS:")
print(f"Crops   : {', '.join(list(crop_encoding.keys())[:10])}... and more")
print(f"Seasons : {', '.join(season_encoding.keys())}")
print(f"States  : {', '.join(list(state_encoding.keys())[:5])}... and more")

# ============================================
# STEP 4 — SAMPLE PREDICTIONS
# ============================================
print("\n" + "="*55)
print("📊 SAMPLE PREDICTIONS")
print("="*55)

sample_inputs = [
    {
        'Crop': 'Rice', 'Crop_Year': 2020, 'Season': 'Kharif',
        'State': 'Tamil Nadu', 'Area': 0.05,
        'Annual_Rainfall': 0.6, 'Fertilizer': 0.4,
        'Pesticide': 0.3, 'Avg_Temperature': 0.7,
        'Max_Temperature': 0.8, 'Min_Temperature': 0.5
    },
    {
        'Crop': 'Wheat', 'Crop_Year': 2019, 'Season': 'Rabi',
        'State': 'Punjab', 'Area': 0.08,
        'Annual_Rainfall': 0.4, 'Fertilizer': 0.6,
        'Pesticide': 0.5, 'Avg_Temperature': 0.4,
        'Max_Temperature': 0.5, 'Min_Temperature': 0.3
    },
    {
        'Crop': 'Maize', 'Crop_Year': 2018, 'Season': 'Kharif',
        'State': 'Karnataka', 'Area': 0.03,
        'Annual_Rainfall': 0.7, 'Fertilizer': 0.3,
        'Pesticide': 0.2, 'Avg_Temperature': 0.6,
        'Max_Temperature': 0.7, 'Min_Temperature': 0.4
    }
]

for i, sample in enumerate(sample_inputs, 1):
    crop_enc    = crop_encoding[sample['Crop']]
    season_enc  = season_encoding[sample['Season']]
    state_enc   = state_encoding[sample['State']]

    input_data = np.array([[
        crop_enc, sample['Crop_Year'], season_enc, state_enc,
        sample['Area'], sample['Annual_Rainfall'],
        sample['Fertilizer'], sample['Pesticide'],
        sample['Avg_Temperature'], sample['Max_Temperature'],
        sample['Min_Temperature']
    ]])

    predicted_yield = gb_model.predict(input_data)[0]

    print(f"\nSample {i}:")
    print(f"  Crop    : {sample['Crop']}")
    print(f"  State   : {sample['State']}")
    print(f"  Season  : {sample['Season']}")
    print(f"  Year    : {sample['Crop_Year']}")
    print(f"  📈 Predicted Yield: {predicted_yield:.4f} tonnes/hectare")

# ============================================
# FINAL SUMMARY
# ============================================
print("\n" + "="*55)
print("🎉 PREDICTION SYSTEM WORKING SUCCESSFULLY!")
print("="*55)
print("Best Model     : Gradient Boosting")
print("R² Score       : 0.7418 (74.18%)")
print("RMSE           : 0.4365")
print("MAE            : 0.2824")
print("\nThis prediction system can predict yield for:")
print("  ✅ 55 different crops")
print("  ✅ 30 Indian states")
print("  ✅ 6 seasons")
print("  ✅ Years 1997–2020")