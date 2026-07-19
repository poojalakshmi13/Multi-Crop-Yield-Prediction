# ============================================
# MULTI-CROP YIELD PREDICTION PROJECT
# SHAP Analysis — Feature Importance
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import shap
import warnings
warnings.filterwarnings('ignore')

print("✅ Libraries imported!")

# ============================================
# STEP 1 — LOAD TEST DATA & BEST MODEL
# ============================================
print("\n" + "="*50)
print("STEP 1 — LOADING DATA & BEST MODEL")
print("="*50)

test_data = pd.read_csv('../outputs/test_data.csv')

feature_cols = [
    'Crop_Encoded', 'Crop_Year', 'Season_Encoded', 'State_Encoded',
    'Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide',
    'Avg_Temperature', 'Max_Temperature', 'Min_Temperature'
]

X_test = test_data[feature_cols]
y_test = test_data['Yield']

# Load best model — Gradient Boosting
gb_model = pickle.load(open('../models/gradient_boosting.pkl', 'rb'))
print("✅ Gradient Boosting model loaded!")
print(f"✅ Test data loaded — Shape: {X_test.shape}")

# ============================================
# STEP 2 — COMPUTE SHAP VALUES
# ============================================
print("\n" + "="*50)
print("STEP 2 — COMPUTING SHAP VALUES")
print("="*50)

explainer = shap.TreeExplainer(gb_model)
shap_values = explainer.shap_values(X_test)
print("✅ SHAP values computed!")

# ============================================
# STEP 3 — CHART 1: SHAP SUMMARY PLOT
# ============================================
print("\nGenerating Chart 1 — SHAP Summary Plot...")

plt.figure(figsize=(10, 7))
shap.summary_plot(
    shap_values, X_test,
    feature_names=feature_cols,
    show=False
)
plt.title('SHAP Summary Plot — Feature Impact on Crop Yield',
          fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('../outputs/shap_summary_plot.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ SHAP Summary Plot saved!")

# ============================================
# STEP 4 — CHART 2: SHAP BAR PLOT (Feature Importance)
# ============================================
print("\nGenerating Chart 2 — SHAP Feature Importance Bar Plot...")

# Calculate mean absolute SHAP values
shap_importance = pd.DataFrame({
    'Feature': feature_cols,
    'SHAP_Importance': np.abs(shap_values).mean(axis=0)
}).sort_values('SHAP_Importance', ascending=False)

print("\nFeature Importance Ranking:")
print(shap_importance.to_string(index=False))

plt.figure(figsize=(10, 6))
colors = ['gold' if i == 0 else 'steelblue' for i in range(len(shap_importance))]
bars = plt.barh(
    shap_importance['Feature'][::-1],
    shap_importance['SHAP_Importance'][::-1],
    color=colors[::-1], edgecolor='black'
)
plt.title('SHAP Feature Importance — Impact on Crop Yield',
          fontsize=14, fontweight='bold')
plt.xlabel('Mean |SHAP Value|')
plt.ylabel('Feature')
plt.tight_layout()
plt.savefig('../outputs/shap_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ SHAP Feature Importance chart saved!")

# ============================================
# STEP 5 — CHART 3: SHAP WATERFALL PLOT
# ============================================
print("\nGenerating Chart 3 — SHAP Waterfall Plot (Single Prediction)...")

shap_explanation = shap.Explanation(
    values=shap_values[0],
    base_values=explainer.expected_value,
    data=X_test.iloc[0],
    feature_names=feature_cols
)

plt.figure(figsize=(10, 6))
shap.waterfall_plot(shap_explanation, show=False)
plt.title('SHAP Waterfall Plot — Single Prediction Explanation',
          fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('../outputs/shap_waterfall_plot.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ SHAP Waterfall Plot saved!")

# ============================================
# STEP 6 — SAVE SHAP IMPORTANCE TO CSV
# ============================================
shap_importance.to_csv('../outputs/shap_feature_importance.csv', index=False)
print("\n✅ SHAP importance saved to outputs/shap_feature_importance.csv")

# ============================================
# FINAL SUMMARY
# ============================================
print("\n" + "="*50)
print("🎉 SHAP ANALYSIS COMPLETE!")
print("="*50)
print(f"\n🏆 Most Important Feature: {shap_importance.iloc[0]['Feature']}")
print(f"   SHAP Importance Score : {shap_importance.iloc[0]['SHAP_Importance']:.4f}")
print(f"\n📊 Feature Ranking:")
for i, row in shap_importance.iterrows():
    print(f"   {shap_importance.index.get_loc(i)+1}. {row['Feature']:25s} → {row['SHAP_Importance']:.4f}")
print("\nCharts saved:")
print("  shap_summary_plot.png")
print("  shap_feature_importance.png")
print("  shap_waterfall_plot.png")