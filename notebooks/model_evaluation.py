# ============================================
# MULTI-CROP YIELD PREDICTION PROJECT
# Model Evaluation & Comparison
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print("✅ Libraries imported!")

# ============================================
# STEP 1 — LOAD TEST DATA
# ============================================
print("\n" + "="*50)
print("STEP 1 — LOADING TEST DATA")
print("="*50)

test_data = pd.read_csv('../outputs/test_data.csv')

feature_cols = [
    'Crop_Encoded', 'Crop_Year', 'Season_Encoded', 'State_Encoded',
    'Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide',
    'Avg_Temperature', 'Max_Temperature', 'Min_Temperature'
]

X_test = test_data[feature_cols]
y_test = test_data['Yield']

print(f"✅ Test data loaded — Shape: {X_test.shape}")

# ============================================
# STEP 2 — LOAD ALL 5 SAVED MODELS
# ============================================
print("\n" + "="*50)
print("STEP 2 — LOADING SAVED MODELS")
print("="*50)

rf    = pickle.load(open('../models/random_forest.pkl', 'rb'))
svm   = pickle.load(open('../models/svm.pkl', 'rb'))
lasso = pickle.load(open('../models/lasso.pkl', 'rb'))
xgb   = pickle.load(open('../models/xgboost.pkl', 'rb'))
gb    = pickle.load(open('../models/gradient_boosting.pkl', 'rb'))

print("✅ All 5 models loaded!")

# ============================================
# STEP 3 — PREDICT WITH ALL MODELS
# ============================================
print("\n" + "="*50)
print("STEP 3 — GENERATING PREDICTIONS")
print("="*50)

predictions = {
    'Random Forest'    : rf.predict(X_test),
    'SVM'              : svm.predict(X_test),
    'LASSO'            : lasso.predict(X_test),
    'XGBoost'          : xgb.predict(X_test),
    'Gradient Boosting': gb.predict(X_test)
}

print("✅ Predictions generated for all 5 models!")

# ============================================
# STEP 4 — EVALUATE ALL MODELS
# ============================================
print("\n" + "="*50)
print("STEP 4 — MODEL EVALUATION RESULTS")
print("="*50)

results = []
for name, y_pred in predictions.items():
    r2   = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    results.append({
        'Model': name,
        'R2_Score': round(r2, 4),
        'R2_Percent': f"{r2*100:.2f}%",
        'RMSE': round(rmse, 4),
        'MAE': round(mae, 4)
    })
    print(f"\n{name}")
    print(f"  R² Score : {r2:.4f} ({r2*100:.2f}%)")
    print(f"  RMSE     : {rmse:.4f}")
    print(f"  MAE      : {mae:.4f}")

# ============================================
# STEP 5 — MODEL COMPARISON TABLE
# ============================================
print("\n" + "="*50)
print("STEP 5 — FINAL COMPARISON TABLE")
print("="*50)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('R2_Score', ascending=False).reset_index(drop=True)
results_df.index += 1
print(results_df.to_string())

# ============================================
# STEP 6 — CHART 1: R² SCORE COMPARISON
# ============================================
print("\nGenerating Chart — R² Score Comparison...")

colors = ['gold' if i == 0 else 'steelblue' for i in range(len(results_df))]

plt.figure(figsize=(10, 5))
bars = plt.bar(results_df['Model'], results_df['R2_Score'],
               color=colors, edgecolor='black')
plt.title('Model Comparison — R² Score', fontsize=14, fontweight='bold')
plt.xlabel('Model')
plt.ylabel('R² Score')
plt.ylim(0, 1)
for bar, val in zip(bars, results_df['R2_Score']):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
             f'{val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig('../outputs/eval_r2_comparison.png', dpi=150)
plt.show()
print("✅ R² comparison chart saved!")

# ============================================
# STEP 7 — CHART 2: RMSE COMPARISON
# ============================================
print("\nGenerating Chart — RMSE Comparison...")

plt.figure(figsize=(10, 5))
bars = plt.bar(results_df['Model'], results_df['RMSE'],
               color='tomato', edgecolor='black')
plt.title('Model Comparison — RMSE (Lower is Better)', fontsize=14, fontweight='bold')
plt.xlabel('Model')
plt.ylabel('RMSE')
for bar, val in zip(bars, results_df['RMSE']):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
             f'{val:.4f}', ha='center', va='bottom', fontsize=10)
plt.tight_layout()
plt.savefig('../outputs/eval_rmse_comparison.png', dpi=150)
plt.show()
print("✅ RMSE comparison chart saved!")

# ============================================
# STEP 8 — CHART 3: ACTUAL VS PREDICTED
# ============================================
print("\nGenerating Chart — Actual vs Predicted (Best Model)...")

best_model_name = results_df.iloc[0]['Model']
best_pred = predictions[best_model_name]

plt.figure(figsize=(8, 6))
plt.scatter(y_test, best_pred, alpha=0.5, color='green', s=15)
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--', linewidth=2, label='Perfect Prediction')
plt.title(f'Actual vs Predicted Yield — {best_model_name}',
          fontsize=14, fontweight='bold')
plt.xlabel('Actual Yield')
plt.ylabel('Predicted Yield')
plt.legend()
plt.tight_layout()
plt.savefig('../outputs/eval_actual_vs_predicted.png', dpi=150)
plt.show()
print("✅ Actual vs Predicted chart saved!")

# ============================================
# STEP 9 — SAVE FINAL RESULTS
# ============================================
results_df.to_csv('../outputs/final_model_results.csv', index=False)
print("\n✅ Final results saved to outputs/final_model_results.csv")

# ============================================
# FINAL SUMMARY
# ============================================
print("\n" + "="*50)
print("🎉 MODEL EVALUATION COMPLETE!")
print("="*50)
print(f"🏆 Best Model  : {results_df.iloc[0]['Model']}")
print(f"📈 Best R²     : {results_df.iloc[0]['R2_Score']} ({results_df.iloc[0]['R2_Percent']})")
print(f"📉 Best RMSE   : {results_df.iloc[0]['RMSE']}")
print(f"📉 Best MAE    : {results_df.iloc[0]['MAE']}")
print("\nCharts saved:")
print("  eval_r2_comparison.png")
print("  eval_rmse_comparison.png")
print("  eval_actual_vs_predicted.png")