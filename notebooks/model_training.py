# ============================================
# MULTI-CROP YIELD PREDICTION PROJECT
# Model Training — All 5 ML Models
# ============================================

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.linear_model import Lasso
from xgboost import XGBRegressor
from sklearn.model_selection import KFold, cross_val_score, GridSearchCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import pickle
import warnings
warnings.filterwarnings('ignore')

print("✅ Libraries imported!")

# ============================================
# STEP 1 — LOAD TRAIN & TEST DATA
# ============================================
print("\n" + "="*50)
print("STEP 1 — LOADING TRAIN & TEST DATA")
print("="*50)

train_data = pd.read_csv('../outputs/train_data.csv')
test_data = pd.read_csv('../outputs/test_data.csv')

feature_cols = [
    'Crop_Encoded', 'Crop_Year', 'Season_Encoded', 'State_Encoded',
    'Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide',
    'Avg_Temperature', 'Max_Temperature', 'Min_Temperature'
]

X_train = train_data[feature_cols]
y_train = train_data['Yield']
X_test = test_data[feature_cols]
y_test = test_data['Yield']

print(f"✅ Training set: {X_train.shape}")
print(f"✅ Testing set : {X_test.shape}")

# ============================================
# STEP 2 — DEFINE EVALUATION FUNCTION
# ============================================
def evaluate_model(name, y_test, y_pred):
    r2   = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    print(f"\n{'='*50}")
    print(f"Model: {name}")
    print(f"{'='*50}")
    print(f"R² Score : {r2:.4f}  ({r2*100:.2f}%)")
    print(f"RMSE     : {rmse:.4f}")
    print(f"MAE      : {mae:.4f}")
    return {'Model': name, 'R2': round(r2, 4), 'RMSE': round(rmse, 4), 'MAE': round(mae, 4)}

results = []

# ============================================
# STEP 3 — MODEL 1: RANDOM FOREST
# ============================================
print("\n" + "="*50)
print("TRAINING MODEL 1 — RANDOM FOREST")
print("="*50)

rf_params = {
    'n_estimators': [100, 200],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5]
}
rf = GridSearchCV(
    RandomForestRegressor(random_state=42),
    rf_params, cv=5, scoring='r2', n_jobs=-1
)
rf.fit(X_train, y_train)
rf_best = rf.best_estimator_
rf_pred = rf_best.predict(X_test)
print(f"Best Params: {rf.best_params_}")
results.append(evaluate_model("Random Forest", y_test, rf_pred))
pickle.dump(rf_best, open('../models/random_forest.pkl', 'wb'))
print("✅ Random Forest model saved!")

# ============================================
# STEP 4 — MODEL 2: SVM
# ============================================
print("\n" + "="*50)
print("TRAINING MODEL 2 — SVM")
print("="*50)

svm_params = {
    'C': [0.1, 1, 10],
    'kernel': ['rbf', 'linear'],
    'epsilon': [0.1, 0.2]
}
svm = GridSearchCV(
    SVR(),
    svm_params, cv=5, scoring='r2', n_jobs=-1
)
svm.fit(X_train, y_train)
svm_best = svm.best_estimator_
svm_pred = svm_best.predict(X_test)
print(f"Best Params: {svm.best_params_}")
results.append(evaluate_model("SVM", y_test, svm_pred))
pickle.dump(svm_best, open('../models/svm.pkl', 'wb'))
print("✅ SVM model saved!")

# ============================================
# STEP 5 — MODEL 3: LASSO
# ============================================
print("\n" + "="*50)
print("TRAINING MODEL 3 — LASSO")
print("="*50)

lasso_params = {
    'alpha': [0.001, 0.01, 0.1, 1.0, 10.0]
}
lasso = GridSearchCV(
    Lasso(random_state=42, max_iter=10000),
    lasso_params, cv=5, scoring='r2', n_jobs=-1
)
lasso.fit(X_train, y_train)
lasso_best = lasso.best_estimator_
lasso_pred = lasso_best.predict(X_test)
print(f"Best Params: {lasso.best_params_}")
results.append(evaluate_model("LASSO", y_test, lasso_pred))
pickle.dump(lasso_best, open('../models/lasso.pkl', 'wb'))
print("✅ LASSO model saved!")

# ============================================
# STEP 6 — MODEL 4: XGBOOST
# ============================================
print("\n" + "="*50)
print("TRAINING MODEL 4 — XGBOOST")
print("="*50)

xgb_params = {
    'n_estimators': [100, 200],
    'max_depth': [3, 6, 10],
    'learning_rate': [0.01, 0.1, 0.3]
}
xgb = GridSearchCV(
    XGBRegressor(random_state=42),
    xgb_params, cv=5, scoring='r2', n_jobs=-1
)
xgb.fit(X_train, y_train)
xgb_best = xgb.best_estimator_
xgb_pred = xgb_best.predict(X_test)
print(f"Best Params: {xgb.best_params_}")
results.append(evaluate_model("XGBoost", y_test, xgb_pred))
pickle.dump(xgb_best, open('../models/xgboost.pkl', 'wb'))
print("✅ XGBoost model saved!")

# ============================================
# STEP 7 — MODEL 5: GRADIENT BOOSTING
# ============================================
print("\n" + "="*50)
print("TRAINING MODEL 5 — GRADIENT BOOSTING")
print("="*50)

gb_params = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2]
}
gb = GridSearchCV(
    GradientBoostingRegressor(random_state=42),
    gb_params, cv=5, scoring='r2', n_jobs=-1
)
gb.fit(X_train, y_train)
gb_best = gb.best_estimator_
gb_pred = gb_best.predict(X_test)
print(f"Best Params: {gb.best_params_}")
results.append(evaluate_model("Gradient Boosting", y_test, gb_pred))
pickle.dump(gb_best, open('../models/gradient_boosting.pkl', 'wb'))
print("✅ Gradient Boosting model saved!")

# ============================================
# STEP 8 — K-FOLD CROSS VALIDATION
# ============================================
print("\n" + "="*50)
print("STEP 8 — K-FOLD CROSS VALIDATION (k=5)")
print("="*50)

kfold_models = {
    'Random Forest'      : rf_best,
    'SVM'                : svm_best,
    'LASSO'              : lasso_best,
    'XGBoost'            : xgb_best,
    'Gradient Boosting'  : gb_best
}

kf = KFold(n_splits=5, shuffle=True, random_state=42)

for name, model in kfold_models.items():
    scores = cross_val_score(model, X_train, y_train, cv=kf, scoring='r2')
    print(f"{name:25s} | Mean R²: {scores.mean():.4f} | Std: {scores.std():.4f}")

# ============================================
# STEP 9 — MODEL COMPARISON TABLE
# ============================================
print("\n" + "="*50)
print("STEP 9 — FINAL MODEL COMPARISON")
print("="*50)

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('R2', ascending=False).reset_index(drop=True)
results_df.index += 1
print(results_df.to_string())

results_df.to_csv('../outputs/model_comparison.csv', index=False)
print("\n✅ Model comparison saved to outputs/model_comparison.csv")
print("\n🎉 ALL 5 MODELS TRAINED SUCCESSFULLY!")
print(f"\n🏆 Best Model: {results_df.iloc[0]['Model']} with R² = {results_df.iloc[0]['R2']}")