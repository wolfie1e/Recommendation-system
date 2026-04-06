import pandas as pd
import numpy as np
import os
import joblib
import time

from sklearn.model_selection import KFold, cross_val_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score

input_dir = "preprocessed_data"
output_dir = "trained_models"
os.makedirs(output_dir, exist_ok=True)

# 1. LOAD PREPROCESSED DATA

print("Loading preprocessed datasets...")
X_train = pd.read_csv(os.path.join(input_dir, "X_train.csv"))
y_train = pd.read_csv(os.path.join(input_dir, "y_train.csv")).values.ravel()

X_val = pd.read_csv(os.path.join(input_dir, "X_val.csv"))
y_val = pd.read_csv(os.path.join(input_dir, "y_val.csv")).values.ravel()

X_test = pd.read_csv(os.path.join(input_dir, "X_test.csv"))
y_test = pd.read_csv(os.path.join(input_dir, "y_test.csv")).values.ravel()

# 2. DEFINE STRONGLY REGULARIZED MODELS

models = {
    # high alpha to force Ridge to ignore weak, noisy features
    "Ridge Regression": Ridge(alpha=100.0),
    
    #  depth 5 and 10 samples per leaf to stop noise memorization
    "Random Forest": RandomForestRegressor(
        n_estimators=200, 
        max_depth=5, 
        min_samples_leaf=10, 
        random_state=42, 
        n_jobs=-1
    ),
    
    # Added L2 regularization (reg_lambda) and row/column sampling to force XGBoost to generalize
    "XGBoost": XGBRegressor(
        n_estimators=200, 
        learning_rate=0.05, 
        max_depth=4, 
        subsample=0.8, 
        colsample_bytree=0.8, 
        reg_lambda=10, 
        random_state=42, 
        n_jobs=-1
    )
}


# 3. K-FOLD CROSS-VALIDATION (ON TRAIN SET)

print("\n" + "="*80)
print("PHASE 1: 5-Fold Cross-Validation (Training Set)")
print("="*80)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    cv_scores = cross_val_score(model, X_train, y_train, cv=kf, scoring='r2', n_jobs=-1)
    print(f"{name:20s} | CV R² Score: {cv_scores.mean():.4f} (± {cv_scores.std():.4f})")


# 4. TRAIN vs VALIDATION EVALUATION

print("\n" + "="*80)
print("PHASE 2: Train vs Validation Performance")
print("="*80)

best_val_r2 = -float('inf')
best_model_name = ""
best_model_instance = None

for name, model in models.items():
    start_time = time.time()
    
    model.fit(X_train, y_train)
    
    train_preds = model.predict(X_train)
    val_preds = model.predict(X_val)
    
    train_r2 = r2_score(y_train, train_preds)
    val_r2 = r2_score(y_val, val_preds)
    
    train_rmse = np.sqrt(mean_squared_error(y_train, train_preds))
    val_rmse = np.sqrt(mean_squared_error(y_val, val_preds))
    print(f"{name:20s} | Train R²: {train_r2: 7.4f} | Val R²: {val_r2: 7.4f} | Train RMSE: {train_rmse: 7.4f} | Val RMSE: {val_rmse: 7.4f}")
    
    if val_r2 > best_val_r2:
        best_val_r2 = val_r2
        best_model_name = name
        best_model_instance = model

print(f"\nBest Model Selected: {best_model_name} (Val R² = {best_val_r2:.4f})")

# 5. FINAL TEST EVALUATION

print("\n" + "="*80)
print(f"PHASE 3: Final Test Evaluation (Using {best_model_name})")
print("="*80)

test_preds = best_model_instance.predict(X_test)
test_r2 = r2_score(y_test, test_preds)
test_rmse = np.sqrt(mean_squared_error(y_test, test_preds))

print(f"Final Test R² Score : {test_r2:.4f}")
print(f"Final Test RMSE     : {test_rmse:.4f}")