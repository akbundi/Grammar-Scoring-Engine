import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr
import matplotlib.pyplot as plt

print("=== MODEL EVALUATION ON VALIDATION SET ===\n")

# Get best model based on CV RMSE (Ridge with alpha=100)
print(f"Best Model: Ridge Regression (α=100)")
print(f"  • Selected based on lowest CV RMSE: {best_cv_rmse:.4f}")

# Create validation split (20% of training data for final evaluation)
from sklearn.model_selection import train_test_split

X_train_eval, X_val_eval, y_train_eval, y_val_eval = train_test_split(
    X_train_scaled, y_train, test_size=0.2, random_state=42
)

print(f"\n✓ Training set: {X_train_eval.shape[0]} samples")
print(f"✓ Validation set: {X_val_eval.shape[0]} samples")

# Retrain best model on training split
best_ridge.fit(X_train_eval, y_train_eval)
val_predictions = best_ridge.predict(X_val_eval)

# Calculate comprehensive metrics
val_rmse = np.sqrt(mean_squared_error(y_val_eval, val_predictions))
val_mae = mean_absolute_error(y_val_eval, val_predictions)
val_r2 = r2_score(y_val_eval, val_predictions)
val_pearson_r, val_pearson_p = pearsonr(y_val_eval, val_predictions)

print(f"\n=== VALIDATION SET METRICS ===")
print(f"{'='*60}")
print(f"RMSE (Root Mean Squared Error): {val_rmse:.4f}")
print(f"MAE (Mean Absolute Error):      {val_mae:.4f}")
print(f"R² (Coefficient of Determination): {val_r2:.4f}")
print(f"Pearson Correlation:            {val_pearson_r:.4f} (p={val_pearson_p:.2e})")
print(f"{'='*60}")

# Calculate residuals
val_residuals = y_val_eval - val_predictions

# Additional metrics
print(f"\n=== ADDITIONAL STATISTICS ===")
print(f"Mean Residual: {np.mean(val_residuals):.4f}")
print(f"Std Residual:  {np.std(val_residuals):.4f}")
print(f"Min Residual:  {np.min(val_residuals):.4f}")
print(f"Max Residual:  {np.max(val_residuals):.4f}")

# Error distribution
within_05 = np.sum(np.abs(val_residuals) < 0.5) / len(val_residuals) * 100
within_10 = np.sum(np.abs(val_residuals) < 1.0) / len(val_residuals) * 100

print(f"\nPrediction Accuracy:")
print(f"  • Within ±0.5 MOS: {within_05:.1f}%")
print(f"  • Within ±1.0 MOS: {within_10:.1f}%")

print("\n✓ Validation evaluation complete")
