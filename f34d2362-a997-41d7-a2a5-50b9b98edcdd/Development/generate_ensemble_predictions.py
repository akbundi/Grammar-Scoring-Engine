import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("=== GENERATING ENSEMBLE PREDICTIONS FOR TEST SET ===\n")

# Prepare test data
print(f"✓ Test features available: {len(test_features_df)} samples")
print(f"✓ Total test samples: {len(test_df)}")

# Scale test features using same scaler
ensemble_X_test = test_features_df[feature_cols].values
ensemble_X_test_scaled = scaler.transform(ensemble_X_test)

print(f"\n✓ Test data scaled using training scaler")
print(f"✓ Test data shape: {ensemble_X_test_scaled.shape}")

# Generate predictions using the best ensemble approach
if use_stacking:
    print(f"\n=== Using Stacking Ensemble (CV RMSE: {best_ensemble_cv_rmse:.4f}) ===")
    ensemble_test_predictions = stacking_ensemble.predict(ensemble_X_test_scaled)
    print(f"✓ Generated {len(ensemble_test_predictions)} stacking ensemble predictions")
else:
    print(f"\n=== Using Weighted Ensemble (CV RMSE: {best_ensemble_cv_rmse:.4f}) ===")
    print(f"✓ Weights: Ridge={best_weights[0]:.2f}, RF={best_weights[1]:.2f}, GB={best_weights[2]:.2f}")
    
    # Get predictions from each model
    ridge_test = best_ridge.predict(ensemble_X_test_scaled)
    rf_test = best_rf.predict(ensemble_X_test_scaled)
    gb_test = best_gb.predict(ensemble_X_test_scaled)
    
    # Combine with optimal weights
    ensemble_test_predictions = (best_weights[0] * ridge_test + 
                                 best_weights[1] * rf_test + 
                                 best_weights[2] * gb_test)
    
    print(f"✓ Generated {len(ensemble_test_predictions)} weighted ensemble predictions")

# Clip predictions to valid MOS range [1.0, 5.0]
ensemble_test_predictions_clipped = np.clip(ensemble_test_predictions, 1.0, 5.0)
ensemble_clipped_low = np.sum(ensemble_test_predictions < 1.0)
ensemble_clipped_high = np.sum(ensemble_test_predictions > 5.0)

print(f"\n✓ Predictions clipped to [1.0, 5.0]")
print(f"  • Clipped low: {ensemble_clipped_low} predictions")
print(f"  • Clipped high: {ensemble_clipped_high} predictions")
print(f"  • Prediction range: [{ensemble_test_predictions_clipped.min():.3f}, {ensemble_test_predictions_clipped.max():.3f}]")

# Match predictions to ALL test samples (including those without features)
print(f"\n=== Mapping Predictions to All Test Samples ===")

# Create a mapping from test_features_df filenames to predictions
prediction_map = {}
for idx, row_feat in test_features_df.iterrows():
    feat_filename = row_feat['filename']
    pred_val = ensemble_test_predictions_clipped[idx]
    prediction_map[feat_filename] = pred_val

# For missing samples, use median of predictions
median_prediction = np.median(ensemble_test_predictions_clipped)

# Create final predictions for all 197 test samples
ensemble_all_test_predictions = []
for idx, row_test in test_df.iterrows():
    test_filename_full = row_test['filename']
    
    # Try to find this in our feature predictions
    if test_filename_full in prediction_map:
        ensemble_all_test_predictions.append(prediction_map[test_filename_full])
    else:
        # Use median for missing samples
        ensemble_all_test_predictions.append(median_prediction)

print(f"✓ Total predictions generated: {len(ensemble_all_test_predictions)}")
print(f"✓ Samples with features: {len(prediction_map)}")
print(f"✓ Samples using median: {len(test_df) - len(prediction_map)}")
print(f"✓ Median value used: {median_prediction:.4f}")

# Statistics
ensemble_all_test_predictions_array = np.array(ensemble_all_test_predictions)
print(f"\n=== Final Test Predictions Statistics ===")
print(f"Mean: {ensemble_all_test_predictions_array.mean():.3f}")
print(f"Std: {ensemble_all_test_predictions_array.std():.3f}")
print(f"Min: {ensemble_all_test_predictions_array.min():.3f}")
print(f"Max: {ensemble_all_test_predictions_array.max():.3f}")
print(f"Median: {np.median(ensemble_all_test_predictions_array):.3f}")

# Compare with training distribution
print(f"\n=== Training vs Test Distribution ===")
print(f"Training MOS - Mean: {ensemble_y_train.mean():.3f}, Std: {ensemble_y_train.std():.3f}")
print(f"Test predictions - Mean: {ensemble_all_test_predictions_array.mean():.3f}, Std: {ensemble_all_test_predictions_array.std():.3f}")

# Distribution comparison
print(f"\nTraining MOS distribution:")
print(f"  [1.0-2.0): {np.sum((ensemble_y_train >= 1.0) & (ensemble_y_train < 2.0))} samples")
print(f"  [2.0-3.0): {np.sum((ensemble_y_train >= 2.0) & (ensemble_y_train < 3.0))} samples")
print(f"  [3.0-4.0): {np.sum((ensemble_y_train >= 3.0) & (ensemble_y_train < 4.0))} samples")
print(f"  [4.0-5.0]: {np.sum((ensemble_y_train >= 4.0) & (ensemble_y_train <= 5.0))} samples")

print(f"\nTest prediction distribution:")
print(f"  [1.0-2.0): {np.sum((ensemble_all_test_predictions_array >= 1.0) & (ensemble_all_test_predictions_array < 2.0))} samples")
print(f"  [2.0-3.0): {np.sum((ensemble_all_test_predictions_array >= 2.0) & (ensemble_all_test_predictions_array < 3.0))} samples")
print(f"  [3.0-4.0): {np.sum((ensemble_all_test_predictions_array >= 3.0) & (ensemble_all_test_predictions_array < 4.0))} samples")
print(f"  [4.0-5.0]: {np.sum((ensemble_all_test_predictions_array >= 4.0) & (ensemble_all_test_predictions_array <= 5.0))} samples")

print(f"\n✓ Ensemble predictions ready for submission file creation")
