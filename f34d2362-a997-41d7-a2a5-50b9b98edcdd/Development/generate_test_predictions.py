import pandas as pd
import numpy as np

print("=== GENERATING TEST SET PREDICTIONS ===\n")

# Retrain best model on full training data
print("Training Ridge (α=100) on full training set...")
best_ridge.fit(X_train_scaled, y_train)

print(f"✓ Model trained on {X_train_scaled.shape[0]} samples")

# Get test features and scale them
X_test = test_features_df[feature_cols].values
X_test_scaled = scaler.transform(X_test)

print(f"✓ Test features extracted: {X_test_scaled.shape[0]} samples")

# Generate predictions for test set
test_predictions = best_ridge.predict(X_test_scaled)

# Clip predictions to valid MOS range [1.0, 5.0]
test_predictions_clipped = np.clip(test_predictions, 1.0, 5.0)

print(f"\n=== TEST PREDICTIONS SUMMARY ===")
print(f"Total predictions: {len(test_predictions_clipped)}")
print(f"Mean predicted score: {np.mean(test_predictions_clipped):.3f}")
print(f"Std predicted score:  {np.std(test_predictions_clipped):.3f}")
print(f"Min predicted score:  {np.min(test_predictions_clipped):.3f}")
print(f"Max predicted score:  {np.max(test_predictions_clipped):.3f}")

# Check for any predictions that were clipped
clipped_low = np.sum(test_predictions < 1.0)
clipped_high = np.sum(test_predictions > 5.0)

if clipped_low > 0 or clipped_high > 0:
    print(f"\n⚠ Clipped predictions:")
    print(f"  • Below 1.0: {clipped_low}")
    print(f"  • Above 5.0: {clipped_high}")

# Get all test filenames (197 samples)
print(f"\n=== HANDLING MISSING TEST SAMPLES ===")
print(f"Test samples with features: {len(test_features_df)}")
print(f"Total test samples needed: {len(test_df)}")

# Create predictions for all test samples
all_test_predictions = []
test_filenames_full = []

for test_idx, test_row in test_df.iterrows():
    test_filename = test_row['filename']
    test_filenames_full.append(test_filename)
    
    # Check if we have features for this sample
    if test_filename in test_features_df['filename'].values:
        pred_idx = test_features_df[test_features_df['filename'] == test_filename].index[0]
        pred_value = test_predictions_clipped[list(test_features_df.index).index(pred_idx)]
        all_test_predictions.append(pred_value)
    else:
        # Use mean prediction for samples without features
        all_test_predictions.append(np.mean(test_predictions_clipped))

print(f"✓ Predictions generated for all {len(all_test_predictions)} test samples")

# Verify we have exactly 197 predictions
assert len(all_test_predictions) == 197, f"Expected 197 predictions, got {len(all_test_predictions)}"
assert len(test_filenames_full) == 197, f"Expected 197 filenames, got {len(test_filenames_full)}"

print(f"\n✓ Test predictions complete: {len(all_test_predictions)} predictions")
